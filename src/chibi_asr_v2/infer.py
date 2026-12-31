"""The reference computation, from 16 kHz samples to the display text.

    rec = load(folder)
    rec.recognize(samples).text                    # a whole utterance, with full context

    s = rec.stream(words=["聖徳太子"], fillers=False)
    for block in microphone:                       # any number of samples
        for text in s.accept(block): ...           # the text so far, after each 320 ms chunk the block completes
    text = s.finish()

Samples are floats in -1..1. Both take the same options, and config.json gives each one left out: `beam` (1 is greedy
search), `blank_penalty`, `words` (display strings to prefer), `word_score` and `fillers` (whether they are written).
Left out, the filler tokens are dropped, and so is a filler spelled in ordinary characters where its token would stand:
at the start of the text, after a dropped token or after one of config.json's `filler_before` (see without_fillers).

Each stage is also a method of the Recognizer, without a batch dimension, for another implementation to compare with:
log_mel, encode (with full context: the convolutions, every stack and the encoder's output), chunks (the same for each
chunk of the streaming encoder), predict and join. Both modes read `decoding.tail` frames of silence after the audio:
recognize appends them to the samples as zeros, and a stream to the log-mel, as that of digital silence. With full
context the encoder then reads `decoding.padding` more frames of silence as the padding of a batch: attention gives them
no weight and the convolution modules read them as zeros, but they are computed, and a downsampled group at the audio's
end mixes them in. The model was trained in batches, so it is more accurate so.
"""
import math
import re
from dataclasses import dataclass

import numpy as np
import torch

from . import config as C
from .model import Model
from .search import Beam, Greedy
from .words import Dictionary


@dataclass
class Result:
    text: str
    tokens: list


class Chunks:
    """The streaming encoder: log-mel in any sizes -> the Encoded of each chunk it completes. A chunk is 320 ms and
    also reads the 145 ms after it, so the first comes at 465 ms and the others every 320 ms."""

    def __init__(self, rec):
        self.model = rec.model
        self.chunk = 2 * rec.config.stream.chunk           # log-mel frames
        self.ahead = rec.model.encoder_embed.ahead
        self.silence = rec.silence
        self.tail = rec.config.decoding.tail
        self.state = rec.model.start(rec.config.stream.left)
        self.feats = self.silence[:0]

    def push(self, feats):
        self.feats = torch.cat([self.feats, feats])
        out = []
        while len(self.feats) >= self.chunk + self.ahead:
            out.append(self.model.encode(self.feats[:self.chunk + self.ahead], self.state))
            self.feats = self.feats[self.chunk:]
        return out

    def flush(self):
        """The chunks left at the end, the audio followed by `tail` frames of silence and what fills the last one."""
        chunks = math.ceil((len(self.feats) + self.tail) / self.chunk)
        return self.push(self.silence.expand(chunks * self.chunk + self.ahead - len(self.feats), -1))


class Stream:
    """One utterance, or one session, recognized as its samples arrive. `tokens` are the best hypothesis so far."""

    def __init__(self, rec, search, fillers):
        self.rec, self.search, self.fillers = rec, search, fillers
        self.chunks = Chunks(rec)
        self.samples = torch.zeros(0, device=rec.device)
        self.finished = False

    @property
    def tokens(self):
        return self.search.tokens

    def _decode(self, chunks):
        texts = []
        for c in chunks:
            self.search.advance(c.out)
            texts.append(self.rec.text(self.search.tokens, self.fillers))
        return texts

    def accept(self, samples):
        """The next samples -> the text so far after each chunk they complete. Beam search may still change its last
        words with later chunks. Greedy search only adds, but with fillers left out a spelled filler goes once its 、
        comes."""
        if self.finished:
            raise ValueError("The stream has finished; start another")
        self.samples = torch.cat([self.samples, self.rec.samples(samples)])
        frames = self.rec.model.frontend.frames_of(len(self.samples))
        if frames == 0:
            return []
        feats = self.rec.log_mel(self.samples)
        self.samples = self.samples[frames * self.rec.config.audio.hop:]
        return self._decode(self.chunks.push(feats))

    def finish(self):
        """The text of all the audio, once no more comes."""
        if self.finished:
            raise ValueError("The stream has finished; start another")
        self.finished = True
        self._decode(self.chunks.flush())
        return self.rec.text(self.tokens, self.fillers)


DROPPED = "\0"      # where a filler token was; a spelled filler may follow it as it may follow 、


def without_fillers(shown, fillers, before):
    """The text of `shown`, what each token writes, without the filler tokens, nor the fillers spelled in characters
    that open the text or follow a dropped token or one of `before`, however many in a row."""
    text = "".join(DROPPED if s in fillers else s for s in shown)
    spelled = "|".join(re.escape(f) for f in sorted(fillers, key=len, reverse=True))
    return re.sub(f"(?:^|(?<=[{re.escape(before)}{DROPPED}]))(?:{spelled})+", "", text).replace(DROPPED, "")


class Recognizer:
    def __init__(self, config, model, device="cpu"):
        self.config, self.model, self.device = config, model.to(device), torch.device(device)
        self.silence = self.log_mel(np.zeros(config.audio.window, np.float32))      # (1, n_mels)

    def text(self, tokens, fillers=None):
        fillers = self.config.decoding.write_fillers if fillers is None else fillers
        shown = [self.config.tokens[t] for t in tokens]
        if fillers:
            return "".join(shown)
        return without_fillers(shown, self.config.fillers, self.config.filler_before)

    def samples(self, samples):
        x = torch.as_tensor(samples)
        if not x.is_floating_point() or x.ndim != 1:
            raise ValueError(f"Samples are {x.dtype} of shape {tuple(x.shape)}; one channel of floats in -1..1 is read")
        return x.to(self.device, torch.float32)

    # Stages

    def log_mel(self, samples):
        """At least one window of samples -> normalised log-mel (T, n_mels) at 100 Hz."""
        return self.model.frontend(self.samples(samples))

    def encode(self, feats):
        """(T, n_mels) of a whole utterance -> model.Encoded with full context, the encoder reading `padding` frames
        of silence after them as a batch's padding."""
        padding = self.config.decoding.padding
        feats = torch.cat([feats, self.silence.expand(padding, -1)])
        return self.model.encode(feats, self.model.start(0), ends=True, padding=padding)

    def chunks(self, feats):
        """(T, n_mels) of a whole utterance -> the model.Encoded of each chunk of the streaming encoder."""
        c = Chunks(self)
        return c.push(feats) + c.flush()

    def predict(self, history):
        """(N, context) last tokens, -1 where there is none yet -> the predictor's output (N, d)."""
        return self.model.decoder(torch.as_tensor(history, device=self.device))

    def join(self, encoded, predicted):
        """Encoder frames and predictor outputs of matching shapes (..., d) -> logits (..., vocabulary)."""
        j = self.model.joiner
        return j(j.encoder_proj(encoded), j.decoder_proj(predicted))

    # Recognition

    def search(self, mode, beam=None, blank_penalty=None, words=(), word_score=None):
        """The search for `mode` ("stream" or "full"). A setting left out is the one config.json has for the beam."""
        if isinstance(words, str):
            raise TypeError("words is a list of words, not one string")
        beam = self.config.decoding.beam if beam is None else beam
        chosen = next((s for s in self.config.decoding.searches if s.beam == beam), None)
        if blank_penalty is None:
            if chosen is None:
                raise ValueError(f"config.json has no blank penalty for a beam of {beam}; give blank_penalty")
            blank_penalty = getattr(chosen.blank_penalty, mode)
        if not words:
            return Greedy(self.model, blank_penalty) if beam == 1 else Beam(self.model, beam, blank_penalty)
        if word_score is None:
            if chosen is None or chosen.word_score is None:
                raise ValueError(f"config.json has no word score for a beam of {beam}; give word_score")
            word_score = chosen.word_score
        return Beam(self.model, beam, blank_penalty, Dictionary(words, self.config.tokens, word_score))

    def recognize(self, samples, *, fillers=None, **options):
        """A whole utterance, with full context. It should hold speech: of 120 stretches of 0.5 to 20 s, 40 each of
        digital silence and of noise at -60 and -40 dBFS, beam search of 8 wrote a short interjection such as あっ！ on
        80, which the padding brings, and greedy search on none (2026-12-31). A stream wrote a text on none of the
        silent ones and on 20 of the noisy ones with a beam of 8, 16 with greedy search (speech.cpp's port, which
        matched the package where both ran, 2027-01-01)."""
        search = self.search("full", **options)
        samples = self.samples(samples)
        tail = samples.new_zeros(self.config.decoding.tail * self.config.audio.hop)
        search.advance(self.encode(self.log_mel(torch.cat([samples, tail]))).out)
        return Result(self.text(search.tokens, fillers), search.tokens)

    def stream(self, *, fillers=None, **options):
        return Stream(self, self.search("stream", **options), fillers)


def load(folder, device="cpu"):
    config, state = C.read(folder)
    model = Model(config)
    model.load_state_dict(state)
    return Recognizer(config, model, device)
