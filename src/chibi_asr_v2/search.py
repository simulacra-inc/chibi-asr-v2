"""Greedy and modified beam search over the encoder's output, resumable: advance() takes the next frames, and `tokens`
is the best hypothesis so far. Both write at most one token per frame and subtract `blank_penalty` from the blank's
logit. As icefall's searches do (https://github.com/k2-fsa/icefall, Apache-2.0)."""
import math
from dataclasses import dataclass

import torch


def history(tokens, context):
    """The last `context` tokens. Before the first token training pads with nothing (-1) and then one blank; starting
    from blanks alone, the first token rarely wins and the hypothesis stays empty."""
    return ([-1] * (context - 1) + [0] + tokens)[-context:]


class Greedy:
    def __init__(self, model, blank_penalty):
        self.model, self.blank_penalty = model, blank_penalty
        self.tokens = []
        self.predicted = self.predict()

    def predict(self):
        device = self.model.joiner.output_linear.weight.device
        last = torch.tensor([history(self.tokens, self.model.decoder.context)], device=device)
        return self.model.joiner.decoder_proj(self.model.decoder(last))

    def advance(self, frames):
        """(T, d) of encoder output"""
        for frame in self.model.joiner.encoder_proj(frames):
            logits = self.model.joiner(frame, self.predicted)[0]
            logits[0] -= self.blank_penalty
            token = int(logits.argmax())
            if token != 0:
                self.tokens.append(token)
                self.predicted = self.predict()


@dataclass
class Hypothesis:
    tokens: list
    score: float             # log-probability of all its paths in the beam, dictionary bonuses included
    word: int                # the dictionary's state


class Beam:
    """Keeps the `beam` best hypotheses. Paths with the same tokens are one hypothesis, their probabilities added.
    `dictionary` is a words.Dictionary or None."""

    def __init__(self, model, beam, blank_penalty, dictionary=None):
        self.model, self.beam, self.blank_penalty, self.dictionary = model, beam, blank_penalty, dictionary
        self.hypotheses = [Hypothesis([], 0.0, 0)]

    def advance(self, frames):
        """(T, d) of encoder output"""
        for frame in self.model.joiner.encoder_proj(frames):
            self.step(frame)

    def step(self, frame):
        joiner, hyps, device = self.model.joiner, self.hypotheses, frame.device
        last = torch.tensor([history(h.tokens, self.model.decoder.context) for h in hyps], device=device)
        logits = joiner(frame, joiner.decoder_proj(self.model.decoder(last)))
        logits[:, 0] -= self.blank_penalty
        scores = logits.log_softmax(-1) + torch.tensor([h.score for h in hyps], device=device)[:, None]
        if self.dictionary is not None:
            scores = scores + self.dictionary.bonuses([h.word for h in hyps], device)
        best, where = scores.flatten().topk(min(self.beam, scores.numel()))
        merged = {}
        for score, i in zip(best.tolist(), where.tolist()):
            source, token = divmod(i, scores.shape[1])
            h = hyps[source]
            tokens = h.tokens if token == 0 else h.tokens + [token]
            same = merged.get(tuple(tokens))
            if same is not None:
                a = same.score
                same.score = max(a, score) + math.log1p(math.exp(-abs(a - score)))
            else:
                word = 0 if self.dictionary is None else self.dictionary.step(h.word, token)
                merged[tuple(tokens)] = Hypothesis(tokens, score, word)
        self.hypotheses = list(merged.values())

    @property
    def tokens(self):
        """The best hypothesis by its score over its length, the predictor's first context counted, without the bonus
        of a word it has not finished."""
        def mean(h):
            unfinished = 0.0 if self.dictionary is None else self.dictionary.final(h.word)
            return (h.score + unfinished) / (len(h.tokens) + self.model.decoder.context)
        return max(self.hypotheses, key=mean).tokens
