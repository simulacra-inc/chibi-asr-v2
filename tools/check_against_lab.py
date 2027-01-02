"""Compare this package on a released folder with the private lab's code on the checkpoint it was converted from.

  python tools/check_against_lab.py <lab's research/next02> <checkpoint.pt> <vocab.json> <folder> <word list> <wav>...

Runs under a Python that has the lab's dependencies (k2, icefall's, the chibi-asr package) and this package. It prints
the largest absolute difference of every stage in both modes and the token sequences that differ, and fails if a
sequence or a rendered text differs or a stage is off by more than TOLERANCE. The lab's full context is
evaluate.encoded; its streaming is stream.Stream, and evaluate.encoded's masked encoder, which scored the benchmarks,
is compared by its tokens too. Two things the package does on purpose and the lab does not are left out of the
comparison: the whole utterance is read here without `decoding.padding`, which the lab's one utterance alone lacks,
and the text with the fillers left out is not compared with the lab's, which keeps a filler spelled in characters.
"""
import dataclasses
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

from chibi_asr_v2 import load
from chibi_asr_v2.cli import read_wav
from chibi_asr_v2.infer import Recognizer

TOLERANCE = 1e-3
SEARCHES = {"greedy": (1, 1.0), "beam 4": (4, 1.0), "beam 8": (8, 1.5)}      # width and word score


class File:
    """What the lab's loader reads its checkpoints from."""

    def get(self, path):
        return Path(path).read_bytes()


class Differences:
    def __init__(self):
        self.worst, self.size = {}, {}

    def add(self, stage, ours, lab):
        if ours.shape != lab.shape:
            raise ValueError(f"{stage}: {tuple(ours.shape)} here, {tuple(lab.shape)} in the lab")
        self.worst[stage] = max(self.worst.get(stage, 0.0), float((ours - lab).abs().max()))
        self.size[stage] = max(self.size.get(stage, 0.0), float(lab.abs().max()))


def greedy_logits(model, frames, blank_penalty):
    """The lab model's logits at every frame along its greedy path, and each frame's predictor context."""
    size = model.decoder.context_size
    history, logits, contexts = [-1] * (size - 1) + [0], [], []
    for frame in frames:
        contexts.append(list(history))
        predicted = model.decoder(torch.tensor([history]), need_pad=False)[:, 0]
        logits.append(model.joiner(frame[None], predicted)[0])
        scores = logits[-1].clone()
        scores[0] -= blank_penalty
        if int(scores.argmax()) != 0:
            history = history[1:] + [int(scores.argmax())]
    return torch.stack(logits), contexts


@torch.no_grad()
def main(lab, checkpoint, vocabulary, folder, word_list, *wavs):
    torch.set_num_threads(1)     # chunks took 8 times as long with all threads (torch 2.10, Apple silicon, 2026-12-31)
    sys.path[:0] = [lab, str(Path(lab) / "vendor")]
    import beam
    import context
    import evaluate
    import stream as lab_stream
    import train
    model, frontend = evaluate.load(File(), checkpoint, torch.device("cpu"))
    vocab = json.loads(Path(vocabulary).read_text(encoding="utf-8"))
    words = Path(word_list).read_text(encoding="utf-8").split()
    rec = load(folder)
    config = rec.config
    bare = Recognizer(dataclasses.replace(config, decoding=dataclasses.replace(config.decoding, padding=0)), rec.model)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trained = state["model"] | {f"frontend.{k}": v for k, v in state["frontend"].items()}
    ours = rec.model.state_dict()
    equal = sum(torch.equal(v, trained[k]) for k, v in ours.items())
    print(f"{equal} of the folder's {len(ours)} tensors equal the checkpoint's bit for bit; "
          f"{len(trained) - len(ours)} of the checkpoint's are left out")
    wrong = len(ours) - equal

    stacks = {}
    for i, module in enumerate([model.encoder_embed, *model.encoder.encoders]):
        module.register_forward_hook(lambda _m, _i, out, i=i: stacks.__setitem__(i, out))
    diff, same, masked, changed, seconds = Differences(), 0, 0, 0, 0.0
    rng = np.random.default_rng(0)
    for path in wavs:
        samples = read_wav(path, 16000)
        seconds += len(samples) / 16000
        pcm = (samples * 32768).astype(np.int16)

        def lab_encode(mode):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # autocast("cuda") without CUDA
                (_, e, n), = evaluate.encoded(model, frontend, [pcm], mode, torch.device("cpu"))
            return e[0, :int(n[0])]

        out = {"full": (lab_encode("full"), None)}
        padded = np.concatenate([samples, np.zeros(evaluate.TAIL, np.float32)])
        x, n = frontend(torch.from_numpy(padded)[None], torch.tensor([len(padded)]))
        feats = rec.log_mel(padded)
        encoded = bare.encode(feats)
        diff.add("full log-mel", feats, x[0, :int(n[0])])
        diff.add("full embed", encoded.embed, stacks[0][0][0])
        for i, y in enumerate(encoded.stacks):
            diff.add(f"full stack {i}", y, stacks[i + 1][:, 0])
        diff.add("full encoder", encoded.out, out["full"][0])
        out["full"] = out["full"][0], encoded.out

        s = lab_stream.Stream(model, frontend, rec.config.stream.chunk, rec.config.stream.left)
        x, n = frontend(torch.from_numpy(samples)[None], torch.tensor([len(samples)]))
        feats = rec.log_mel(samples)
        diff.add("stream log-mel", feats, x[0, :int(n[0])])
        out["stream"] = s.encode(x[0, :int(n[0])]), torch.cat([c.out for c in rec.chunks(feats)])
        diff.add("stream encoder", out["stream"][1], out["stream"][0])
        scored = lab_encode("stream")

        for mode, (theirs, mine) in out.items():
            penalties = {c.beam: getattr(c.blank_penalty, mode) for c in rec.config.decoding.searches}
            logits, contexts = greedy_logits(model, theirs, penalties[1])
            diff.add(f"{mode} joiner", rec.join(mine, rec.predict(contexts)), logits)
            for name, (width, score) in SEARCHES.items():
                plain = None
                for registered in ([], words):
                    dictionary = context.Context(registered, vocab, score) if registered else None

                    def lab_search(frames):
                        if width == 1 and not registered:
                            return train.greedy(model, frames[None], torch.tensor([len(frames)]), penalties[1])[0]
                        return beam.search(model, frames[None], torch.tensor([len(frames)]), width, penalties[width],
                                           dictionary)[0]

                    want = lab_search(theirs)
                    options = dict(beam=width, words=registered, word_score=score)
                    if mode == "full":
                        got = bare.recognize(samples, **options)
                        tokens, text = got.tokens, got.text
                    else:
                        live, i = rec.stream(**options), 0
                        while i < len(samples):         # blocks of 1 sample to 0.5 s
                            size = int(rng.integers(1, 8000))
                            live.accept(samples[i:i + size])
                            i += size
                        text, tokens = live.finish(), live.tokens
                        masked += lab_search(scored) == want
                    ok = tokens == want and text == evaluate.render(want, vocab, True)
                    same, wrong = same + ok, wrong + (not ok)
                    if registered:
                        changed += want != plain
                    plain = want
                    if not ok:
                        print(f"DIFFERS {path} {mode} {name} words={bool(registered)}\n  lab  "
                              f"{evaluate.render(want, vocab, True)}\n  here {text}")
    print(f"{len(wavs)} clips, {seconds:.1f} s; torch {torch.__version__}")
    for stage, value in diff.worst.items():
        print(f"  {stage:16} max abs difference {value:.2e} (largest value {diff.size[stage]:.1f})")
        wrong += value > TOLERANCE
    runs = len(wavs) * 2 * len(SEARCHES) * 2
    print(f"{same} of {runs} token sequences and texts equal the lab's: {len(wavs)} clips x full and streaming x "
          f"{', '.join(SEARCHES)} x without and with {len(words)} words, which changed {changed} of {runs // 2}")
    print(f"{masked} of {runs // 2} streaming sequences equal those of the lab's masked encoder")
    if wrong:
        sys.exit(f"{wrong} differences")


if __name__ == "__main__":
    main(*sys.argv[1:])
