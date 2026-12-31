"""chibi-asr-v2 recognize | convert; each with --help."""
import argparse
import wave
from pathlib import Path

import numpy as np


def read_wav(path, sample_rate):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (sample_rate, 1, 2):
            raise ValueError(f"{path}: {w.getframerate()} Hz, {w.getnchannels()} channels, "
                             f"{8 * w.getsampwidth()} bits; {sample_rate} Hz mono of 16 bits is read")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def recognize(args):
    from .infer import load
    rec = load(args.checkpoint)
    options = dict(beam=args.beam, blank_penalty=args.blank_penalty, word_score=args.word_score, fillers=args.fillers)
    if args.words:
        lines = args.words.read_text(encoding="utf-8").splitlines()
        options["words"] = [line.strip() for line in lines if line.strip()]
    rate = rec.config.audio.sample_rate
    for path in args.audio:
        samples = read_wav(path, rate)
        if not args.stream:
            print(f"{path}\t{rec.recognize(samples, **options).text}")
            continue
        stream = rec.stream(**options)
        shown, block = "", rate // 10
        for i in range(0, len(samples), block):
            for text in stream.accept(samples[i:i + block]):
                if args.partial and text != shown:
                    print(f"{path}\t{min(i + block, len(samples)) / rate:.1f}s\t{text}", flush=True)
                    shown = text
        print(f"{path}\t{stream.finish()}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chibi-asr-v2")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("recognize", help="transcribe 16 kHz mono WAV files; what is not given is config.json's")
    p.add_argument("checkpoint", type=Path, help="the folder of model.safetensors and config.json")
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument("--stream", action="store_true", help="read 320 ms at a time instead of the whole utterance")
    p.add_argument("--partial", action="store_true", help="with --stream, also print the text whenever it changes")
    p.add_argument("--beam", type=int, help="hypotheses kept; 1 is greedy search")
    p.add_argument("--blank-penalty", type=float)
    p.add_argument("--words", type=Path, help="a text file of words to prefer, one a line")
    p.add_argument("--word-score", type=float, help="bonus for each character of a word")
    p.add_argument("--fillers", action=argparse.BooleanOptionalAction,
                   help="write えー, あの and the like, or leave them out")
    p = sub.add_parser("convert", help="make a checkpoint folder from the lab's trained checkpoint")
    p.add_argument("lab", type=Path)
    p.add_argument("vocabulary", type=Path)
    p.add_argument("folder", type=Path)
    args = ap.parse_args(argv)
    if args.command == "recognize":
        if args.partial and not args.stream:
            ap.error("--partial needs --stream")
        recognize(args)
    else:
        from .convert import convert
        convert(args.lab, args.vocabulary, args.folder)
