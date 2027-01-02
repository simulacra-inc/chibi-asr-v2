"""Write docs/benchmarks.md from the CSVs beside this file: the asr-ja-bench v2.0 tables and their notes, from
Haas-ja-v1.5's card for the models its table has and for its own streaming, measured.csv for the others and
chibi-asr-v2.csv for this model, and the noise table (noise.table). On the whole utterance the tables list only the
open models under 10% and those up to 300M parameters under 12%, one of each family (listed); --all prints the
tables of every model, the cloud APIs included, instead of writing the file.

  python benchmarks/table.py [--all]"""
import csv
import sys
from pathlib import Path

import noise
from figure import millions, size

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "docs/benchmarks.md"
# Our own runs of models Haas's table has, made to check the measurement against it; the table gives Haas's figures.
CHECKS = {"kanaria", "kanaria-v1.0-example", "parakeet-tdt_ctc-0.6b-ja"}
NAMES = {"tinyasr-ja": "TinyASR ja", "tinyasr-ja-stream": "TinyASR ja", "chibi-asr-0.1.0": "chibi-asr 0.1.0",
         "chibi-asr-0.1.0-stream": "chibi-asr 0.1.0", "nemotron-3.5-asr-streaming-0.6b-full":
         "nemotron-3.5-asr-streaming-0.6b, offline"}
# Models left out of the whole-utterance table and the figure because a more accurate one of their family is
# there, so that both stay readable; the streaming table lists every streaming model.
SAME_FAMILY = {"Haas-ja-v1.0": "Haas-ja-v1.5", "Cohere Transcribe 2.0 nano": "Cohere Transcribe 2.0",
               "Granite-Speech 5.0-2b": "Granite-Speech 5.0 470m TurboCTC", "Qwen3-ASR 0.6B": "Qwen3-ASR 1.7B",
               "Kotoba-Whisper bilingual v1.0": "Kotoba-Whisper v2.0", "Whisper large-v3 turbo": "Whisper large-v3",
               "reazonspeech-nemo-v2": "reazonspeech-k2-v2",
               "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": "nemotron-3.5-asr-streaming-japanese"}
# Haas-ja-v1.5's streaming setting shown in the tables: its default. The card gives the others only in a figure.
HAAS_STREAM_LATENCY, HAAS_STREAM_CHUNK = "0.80", "160"
NOTES = {
    "Haas-ja-v1.5-stream": "From the figure of streaming results on Haas-ja-v1.5's card, at its default algorithmic "
                           "latency of 0.80 s (a 160 ms chunk and 640 ms of right context); it gives 5.91% at 0.56 s, "
                           "the shortest it shows, and no flex or kana. By the same measure chibi-asr-v2's latency "
                           "is about 0.45 s: a 320 ms chunk and the 130 ms its convolutions read to the right of it.",
    "Kanaria v1.0": "Kanaria's figures are Haas-ja-v1.5's. Its authors' engine, Parapper-ASR, adds 320 ms of silence "
                    "on each side of an utterance, and the example on its model card now does the same; with that "
                    "example we measured 6.15% (flex 3.83%, kana 2.57%).",
    "nemotron-3.5-asr-streaming-japanese": "Measured with a Python port of Parapper-ASR's offline path (v0.6.0), not "
                                           "with Parapper-ASR itself.",
    "tinyasr-ja-stream": "The final text of the library's live session, which reads the open sentence again with "
                         "full context as it goes.",
    "chibi-asr-0.1.0-stream": "The text chibi-asr 0.1.0 writes while the speaker talks, before it reads the whole "
                              "utterance again.",
    "nemotron-3.5-asr-streaming-0.6b-full": "The card's offline example, whose attention stays chunked with 320 ms "
                                            "of lookahead.",
    "kodama-ja-streaming-small": "The card's example on the whole utterance (the card gives no code for streaming), "
                                 "which stops at 6.5 tokens per second of audio and so cuts some texts short.",
    "whisper-tiny": "Whisper tiny and base often repeat a sound until their token limit.",
}


def read(name):
    with open(HERE / name, newline="") as f:
        return list(csv.DictReader(f))


def rows():
    repos = {r["model"]: r for r in read("haas-ja-v1.5-models.csv")}
    out = []
    for r in read("haas-ja-v1.5-card.csv"):
        open_ = repos.get(r["model"])
        out.append(dict(key=r["model"], label=r["model"] if open_ else f"{r['model']}, {r['organization']}",
                        url=f"https://huggingface.co/{open_['repo']}" if open_ else None,
                        params=open_["params"] if open_ else "API", mode="full", ours=False, haas=True, cer=r))
    for r in read("haas-ja-v1.5-streaming.csv"):
        if (r["latency_s"], r["chunk_ms"]) == (HAAS_STREAM_LATENCY, HAAS_STREAM_CHUNK):
            cer = dict(weighted_strict=r["weighted_strict"], weighted_flex="", weighted_kana="")
            out.append(dict(key=f"{r['model']}-stream", label=r["model"],
                            url=f"https://huggingface.co/{repos[r['model']]['repo']}",
                            params=repos[r["model"]]["params"], mode="stream", ours=False, haas=True, cer=cer))
    for r in read("measured.csv"):
        if r["model"] in CHECKS:
            continue
        out.append(dict(key=r["model"], label=NAMES.get(r["model"], r["repo"].split("/")[1]),
                        url=f"https://huggingface.co/{r['repo']}", params=r["params"], mode=r["mode"], ours=False,
                        haas=False, cer=r))
    for r in read("chibi-asr-v2.csv"):
        if r["decoding"] == "beam8":
            out.append(dict(key="chibi-asr-v2", label="chibi-asr-v2", url=None, params="25.0M", mode=r["mode"],
                            ours=True, haas=False, cer=r))
    return out


def table(entries, notes):
    lines = ["| Model | Parameters | CER, strict (flex) | CER, kana |", "|---|---:|---:|---:|"]
    for e in sorted(entries, key=lambda e: float(e["cer"]["weighted_strict"])):
        name = f"[{e['label']}]({e['url']})" if e["url"] else f"**{e['label']}**" if e["ours"] else e["label"]
        name += "" if e["haas"] or e["ours"] else "†"
        if e["key"] in NOTES:
            notes.setdefault(e["key"], len(notes) + 1)
            name += f"<sup>{notes[e['key']]}</sup>"
        c = e["cer"]
        cer = f"{c['weighted_strict']} ({c['weighted_flex']})" if c["weighted_flex"] else c["weighted_strict"]
        kana = c["weighted_kana"] or "–"
        if e["ours"]:
            cer, kana = f"**{cer}**", f"**{kana}**"
        lines.append(f"| {name} | {millions(e['params'])} | {cer} | {kana} |")
    return "\n".join(lines)


def listed(e):
    """Whether the tables show an open model: under 10%, or up to 300M parameters under 12%, and none of SAME_FAMILY."""
    if e["ours"]:
        return True
    if e["params"] == "API" or e["key"] in SAME_FAMILY:
        return False
    cer = float(e["cer"]["weighted_strict"])
    return cer < 10 or (size(e["params"]) <= 300e6 and cer < 12)


def tables(every):
    entries, notes = rows(), {}
    out = ["### Streaming\n", table([e for e in entries if e["mode"] == "stream"], notes),
           "\n### Whole utterance\n",
           table([e for e in entries if e["mode"] == "full" and (every or listed(e))], notes),
           "\n† Measured here; the other models' figures are from Haas-ja-v1.5's card.\n"]
    out += [f"{n}. {NOTES[key]}" for key, n in notes.items()]
    return "\n".join(out)


PAGE = """<!-- Written by benchmarks/table.py from the CSVs in benchmarks/: change those and run it again. -->

# Benchmarks

## asr-ja-bench

Accuracy is the character error rate on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v2.0 (19,817 utterances from eight sets, 25.6 hours), scored with [jacer](https://github.com/third-intelligence/jacer)
1.2 as [Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it: CER strict weighted
by hours, flex in parentheses, which accepts a word in kanji or in kana, and kana, which compares the readings.
chibi-asr-v2's figures are those of the released package 0.2.0, with beam search of 8 and fillers written, after the
development sets had fixed every setting; greedy search gives 9.02% streaming and 7.18% on the whole utterance. 0.1.0
gave 8.60% and 6.95% with beam search of 8, and [benchmarks/chibi-asr-v2.csv](../benchmarks/chibi-asr-v2.csv) has
every decoding of 0.2.0. The other models' figures are from Haas-ja-v1.5's card where it has them, and those marked †
were run here as their cards show. The whole-utterance table lists the open models under 10% and those up to 300M
parameters under 12%, one model of each family. [benchmarks/](../benchmarks/) has each model's revision and decoding, and
`python benchmarks/table.py --all` prints every model, the cloud APIs included.

<img src="../assets/benchmarks-size.png" alt="CER strict on asr-ja-bench v2.0 against the number of parameters, for the open models under 10%, those up to 300M parameters under 12%, and the cloud APIs" width="920">

{tables}

## Noise

[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) v1.0 reads 2,500 clips of
JSUT, JVNV and JVS clean and mixed with five noises (cafe, domestic, music, urban and white) at six signal-to-noise
ratios, 31 conditions in all, scored as above. Each ratio below is the mean over the five noises, and the last column
is the mean over the 30 noisy conditions. The other models are those near chibi-asr-v2's accuracy, run here as for
asr-ja-bench, with Kanaria's v1.0 example; Haas-ja-v1.5's figures are from its card, which gives clean, 0 dB and the
mean only. [benchmarks/noise.csv](../benchmarks/noise.csv) has every condition.

<img src="../assets/benchmarks-noise.png" alt="CER strict on asr-ja-noise-bench v1.0 against the signal-to-noise ratio, streaming and on the whole utterance" width="920">

{noise}
"""


def main(every):
    if every:
        print(tables(True))
        return
    rows_, (haas,) = noise.read("noise.csv"), noise.read("haas-ja-v1.5-noise.csv")
    DOC.parent.mkdir(exist_ok=True)
    DOC.write_text(PAGE.replace("{tables}", tables(False)).replace("{noise}", noise.table(rows_, haas)))


if __name__ == "__main__":
    main("--all" in sys.argv[1:])
