"""Print the README's asr-ja-bench v2.0 tables from the CSVs beside this file: Haas-ja-v1.5's card for the models
its table has and for its own streaming, measured.csv for the others, and chibi-asr-v2.csv for this model. On the
whole utterance the README lists only the open models more accurate than chibi-asr-v2 and those up to 300M parameters
under 12%; --all prints every model, the cloud APIs included.

  python benchmarks/table.py [--all]"""
import csv
import sys
from pathlib import Path

from figure import millions

HERE = Path(__file__).resolve().parent
# Our own runs of models Haas's table has, made to check the measurement against it; the table gives Haas's figures.
CHECKS = {"kanaria", "kanaria-v1.0-example", "parakeet-tdt_ctc-0.6b-ja"}
NAMES = {"tinyasr-ja": "TinyASR ja", "tinyasr-ja-stream": "TinyASR ja", "chibi-asr-0.1.0": "chibi-asr 0.1.0",
         "chibi-asr-0.1.0-stream": "chibi-asr 0.1.0", "nemotron-3.5-asr-streaming-0.6b-full":
         "nemotron-3.5-asr-streaming-0.6b, offline"}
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


def in_readme(e, ours):
    if e["ours"]:
        return True
    if e["params"] == "API":
        return False
    size = float(e["params"][:-1]) * {"M": 1e6, "B": 1e9}[e["params"][-1]]
    cer = float(e["cer"]["weighted_strict"])
    return cer < ours or (size <= 300e6 and cer < 12)


def main(every):
    entries, notes = rows(), {}
    print("### Streaming\n")
    print(table([e for e in entries if e["mode"] == "stream"], notes))
    print("\n### Whole utterance\n")
    full = [e for e in entries if e["mode"] == "full"]
    ours = next(float(e["cer"]["weighted_strict"]) for e in full if e["ours"])
    print(table([e for e in full if every or in_readme(e, ours)], notes))
    print("\n† Measured here; the other models' figures are from Haas-ja-v1.5's card.\n")
    for key, n in notes.items():
        print(f"{n}. {NOTES[key]}")


if __name__ == "__main__":
    main("--all" in sys.argv[1:])
