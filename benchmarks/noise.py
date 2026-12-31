"""Draw assets/benchmarks-noise.png from noise.csv and haas-ja-v1.5-noise.csv: CER strict on asr-ja-noise-bench v1.0
against the signal-to-noise ratio, each ratio the mean over its five noises, for streaming models and for the whole
utterance. Rendered by figure.screenshot. Its table (table) is written into docs/benchmarks.md by table.py.

  python benchmarks/noise.py"""
import csv
import html
import math
from pathlib import Path

from figure import millions, screenshot

HERE = Path(__file__).resolve().parent
NOISES = ("cafe", "domestic", "music", "urban", "white")
SNRS = (30, 20, 15, 10, 5, 0)
STEPS = ["clean", *SNRS]
WIDTH, TITLE, LEFT, PLOT, PANEL, GAP, FOOT = 1200, 84, 76, 680, 300, 96, 50
TICKS = (4, 5, 6, 8, 10, 12, 15, 20, 30, 40)
BLUE, GREY, INK, MUTED = "#2563eb", "#9ca3af", "#111827", "#6b7280"
HEIGHT = TITLE + 2 * (PANEL + GAP) + FOOT


def read(name):
    with open(HERE / name, newline="") as f:
        return list(csv.DictReader(f))


def by_snr(row):
    """CER strict (%) at clean and at each SNR, the mean over the noises."""
    return [float(row["clean"])] + [sum(float(row[f"{n}_+{s}db"]) for n in NOISES) / len(NOISES) for s in SNRS]


def mean_noisy(row):
    return sum(float(row[f"{n}_+{s}db"]) for n in NOISES for s in SNRS) / (len(NOISES) * len(SNRS))


def spread(wanted, low, high, gap=19):
    """Label heights as near `wanted` as they can be, no two closer than `gap`, within low..high."""
    order = sorted(range(len(wanted)), key=lambda i: wanted[i])
    placed, last = {}, -math.inf
    for i in order:
        placed[i] = max(wanted[i], last + gap, low)
        last = placed[i]
    shift = max(0, last - high)
    return [placed[i] - shift for i in range(len(wanted))]


def panel(index, title, rows, haas):
    top = TITLE + GAP - 36 + index * (PANEL + GAP)
    values = [by_snr(r) for r in rows] + ([[float(haas["clean"]), float(haas["snr0"])]] if haas else [])
    low = min(min(v) for v in values) / 1.08
    high = max(max(v) for v in values) * 1.08
    y = lambda cer: top + PANEL * (math.log(high) - math.log(cer)) / (math.log(high) - math.log(low))
    x = lambda step: LEFT + PLOT * step / (len(STEPS) - 1)
    out = [f'<text x="{LEFT}" y="{top - 22}" class="panel">{html.escape(title)}</text>']
    for t in TICKS:
        if low <= t <= high:
            out.append(f'<line x1="{x(0)}" x2="{x(len(STEPS) - 1)}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                       f'<text x="{x(0) - 12}" y="{y(t) + 5:.1f}" class="tick" text-anchor="end">{t}%</text>')
    for i, s in enumerate(STEPS):
        out.append(f'<text x="{x(i):.1f}" y="{top + PANEL + 30}" class="tick" text-anchor="middle">'
                   f'{"clean" if s == "clean" else f"{s} dB"}</text>')
    labels = []
    for r in sorted(rows, key=lambda r: r["model"] == "chibi-asr-v2"):
        ours = r["model"] == "chibi-asr-v2"
        v = by_snr(r)
        color = BLUE if ours else GREY
        points = " ".join(f"{x(i):.1f},{y(c):.1f}" for i, c in enumerate(v))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{3 if ours else 2}" '
                   f'stroke-linejoin="round"/>')
        out += [f'<circle cx="{x(i):.1f}" cy="{y(c):.1f}" r="{5 if ours else 4}" fill="{color}" stroke="#fff" '
                f'stroke-width="2"/>' for i, c in enumerate(v)]
        labels.append((y(v[-1]), f'{r["label"]}, {millions(r["params"])}: {v[-1]:.1f}%', ours))
    if haas:
        clean, zero = float(haas["clean"]), float(haas["snr0"])
        out += [f'<circle cx="{x(i):.1f}" cy="{y(c):.1f}" r="5" fill="#fff" stroke="{MUTED}" stroke-width="2"/>'
                for i, c in ((0, clean), (len(STEPS) - 1, zero))]
        out.append(f'<text x="{x(0) + 14:.1f}" y="{y(clean) + 5:.1f}" class="label">{html.escape(haas["label"])}: '
                   f'{clean:.1f}%</text>')
        labels.append((y(zero), f'{haas["label"]}, {millions(haas["params"])}: {zero:.1f}% (its card: clean and 0 dB)', False))
    end = x(len(STEPS) - 1)
    for (at, text, ours), placed in zip(labels, spread([h for h, *_ in labels], top, top + PANEL)):
        if abs(placed - at) > 3:      # a label moved off its point is tied to it
            out.append(f'<polyline points="{end + 6:.1f},{at:.1f} {end + 14:.1f},{placed:.1f} {end + 18:.1f},'
                       f'{placed:.1f}" fill="none" stroke="#d1d5db" stroke-width="1"/>')
        out.append(f'<text x="{end + 22:.1f}" y="{placed + 5:.1f}" class="{"ours" if ours else "label"}">'
                   f'{html.escape(text)}</text>')
    return out


def figure(rows, haas):
    svg = (panel(0, "Streaming", [r for r in rows if r["mode"] == "stream"], None)
           + panel(1, "Whole utterance", [r for r in rows if r["mode"] == "full"], haas))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; width: {WIDTH}px; background: #fff; font-family: "Avenir Next"; color: {INK}; }}
h1 {{ position: absolute; margin: 0; left: 30px; top: 28px; font-size: 25px; font-weight: 600; }}
.panel {{ font-size: 19px; font-weight: 600; fill: {INK}; }}
.grid {{ stroke: #e5e7eb; stroke-width: 1; }}
.tick {{ font-size: 15px; fill: {MUTED}; }}
.label {{ font-size: 15px; font-weight: 500; fill: #374151; }}
.ours {{ font-size: 15px; font-weight: 600; fill: {BLUE}; }}
footer {{ position: absolute; left: 30px; top: {HEIGHT - 38}px; color: {MUTED}; font-size: 15px; }}
</style></head><body>
<h1>asr-ja-noise-bench v1.0: CER strict by signal-to-noise ratio (%, lower is better)</h1>
<svg width="{WIDTH}" height="{HEIGHT}">{"".join(svg)}</svg>
<footer>Each ratio is the mean over five noises: cafe, domestic, music, urban and white · log scale · scored with
jacer 1.2</footer></body></html>"""


def table(rows, haas):
    lines = ["| Model | Parameters | Clean | 0 dB | 5 dB | 10 dB | Mean with noise |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    entries = [(mean_noisy(r), r) for r in rows] + [(float(haas["mean_noisy"]), haas)]
    for mode, title in (("stream", "Streaming"), ("full", "Whole utterance")):
        lines.append(f"| *{title}* | | | | | | |")
        for mean, r in sorted((e for e in entries if e[1]["mode"] == mode), key=lambda e: e[0]):
            if "snr0" in r:
                cells = [r["clean"], r["snr0"], "–", "–"]
            else:
                v = by_snr(r)
                cells = [f"{v[0]:.2f}", f"{v[6]:.2f}", f"{v[5]:.2f}", f"{v[4]:.2f}"]
            name = f'**{r["label"]}**' if r["model"] == "chibi-asr-v2" else r["label"]
            lines.append(f'| {name} | {millions(r["params"])} | ' + " | ".join(cells) + f" | {mean:.2f} |")
    return "\n".join(lines)


def main():
    rows, (haas,) = read("noise.csv"), read("haas-ja-v1.5-noise.csv")
    screenshot(figure(rows, haas), "benchmarks-noise.png", WIDTH, HEIGHT)


if __name__ == "__main__":
    main()
