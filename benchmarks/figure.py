"""Draw the README's two asr-ja-bench v2.0 figures into assets/, in the style of chibi-asr's: streaming models, and
open models up to 300M parameters on the whole utterance, each in order of size with this model's bar in blue.
Rendered by headless Chrome (CHROME, or its macOS location).

  python benchmarks/figure.py"""
import html
import os
import subprocess
import tempfile
from pathlib import Path

from table import rows

ROOT = Path(__file__).resolve().parent.parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIDTH, ROW, TOP, BOTTOM, BAR = 960, 46, 90, 60, 340
FOOT = "The eight sets weighted by hours · scored with jacer 1.2"
# Names too long for a figure's row, and a setting the row must name; the tables give the repositories' names.
SHORT = {"sherpa-streaming-zipformer-multi-2025-02-10": "sherpa-onnx streaming zipformer, 7 languages",
         "Haas-ja-v1.5-stream": "Haas-ja-v1.5, 0.8 s latency"}


def size(params):
    return float(params[:-1]) * {"M": 1e6, "B": 1e9}[params[-1]]


def page(title, footer, entries):
    top = max(float(e["cer"]["weighted_strict"]) for e in entries)
    lines = []
    for e in sorted(entries, key=lambda e: size(e["params"])):
        cer = float(e["cer"]["weighted_strict"])
        cls, name = " ours" if e["ours"] else "", html.escape(SHORT.get(e["key"], e["label"]))
        lines.append(f'<div class="row{cls}"><span class="name">{name}</span>'
                     f'<span class="params">{e["params"]}</span>'
                     f'<span class="bar" style="width:{BAR * cer / top:.1f}px"></span>'
                     f'<span class="value">{cer:.2f}%</span></div>')
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; width: {WIDTH}px; background: #fff; font-family: "Avenir Next"; color: #111827; }}
h1 {{ margin: 0; padding: 30px 30px 0; height: {TOP}px; box-sizing: border-box; font-size: 25px;
      font-weight: 600; }}
.row {{ display: flex; align-items: center; height: {ROW}px; font-size: 17px; }}
.name {{ width: 400px; text-align: right; padding-right: 20px; font-weight: 500; }}
.params {{ width: 80px; text-align: right; padding-right: 18px; color: #6b7280; font-size: 15px; }}
.bar {{ height: 30px; background: #9ca3af; border-radius: 4px; }}
.value {{ padding-left: 8px; color: #6b7280; font-weight: 600; font-size: 16px; }}
.ours .name, .ours .value {{ color: #2563eb; font-weight: 600; }}
.ours .bar {{ background: #2563eb; }}
footer {{ height: {BOTTOM}px; padding: 24px 30px 0; box-sizing: border-box; color: #6b7280; font-size: 15px; }}
</style></head><body><h1>{html.escape(title)}</h1>{"".join(lines)}<footer>{html.escape(footer)}</footer>
</body></html>""", TOP + ROW * len(entries) + BOTTOM


def render(name, title, footer, entries):
    text, height = page(title, footer, entries)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "figure.html"
        source.write_text(text)
        out = ROOT / "assets" / name
        out.parent.mkdir(exist_ok=True)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={WIDTH},{height}", f"--screenshot={out}", source.as_uri()],
                       check=True, capture_output=True)
    print("wrote", out)


def main():
    entries = rows()
    render("benchmarks-streaming.png", "Streaming: CER strict on asr-ja-bench v2.0 (%, lower is better)",
           f"{FOOT} · the final text of streaming · models in order of size",
           [e for e in entries if e["mode"] == "stream"])
    render("benchmarks-whole.png", "Whole utterance: CER strict on asr-ja-bench v2.0 (%, lower is better)",
           f"{FOOT} · open models up to 300M parameters, in order of size",
           [e for e in entries if e["mode"] == "full" and e["params"] != "API" and size(e["params"]) <= 300e6])


if __name__ == "__main__":
    main()
