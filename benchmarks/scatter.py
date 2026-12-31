"""Draw assets/benchmarks-size.png: CER strict on asr-ja-bench v2.0 against model size for the open models of the
README's whole-utterance table and the streaming models under CUT, one of each family, with the cloud APIs, whose
sizes are not published, in a panel of their own (each company's most accurate one). Rendered by figure.screenshot;
the labels are placed in the page so that none overlaps another or a point.

  python benchmarks/scatter.py"""
import json

from figure import millions, screenshot, size
from table import SAME_FAMILY, in_readme, rows

WIDTH, HEIGHT = 1200, 900
CUT = 12.0
XMAX = 4e9
LABELS = {"Haas-ja-v1.5-stream": "Haas-ja-v1.5, streaming at 0.8 s"}
# TinyASR is shown by its streaming session alone, whose final text reads the sentence again anyway.
STREAMED = {"tinyasr-ja"}


def shown(e):
    if e["mode"] == "stream":
        return float(e["cer"]["weighted_strict"]) < CUT and e["key"] not in SAME_FAMILY
    return in_readme(e) and e["key"] not in STREAMED


def points():
    entries = rows()
    best = {}
    for e in entries:
        if e["params"] == "API":
            org = e["label"].rsplit(", ", 1)[1]
            if org not in best or float(e["cer"]["weighted_strict"]) < float(best[org]["cer"]["weighted_strict"]):
                best[org] = e
    out = []
    for e in entries:
        api = e["params"] == "API"
        if not (e["ours"] or (api and best[e["label"].rsplit(", ", 1)[1]] is e) or (not api and shown(e))):
            continue
        cer = float(e["cer"]["weighted_strict"])
        if cer > CUT:
            if not api:
                raise ValueError(f"{e['key']} is above the cut, {cer}%")
            continue
        if e["ours"]:
            mode = "streaming" if e["mode"] == "stream" else "whole utterance"
            kind, label = "ours", f"chibi-asr-v2, {e['params']}, {mode}: {cer:.2f}%"
        else:
            kind = "api" if api else "stream" if e["mode"] == "stream" else "open"
            label = LABELS.get(e["key"], e["label"])
            # A model larger than the axis sits at its right end, its size given.
            if not api and size(e["params"]) > XMAX:
                label = f"{label}, {millions(e['params'])} →"
        out.append(dict(label=label, kind=kind, cer=cer, params=None if api else min(size(e["params"]), XMAX)))
    return out


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body { margin: 0; background: #fff; font-family: "Avenir Next"; }
svg text { font-family: "Avenir Next"; }
</style></head><body><svg id="s" width="%(w)d" height="%(h)d"></svg><script>
const P = %(points)s, W = %(w)d, H = %(h)d, CUT = %(cut)s;
const C = {ours: "#2563eb", stream: "#ea7a2b", open: "#6b7280", api: "#3fb68b"};
const plot = {x0: 80, x1: 870, y0: 112, y1: H - 118}, panel = {x0: 900, x1: 1180};
const lx0 = Math.log10(1e7), lx1 = Math.log10(%(xmax)s), ly0 = Math.log10(4), ly1 = Math.log10(12.6);
const X = p => plot.x0 + (Math.log10(p) - lx0) / (lx1 - lx0) * (plot.x1 - plot.x0);
const Y = c => plot.y0 + (Math.log10(c) - ly0) / (ly1 - ly0) * (plot.y1 - plot.y0);
const svg = document.getElementById("s"), NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  svg.appendChild(e); return e;
}
function width(text, fs, weight) {
  const t = el("text", {"font-size": fs, "font-weight": weight}, text), w = t.getBBox().width;
  t.remove(); return w;
}
el("text", {x: 24, y: 36, "font-size": 22, "font-weight": 600, fill: "#111827"},
   "asr-ja-bench v2.0: CER strict by model size");
let lx = 26;
for (const [k, t] of [["ours", "chibi-asr-v2"], ["stream", "Streaming models"], ["open", "Open models, whole utterance"],
                      ["api", "Cloud APIs, whole utterance"]]) {
  el("circle", {cx: lx + 6, cy: 66, r: 6, fill: C[k]});
  el("text", {x: lx + 18, y: 71, "font-size": 15, fill: "#374151"}, t);
  lx += 18 + width(t, 15, 400) + 28;
}
el("rect", {x: panel.x0, y: plot.y0 - 22, width: panel.x1 - panel.x0, height: plot.y1 - plot.y0 + 44, rx: 10,
            fill: "#f3f4f6"});
for (const c of [4, 5, 6, 7, 8, 9, 10, 12]) {
  el("line", {x1: plot.x0, x2: panel.x1, y1: Y(c), y2: Y(c), stroke: "#e5e7eb"});
  el("text", {x: plot.x0 - 12, y: Y(c) + 5, "text-anchor": "end", "font-size": 15, fill: "#6b7280"}, c + "%%");
}
el("text", {x: 22, y: (plot.y0 + plot.y1) / 2, "font-size": 15, fill: "#374151", "text-anchor": "middle",
            transform: `rotate(-90 22 ${(plot.y0 + plot.y1) / 2})`}, "CER strict, log scale (higher is better)");
for (const [p, t] of [[1e7, "10M"], [3e7, "30M"], [1e8, "100M"], [3e8, "300M"], [1e9, "1,000M"], [3e9, "3,000M"]]) {
  el("line", {x1: X(p), x2: X(p), y1: plot.y1 + 16, y2: plot.y1 + 22, stroke: "#9ca3af"});
  el("text", {x: X(p), y: plot.y1 + 42, "text-anchor": "middle", "font-size": 15, fill: "#6b7280"}, t);
}
el("line", {x1: plot.x0, x2: plot.x1, y1: plot.y1 + 16, y2: plot.y1 + 16, stroke: "#9ca3af"});
el("text", {x: (plot.x0 + plot.x1) / 2, y: plot.y1 + 68, "text-anchor": "middle", "font-size": 15, fill: "#374151"},
   "Parameters, log scale");
el("text", {x: (panel.x0 + panel.x1) / 2, y: plot.y1 + 42, "text-anchor": "middle", "font-size": 15,
            fill: "#6b7280"}, "Size not published");
el("text", {x: 24, y: H - 18, "font-size": 14, fill: "#6b7280"},
   `Open models under 10%%, and up to 300M parameters under ${CUT}%%, one of each family; each company's most accurate API.`);

const R = p => p.kind === "ours" ? 9 : 6;
const pts = P.filter(p => p.kind !== "api").map(p => Object.assign(p, {x: X(p.params), y: Y(p.cer)}));
const apis = P.filter(p => p.kind === "api").sort((a, b) => a.cer - b.cer);
apis.forEach((p, i) => Object.assign(p, {x: panel.x0 + 20 + (i %% 2) * 12, y: Y(p.cer)}));

// The two decodings of this model, joined.
const ours = pts.filter(p => p.kind === "ours");
el("line", {x1: ours[0].x, x2: ours[1].x, y1: ours[0].y, y2: ours[1].y, stroke: C.ours, "stroke-width": 2,
            "stroke-dasharray": "4 4"});

// Labels on the plot: the nearest free place around each point, this model first, then by CER.
const taken = pts.concat(apis).map(p => ({x0: p.x - R(p) - 3, x1: p.x + R(p) + 3, y0: p.y - R(p) - 3,
                                           y1: p.y + R(p) + 3}));
const hit = b => taken.some(o => b.x0 < o.x1 && o.x0 < b.x1 && b.y0 < o.y1 && o.y0 < b.y1);
// Leader lines, which no label may cross: a segment meets a box if it has a point inside it, sampled finely.
const leaders = [], labels = [];
const meets = (a, b) => { for (let t = 0; t <= 1; t += 0.02) { const x = a.x1 + (a.x2 - a.x1) * t, y = a.y1 + (a.y2 - a.y1) * t;
  if (x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1) return true; } return false; };
const leaderOf = (p, b, h) => { const cy = (b.y0 + b.y1) / 2, beside = b.x0 > p.x || b.x1 < p.x;
  if (beside) return Math.abs(cy - p.y) > h * 0.5 ? {x1: p.x, y1: p.y, x2: b.x0 > p.x ? b.x0 - 2 : b.x1 + 2, y2: cy} : null;
  return Math.abs(cy - p.y) > 1.6 * h ? {x1: p.x, y1: p.y, x2: p.x, y2: cy > p.y ? b.y0 - 1 : b.y1 + 1} : null; };
for (const p of pts.slice().sort((a, b) => (b.kind === "ours") - (a.kind === "ours") || a.cer - b.cer || a.params - b.params)) {
  p.fs = p.kind === "ours" ? 16 : 14; p.weight = p.kind === "ours" ? 600 : 500;
  const w = width(p.label, p.fs, p.weight), h = p.fs * 1.2, r = R(p);
  const tries = [];
  for (const d of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) {
    const dy = d * h * 0.55;
    for (const s of [1, -1]) for (const v of d ? [-1, 1] : [0])
      tries.push({x0: s > 0 ? p.x + r + 6 : p.x - r - 6 - w, cy: p.y + v * dy});
    for (const v of [-1, 1]) tries.push({x0: p.x - w / 2, cy: p.y + v * (r + 4 + h / 2 + d * h * 0.55)});
  }
  let box = null;
  for (const t of tries) {
    const b = {x0: t.x0, x1: t.x0 + w, y0: t.cy - h / 2, y1: t.cy + h / 2};
    if (b.x0 < 6 || b.x1 > plot.x1 + 10 || b.y0 < plot.y0 - 20 || b.y1 > plot.y1 + 10 || hit(b)) continue;
    const line = leaderOf(p, b, h);
    if (leaders.some(l => meets(l, b)) || (line && labels.some(o => meets(line, o)))) continue;
    box = b; break;
  }
  if (!box) { console.error("no room for " + p.label); box = {x0: p.x + r + 6, x1: p.x + r + 6 + w,
                                                              y0: p.y - h / 2, y1: p.y + h / 2}; }
  taken.push(box); labels.push(box); p.box = box;
  const line = leaderOf(p, box, h);
  if (line) { leaders.push(line); el("line", {...line, stroke: "#d1d5db"}); }
}

// Labels in the panel: one column in order of CER, as near to each point's height as the others allow.
const lh = 13 * 1.35, ltop = plot.y0 - 14, lbottom = plot.y1 + 14;
let prev = ltop - lh;
for (const p of apis) { p.ly = Math.max(p.y, prev + lh); prev = p.ly; }
let next = lbottom + lh;
for (const p of apis.slice().reverse()) { p.ly = Math.min(p.ly, next - lh); next = p.ly; }
const col = panel.x0 + 54;
for (const p of apis) {
  if (Math.abs(p.ly - p.y) > 1) el("polyline", {points: `${p.x + 8},${p.y} ${col - 12},${p.ly} ${col - 4},${p.ly}`,
                                                fill: "none", stroke: "#d1d5db"});
  if (width(p.label, 13, 500) > panel.x1 - col - 6) console.error("no room for " + p.label);
}

for (const p of pts.concat(apis))
  el("circle", {cx: p.x, cy: p.y, r: R(p), fill: C[p.kind], stroke: "#fff", "stroke-width": 2});
for (const p of pts)
  el("text", {x: p.box.x0, y: p.box.y1 - p.fs * 0.32, "font-size": p.fs, "font-weight": p.weight,
              fill: p.kind === "ours" ? C.ours : "#1f2937"}, p.label);
for (const p of apis)
  el("text", {x: col, y: p.ly + 4.5, "font-size": 13, "font-weight": 500, fill: "#1f2937"}, p.label);
</script></body></html>"""


def main():
    page = PAGE % dict(points=json.dumps(points()), w=WIDTH, h=HEIGHT, cut=json.dumps(CUT), xmax=XMAX)
    run = screenshot(page, "benchmarks-size.png", WIDTH, HEIGHT, "--virtual-time-budget=2000", "--enable-logging=stderr",
                     "--v=0")
    crowded = [line for line in run.stderr.splitlines() if "no room for" in line]
    if crowded:
        raise ValueError("Labels without room: " + "; ".join(crowded))


if __name__ == "__main__":
    main()
