"""Reconstruct the compression and decision comparison from public daily rows."""

import csv
import json
import math
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "evidence"
scores = json.loads((root / "replay/summary.json").read_text())["decisions"]
with (root / "replay/decisions.csv").open(encoding="utf8", newline="") as source:
    daily = [r for r in csv.DictReader(source) if r["policy"] == "peak"]
image = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 562" role="img">',
    "<title>Realized peak comparison and paired in-bank compression error</title>",
    '<rect width="1160" height="562" rx="16" fill="#f5f7f2"/>',
    '<g font-family="Arial, Helvetica, sans-serif">',
]
green = "#006957"
ink = "#1a3832"
dim = "#516960"
amber = "#a34217"
light = "#d8e2dc"


def label(x, y, text, n=16, col=ink, bold=False, anchor="start"):
    image.append(
        f'<text x="{x}" y="{y}" font-size="{n}" fill="{col}" text-anchor="{anchor}" '
        f'font-weight="{700 if bold else 400}">{escape(str(text))}</text>'
    )


def line(x, y, xx, yy, col=light, w=1):
    image.append(f'<path stroke="{col}" stroke-width="{w}" d="M{x} {y}L{xx} {yy}"/>')


label(33, 38, "PEAKTRELLIS    /    SIX SIMULATED CAMPUSES", 14, green, True)
label(33, 80, "Smaller scenario sets, measurable decision error", 30, ink, True)
label(
    33,
    110,
    f"{len(daily)} complete days   /   84 joint scenarios per forecast   /   10 retained by the compressed planner",
    17,
    dim,
)
label(33, 161, "Mean realized peak", 21, ink, True)
label(33, 187, "Lower is better   ·   % of site capacity", 15, dim)
for t in (89, 91, 93, 95, 97):
    x = 194 + (t - 88.5) * 37
    line(x, 211, x, 456)
    label(x, 481, t, 14, dim, False, "middle")
for i, (key, caption, col) in enumerate(
    (
        ("uniform", "Uniform", dim),
        ("weekly", "Last week", dim),
        ("chronos", "Chronos-2", dim),
        ("graph", "Graph median", dim),
        ("peak", "Compressed", amber),
        ("full", "Full CVaR", green),
        ("mean", "Mean only", green),
        ("oracle", "Hindsight", dim),
    )
):
    y = 223 + 32 * i
    score = scores[key]["peak"] * 100
    label(33, y + 5, caption, 16, col, True)
    px = 194 + (score - 88.5) * 37
    line(194, y, px, y, col, 3)
    image.append(f'<circle cx="{px}" cy="{y}" r="6" fill="{col}"/>')
    label(572, y + 5, f"{score:.2f}", 16, col, True, "end")
line(598, 145, 598, 485)
label(633, 161, "Does the bound hold?", 21, ink, True)
label(633, 187, "Each point is a day   ·   both axes in percentage points", 15, dim)
cap = math.ceil(100 * max(float(row["posterior"]) for row in daily))


def xx(x):
    return 688 + 389 * x / cap


def yy(y):
    return 444 - 219 * y / cap


for tick in range(0, cap + 1, max(1, math.ceil(cap / 6))):
    line(xx(tick), yy(0), xx(tick), yy(cap))
    line(xx(0), yy(tick), xx(cap), yy(tick))
    label(xx(tick), 466, tick, 13, dim, False, "middle")
    label(673, yy(tick) + 4, tick, 13, dim, False, "end")
line(xx(0), yy(0), xx(cap), yy(cap), amber, 1.8)
label(682, 214, "Actual bank gap", 14, dim, True)
label(880, 490, "Certified upper bound", 14, dim, True, "middle")
for row in daily:
    a, b = 100 * float(row["posterior"]), 100 * float(row["bank_gap"])
    image.append(f'<circle cx="{xx(a):.2f}" cy="{yy(b):.2f}" r="3" fill="{green}" opacity=".46"/>')
label(
    33,
    535,
    "The diagonal marks equality. The certificate covers optimization error on the input scenarios only.",
    16,
    dim,
)
image.append("</g></svg>")
(root / "decisions.svg").write_text("\n".join(image) + "\n", encoding="utf8", newline="\n")
