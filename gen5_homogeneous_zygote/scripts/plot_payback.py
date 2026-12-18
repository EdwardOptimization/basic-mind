"""Render a self-contained SVG from the archived 49P recheck. Standard library."""

import csv
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/homogeneous_zygote_v5/phase49p_capcost/fresh/recovery.csv"
INK = "#102f49"
SUB = "#48647a"
TEAL = "#006e65"
BAND = "#bfe6dc"


def draw():
    with DATA.open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    assert [int(d["U"]) for d in table] == list(range(1, 24))

    def at(j):
        return 85 + (j - 1) * 37.5

    def y(v):
        return 434 - (float(v) + 50) * 1.05

    def line(field):
        return [(at(j), y(d[field])) for j, d in enumerate(table, 1)]

    def xy(points):
        return " ".join(f"{a:.2f},{b:.2f}" for a, b in points)

    def onset(col):
        return 1 + max([int(d["U"]) for d in table if float(d[col]) <= 0], default=0)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 524" role="img" aria-labelledby="t d">',
        '<title id="t">Energy advantage of 36 versus 16 cells across 23 successive questions</title>',
        '<desc id="d">After paying for construction and demonstrations, mean energy difference is negative on the first question. The lower confidence bound stays positive from question six through question twenty-three.</desc>',
        '<rect width="1000" height="524" rx="16" fill="#f8fbfc"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]

    def label(x, y, t, size=15, color=SUB, weight=400, align="start"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{align}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(t)}</text>'
        )

    label(
        38,
        36,
        "49P    /    INDEPENDENT RECHECK      •      SHARED RULE      •      128 PAIRED WORLDS",
        14,
        TEAL,
        700,
    )
    label(
        38, 78, "When do 36 cells earn back the cost of 20 extra slots?", 28, INK, 700
    )
    label(38, 107, "Cumulative energy difference, 36 minus 16 cells", 16)
    for value in range(-50, 251, 50):
        color = "#547288" if value == 0 else "#d7e2e9"
        svg.append(f'<path stroke="{color}" d="M 85 {y(value)} H 910"/>')
        label(
            68,
            y(value) + 5,
            str(value).replace("-", "−"),
            14,
            INK if value == 0 else SUB,
            align="end",
        )
    svg.append(
        f'<polygon fill="{BAND}" points="{xy(line("upper") + line("lower")[::-1])}"/>'
    )
    svg.append(f'<path stroke="#547288" stroke-dasharray="5 5" d="M 85 {y(0)} H 910"/>')
    for j in (1, 4, 6, 8, 12, 16, 20, 23):
        label(
            at(j),
            458,
            str(j),
            15,
            INK if j in (4, 6) else SUB,
            700 if j in (4, 6) else 400,
            "middle",
        )
    svg.append(
        f'<polyline points="{xy(line("delta_E"))}" stroke="{TEAL}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>'
    )
    for j, (x, v) in enumerate(line("delta_E"), 1):
        r = 5 if j in (1, 4, 6, 23) else 2.7
        svg.append(f'<circle cx="{x}" cy="{v}" r="{r}" fill="{TEAL}"/>')
    for j, dy in [(1, 10), (23, -18)]:
        delta = float(table[j - 1]["delta_E"])
        label(
            at(j) + (12 if j == 23 else 66),
            y(delta) + dy,
            f"{delta:+.2f}".replace("-", "−"),
            17,
            INK,
            700,
            "end" if j == 23 else "start",
        )
    label(115, 169, "Positive through the last question", 16, INK, 700)
    label(115, 198, f"Mean from Q{onset('delta_E')}", 16, TEAL, 700)
    label(115, 224, f"Lower bound from Q{onset('lower')}", 16, TEAL, 700)
    label(498, 490, "Questions completed", 16, INK, 700, "middle")
    label(
        38,
        513,
        "Shading shows simultaneous 95% intervals across all 23 checkpoints. Each world averages both rule signs.",
        14,
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    sys.stdout.write(draw())
