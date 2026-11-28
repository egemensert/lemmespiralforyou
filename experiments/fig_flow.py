"""Figure: the flow from the person's thought through the writers, top to bottom.

    .venv/bin/python experiments/fig_flow.py      → images/writer_flow.svg (+ .png)

The thought → a row of 16 spiral tools (one per rumination pattern) → a row of 10 operator
tools (one per operator) → a row of 7 heal tools (one per decommit reappraisal strategy). A
tool is a triangle; the card it writes is a small rectangle below it. Brackets on the left group
the rows into the spiraling and healing stages.
"""

import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import actions as ac  # noqa: E402

OUT = HERE / "images" / "writer_flow"
SPIRAL, OPERATOR, HEAL = "#4b3f8f", "#7a4fb0", "#2f7fc9"
ROWS = [("Spiral tools", f"{len(ac.THEORIES)} rumination patterns", len(ac.THEORIES), SPIRAL),
        ("Operator tools", f"3 of {len(ac.OPERATORS)} per selected spiral", len(ac.OPERATORS), OPERATOR),
        ("Heal tools", f"3 of {len(ac.eligible(None))} per selected spiral", len(ac.eligible(None)), HEAL)]
INK, MUTED, LINE = "#1f1b2e", "#5d5a70", "#b9b6c6"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
W, LEFT, STEP = 1520, 340, 70                     # rows start right of the labels; writers STEP apart
ROW_Y = [250, 470, 690]                           # each row's triangle tips
H = ROW_Y[-1] + 220
CX = LEFT + (W - 40 - LEFT) / 2                   # the rows' centre line

svg = []


def t(x, y, s, size=18, color=INK, weight=400, anchor="start", spacing=0):
    svg.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" font-weight="{weight}" '
               f'text-anchor="{anchor}" letter-spacing="{spacing}">{escape(s)}</text>')


# the person's thought, centred over the rows
bw, bh, by = 260, 66, 40
svg.append(f'<rect x="{CX - bw / 2}" y="{by}" width="{bw}" height="{bh}" rx="14" fill="white" stroke="{INK}" stroke-width="2"/>')
t(CX, by + 42, "The person’s thought", 22, INK, 700, "middle")

# Two example spirals, to show how the rows link: operators continue a kept spiral card; heal answers
# the spiral's latest kept card (the continuation if one was kept, else the spiral card itself).
# (row, writer index) of the cards on each path; kept cards are filled.
PATHS = {
    "A": {"dash": "", "spiral": 2, "operators": [0, 2, 4], "op_kept": 2, "heal": [0, 1, 2], "heal_kept": 1,
          "label": "spiral A: an operator card was selected too, so Heal answers it"},
    "B": {"dash": "", "spiral": 13, "operators": [6, 8, 9], "op_kept": None, "heal": [4, 5, 6], "heal_kept": 6,
          "label": "spiral B: no operator card selected, so Heal answers the spiral card"},
}
used = {(0, i) for i in range(len(ac.THEORIES))} | {(1, o) for p in PATHS.values() for o in p["operators"]} \
    | {(2, h) for p in PATHS.values() for h in p["heal"]}         # writers that wrote a card this time
# Only the writers that got a card are drawn; each row's drawn writers are spaced evenly, in pool order.
xs = []
for r, (_, _, n, _) in enumerate(ROWS):
    drawn = [i for i in range(n) if (r, i) in used]
    xs.append({i: CX + STEP * (k - (len(drawn) - 1) / 2) for k, i in enumerate(drawn)})
kept = {(0, p["spiral"]) for p in PATHS.values()} | {(1, p["op_kept"]) for p in PATHS.values() if p["op_kept"] is not None} \
    | {(2, p["heal_kept"]) for p in PATHS.values()}


def link(r0, i0, r1, i1, dash):
    """From card (r0, i0) down to writer (r1, i1). A link that skips a row runs straight down past it
    (the spiral cards it starts from sit outside that row) and bends only below it."""
    x0, y0 = xs[r0][i0], ROW_Y[r0] + 46
    x1, y1 = xs[r1][i1], ROW_Y[r1] - 32
    start = f"M {x0} {y0}"
    if r1 - r0 > 1:
        y0 = ROW_Y[r1 - 1] + 60
        start += f" L {x0} {y0}"
    mid = (y0 + y1) / 2
    svg.append(f'<path d="{start} C {x0} {mid}, {x1} {mid}, {x1} {y1 - 4}" stroke="{INK}" stroke-width="1.8" '
               f'stroke-dasharray="{dash}" fill="none" stroke-opacity="0.75" marker-end="url(#s)"/>')


for p in PATHS.values():
    for o in p["operators"]:
        link(0, p["spiral"], 1, o, p["dash"])
    src = (1, p["op_kept"]) if p["op_kept"] is not None else (0, p["spiral"])
    for h in p["heal"]:
        link(*src, 2, h, p["dash"])

for r, ((title, sub, n, color), y) in enumerate(zip(ROWS, ROW_Y)):
    t(LEFT - 40, y + 18, title, 22, color, 700, "end")
    t(LEFT - 40, y + 44, sub, 17, MUTED, 400, "end")
    for i, x in xs[r].items():
        if r == 0:                                # the thought fans out to every spiral writer
            svg.append(f'<path d="M {CX} {by + bh} C {CX} {by + bh + 60}, {x} {y - 90}, {x} {y - 34}" stroke="{LINE}" stroke-width="1.2" fill="none"/>')
        svg.append(f'<path d="M {x - 13} {y - 30} L {x + 13} {y - 30} L {x} {y - 8} Z" fill="{color}"/>')     # the writer
        svg.append(f'<path d="M {x} {y - 4} L {x} {y + 10}" stroke="{color}" stroke-width="1.5"/>')
        on = (r, i) in kept
        svg.append(f'<rect x="{x - 26}" y="{y + 12}" width="52" height="34" rx="4" fill="{color}" '
                   f'fill-opacity="{0.9 if on else 0.12}" stroke="{color}" stroke-width="1.5"/>')     # its card

# legend, bottom right
lx, ly = W - 470, H - 34
svg.append(f'<path d="M {lx} {ly - 35} L {lx + 22} {ly - 35}" stroke="{INK}" stroke-width="2" stroke-opacity="0.75" marker-end="url(#s)"/>')
t(lx + 36, ly - 30, "depends on: the tool at the head uses the card at the tail", 16, MUTED)
svg.append(f'<rect x="{lx}" y="{ly - 14}" width="26" height="18" rx="3" fill="{INK}" fill-opacity="0.85"/>')
t(lx + 36, ly, "a card the person selected", 16, MUTED)


def bracket(y0, y1, label, color):
    x = 50
    svg.append(f'<path d="M {x + 14} {y0} L {x} {y0} L {x} {y1} L {x + 14} {y1}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    mid = (y0 + y1) / 2
    svg.append(f'<text x="{x - 14}" y="{mid}" transform="rotate(-90 {x - 14} {mid})" font-family="{FONT}" font-size="15" '
               f'font-weight="700" letter-spacing="3" fill="{color}" text-anchor="middle">{escape(label)}</text>')


bracket(ROW_Y[0] - 40, ROW_Y[1] + 56, "SPIRALING STAGE", SPIRAL)
bracket(ROW_Y[2] - 40, ROW_Y[2] + 56, "HEALING", HEAL)

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W + 20}" height="{H}" viewBox="-20 0 {W + 20} {H}">'
       f'<defs><marker id="a" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{LINE}"/></marker>'
       f'<marker id="s" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="7" markerHeight="7" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{INK}" fill-opacity="0.75"/></marker></defs>'
       f'<rect x="-20" width="{W + 20}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
OUT.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str((W + 20) * 2), str(OUT.with_suffix(".svg")), "-o", str(OUT.with_suffix(".png"))], check=True)
print(f"→ {OUT}.png ({W}×{H})")
