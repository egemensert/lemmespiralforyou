"""Figure: the spiral, operator and heal writer prompts as templates, variables only.

    .venv/bin/python experiments/fig_prompts_simple.py   → images/writer_prompts_simple.svg (+ .png)

Who they are and the scenario log are left out on purpose: they came later (found through the
logs) and are introduced with the improvements.
"""

import subprocess
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "images" / "writer_prompts_simple"
W, PAD, GAP = 2280, 60, 40
COL = (W - 2 * PAD - 2 * GAP) // 3
INK, MUTED, LINE, CARD = "#1f1b2e", "#5d5a70", "#d9d6e3", "#f7f6fb"
SPIRAL, OPERATOR, HEAL = "#4b3f8f", "#7a4fb0", "#2f7fc9"
SANS, MONO = "Helvetica Neue, Helvetica, Arial, sans-serif", "Menlo, SF Mono, Consolas, monospace"
LINE_H = 46

svg = []


def line(x, y, parts, color):
    """One template line: plain text in ink, [variables] in the column's colour."""
    spans = "".join(f'<tspan fill="{color if var else INK}" font-weight="{700 if var else 400}">{escape(t)}</tspan>'
                    for t, var in parts)
    svg.append(f'<text x="{x}" y="{y}" font-family="{MONO}" font-size="22" xml:space="preserve">{spans}</text>')


def template(x, y, color, title, sub, rows):
    svg.append(f'<rect x="{x}" y="{y}" width="{COL}" height="76" rx="16" fill="{color}"/>')
    svg.append(f'<text x="{x + 24}" y="{y + 34}" font-family="{SANS}" font-size="25" font-weight="700" fill="white">{escape(title)}</text>')
    svg.append(f'<text x="{x + 24}" y="{y + 61}" font-family="{SANS}" font-size="17" fill="white">{escape(sub)}</text>')
    top = y + 96
    h = 40 + LINE_H * len(rows)
    svg.append(f'<rect x="{x}" y="{top}" width="{COL}" height="{h}" rx="14" fill="{CARD}" stroke="{LINE}"/>')
    for i, parts in enumerate(rows):
        indent = 28 if parts and parts[0][0].startswith("  ") else 0
        line(x + 28 + indent, top + 50 + LINE_H * i, [(t.lstrip() if j == 0 else t, v) for j, (t, v) in enumerate(parts)], color)
    return top + h


SYSTEM = {
    "operator": [[("System prompt:", False)],
                 [("  Technique: ", False), ("[rumination pattern]", True)],
                 [("  Operators: ", False), ("[3 operators]", True)],
                 [("  Explanation: ", False), ("[each operator's move]", True)],
                 [("  Rules: ", False), ("[writing rules]", True)]],
    "worsens": [[("System prompt:", False)],
                [("  Technique: ", False), ("[rumination pattern]", True)],
                [("  Explanation: ", False), ("[what it does, its logic]", True)],
                [("  Rules: ", False), ("[writing rules]", True)]],
    "lifts": [[("System prompt:", False)],
              [("  Techniques: ", False), ("[3 reappraisal strategies]", True)],
              [("  Explanation: ", False), ("[each strategy's idea]", True)],
              [("  Rules: ", False), ("[writing rules]", True)]],
}


def rows(direction, extra=(), system=None):
    return [*SYSTEM[system or direction],
            [],
            [("How they likely feel now:", False)],
            [("  [top 3 emotions of v]", True)],
            [(f"Where it likely goes next, if it {direction}:", False)],
            [("  [top 3 emotions of v′]", True)],
            [("Their thoughts so far:", False)],
            [("  [initial thought]", True)],
            [("  [selected thoughts]", True)],
            *extra]


def stage(x0, x1, y, label, color):
    """A bar over the writers that belong to one stage, with its name."""
    svg.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="46" rx="12" fill="{color}" fill-opacity="0.12" stroke="{color}" stroke-width="2"/>')
    svg.append(f'<text x="{(x0 + x1) / 2}" y="{y + 31}" text-anchor="middle" font-family="{SANS}" font-size="21" '
               f'font-weight="700" letter-spacing="4" fill="{color}">{escape(label)}</text>')


stage(PAD, PAD + 2 * COL + GAP, 30, "SPIRALING STAGE", SPIRAL)
stage(PAD + 2 * (COL + GAP), PAD + 3 * COL + 2 * GAP, 30, "HEALING STAGE", HEAL)
y = 100
b1 = template(PAD, y, SPIRAL, "Spiral tool", "first deck · one call per rumination pattern", rows("worsens"))
b2 = template(PAD + COL + GAP, y, OPERATOR, "Operator tool", "follow-up decks · one call per selected spiral thought",
              rows("worsens", [[("The spiral to continue: ", False), ("[...]", True)]], system="operator"))
b3 = template(PAD + 2 * (COL + GAP), y, HEAL, "Heal tool", "one call per selected spiral thought",
              rows("lifts", [[("The spiral thought to answer: ", False), ("[...]", True)]]))
H = max(b1, b2, b3) + PAD

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
OUT.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str(W * 2), str(OUT.with_suffix(".svg")), "-o", str(OUT.with_suffix(".png"))], check=True)
print(f"→ {OUT}.png ({W}×{H})")
