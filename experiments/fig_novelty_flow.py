"""Figure: the current flow, with the scenario tool and the novelty filter.

    .venv/bin/python experiments/fig_novelty_flow.py     → images/novelty_flow.svg (+ .png)

The person's thought → the scenario tool, which spawns many imagined scenarios → 16 spiral tools,
each drafting 3 candidates → the novelty band: a tool's most novel draft passes if its novelty is
≥ 0.35, else the slot is stuck → the visible spirals; the person selects some → 3 heal tools per
selected spiral, 3 drafts each → the novelty band again → the visible heal cards. The example uses
the measured rates at 0.35 (a quarter of spiral slots stuck, a few heal slots stuck).
"""

import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import actions as ac  # noqa: E402

OUT = HERE / "images" / "novelty_flow"
SCEN, SPIRAL, HEAL, BAND, QBAND = "#0f766e", "#4b3f8f", "#2f7fc9", "#d97706", "#15803d"
INK, MUTED, LINE = "#1f1b2e", "#5d5a70", "#b9b6c6"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
W, LEFT, STEP = 1540, 360, 70
CX = LEFT + (W - 40 - LEFT) / 2

N_SPIRAL = len(ac.THEORIES)
STUCK_SPIRAL = {4, 9, 10, 14}                    # stuck at novelty: a quarter, as measured at 0.35
STUCK_SPIRAL_Q = {15}                            # stuck at quality: no draft both novel enough and readable
SELECTED = [2, 7, 12]                            # the spirals the person selects
STUCK_HEAL = {(1, 2)}                            # (group, tool): stuck at novelty
STUCK_HEAL_Q = {(2, 0)}                          # stuck at quality

Y = {"thought": 40, "scen_tool": 150, "scen": 225, "spiral": 360, "band1": 460, "qband1": 520, "visible1": 590,
     "heal": 750, "band2": 850, "qband2": 910, "visible2": 980}
H = Y["visible2"] + 190
svg = []


def t(x, y, s, size=18, color=INK, weight=400, anchor="start", spacing=0, italic=False):
    st = ' font-style="italic"' if italic else ""
    svg.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" font-weight="{weight}" '
               f'text-anchor="{anchor}" letter-spacing="{spacing}"{st}>{escape(s)}</text>')


def label(y, title, sub, color):
    t(LEFT - 40, y + 6, title, 21, color, 700, "end")
    if sub:
        t(LEFT - 40, y + 30, sub, 16, MUTED, 400, "end")


def tool(x, y, color, faded=False):
    op = 0.3 if faded else 1
    svg.append(f'<path d="M {x - 13} {y - 30} L {x + 13} {y - 30} L {x} {y - 8} Z" fill="{color}" fill-opacity="{op}"/>')


def drafts(x, y, color, faded=False):
    """Three stacked drafts under a tool."""
    op = 0.35 if faded else 1
    for k in (2, 1, 0):
        svg.append(f'<rect x="{x - 24 + 4 * k}" y="{y + 4 - 4 * k}" width="44" height="26" rx="3" fill="white" '
                   f'stroke="{color}" stroke-width="1.3" stroke-opacity="{op}"/>')
        svg.append(f'<rect x="{x - 24 + 4 * k}" y="{y + 4 - 4 * k}" width="44" height="26" rx="3" fill="{color}" fill-opacity="{0.12 * op}"/>')


def card(x, y, color, selected=False):
    svg.append(f'<rect x="{x - 26}" y="{y}" width="52" height="34" rx="4" fill="{color}" '
               f'fill-opacity="{0.9 if selected else 0.14}" stroke="{color}" stroke-width="1.5"/>')


def vline(x, y0, y1, color=LINE, width=1.4, arrow=False):
    m = ' marker-end="url(#a)"' if arrow else ""
    svg.append(f'<path d="M {x} {y0} L {x} {y1}" stroke="{color}" stroke-width="{width}"{m}/>')


def stuck(x, y, color=BAND):
    """A slot no draft gets through: it stops at the band."""
    svg.append(f'<path d="M {x - 8} {y - 8} L {x + 8} {y + 8} M {x + 8} {y - 8} L {x - 8} {y + 8}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')


def band(y, title, text, color=BAND):
    x0, x1 = LEFT - 10, W - 20
    svg.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="30" rx="8" fill="{color}" fill-opacity="0.12" '
               f'stroke="{color}" stroke-width="1.5" stroke-dasharray="6 5"/>')
    t(LEFT - 40, y + 13, title, 19, color, 700, "end")
    t(LEFT - 40, y + 35, text, 15, color, 400, "end")


# the thought and the scenario tool
bw, bh = 300, 60
svg.append(f'<rect x="{CX - bw / 2}" y="{Y["thought"]}" width="{bw}" height="{bh}" rx="14" fill="white" stroke="{INK}" stroke-width="2"/>')
t(CX, Y["thought"] + 38, "The person’s thought", 22, INK, 700, "middle")
vline(CX, Y["thought"] + bh, Y["scen_tool"] - 34, INK, 1.8, arrow=True)
tool(CX, Y["scen_tool"], SCEN)
label(Y["scen_tool"] - 22, "Scenario tool", "background + thought", SCEN)

# the scenarios it spawns
n_scen = 26
sx = [CX + 26 * (i - (n_scen - 1) / 2) for i in range(n_scen)]
for x in sx:
    svg.append(f'<path d="M {CX} {Y["scen_tool"] - 6} C {CX} {Y["scen"] - 30}, {x} {Y["scen"] - 40}, {x} {Y["scen"] - 2}" stroke="{SCEN}" stroke-opacity="0.35" stroke-width="1" fill="none"/>')
    svg.append(f'<rect x="{x - 9}" y="{Y["scen"]}" width="18" height="18" rx="4" fill="{SCEN}" fill-opacity="0.75"/>')
label(Y["scen"] + 4, "Scenarios", "each spiral builds on one or two", SCEN)

# spiral tools, three drafts each
xs = [CX + STEP * (i - (N_SPIRAL - 1) / 2) for i in range(N_SPIRAL)]
# Each spiral tool builds on one or two specific scenarios (its card cites them), spread over the row;
# a few scenarios go unused, as in a real session.
FEEDS = {i: sorted({round(i * (n_scen - 1) / (N_SPIRAL - 1))} | ({round(i * (n_scen - 1) / (N_SPIRAL - 1)) + 1} if i % 3 == 1 else set()))
         for i in range(N_SPIRAL)}
for i, x in enumerate(xs):
    for j in FEEDS[i]:
        j = min(j, n_scen - 1)
        mid = (Y["scen"] + 20 + Y["spiral"] - 34) / 2
        svg.append(f'<path d="M {sx[j]} {Y["scen"] + 20} C {sx[j]} {mid}, {x} {mid}, {x} {Y["spiral"] - 34}" '
                   f'stroke="{SCEN}" stroke-opacity="0.45" stroke-width="1.3" fill="none"/>')
for i, x in enumerate(xs):
    faded = i in STUCK_SPIRAL or i in STUCK_SPIRAL_Q
    tool(x, Y["spiral"], SPIRAL, faded)
    drafts(x, Y["spiral"], SPIRAL, faded)
    if i in STUCK_SPIRAL:
        vline(x, Y["spiral"] + 34, Y["band1"] + 15, LINE)
        stuck(x, Y["band1"] + 15)
    elif i in STUCK_SPIRAL_Q:
        vline(x, Y["spiral"] + 34, Y["qband1"] + 15, LINE)
        stuck(x, Y["qband1"] + 15, QBAND)
    else:
        vline(x, Y["spiral"] + 34, Y["visible1"] - 4, SPIRAL, 1.4, arrow=True)
        card(x, Y["visible1"], SPIRAL, selected=i in SELECTED)
label(Y["spiral"] - 2, "Spiral tools", "3 drafts each", SPIRAL)
band(Y["band1"], "Novelty filter", "drafts ≥ 0.35, most novel first")
band(Y["qband1"], "Quality filter", "legible & colloquial ≥ 0.6, else next draft", QBAND)
label(Y["visible1"] + 14, "Visible spirals", "filled: selected", SPIRAL)

# heal tools: three per selected spiral, three drafts each
for g, s in enumerate(SELECTED):
    for k, dx in enumerate((-STEP, 0, STEP)):
        x = xs[s] + dx
        faded = (g, k) in STUCK_HEAL or (g, k) in STUCK_HEAL_Q
        svg.append(f'<path d="M {xs[s]} {Y["visible1"] + 36} C {xs[s]} {Y["heal"] - 80}, {x} {Y["heal"] - 90}, {x} {Y["heal"] - 36}" '
                   f'stroke="{INK}" stroke-opacity="0.7" stroke-width="1.6" fill="none" marker-end="url(#s)"/>')
        tool(x, Y["heal"], HEAL, faded)
        drafts(x, Y["heal"], HEAL, faded)
        if (g, k) in STUCK_HEAL:
            vline(x, Y["heal"] + 34, Y["band2"] + 15, LINE)
            stuck(x, Y["band2"] + 15)
        elif (g, k) in STUCK_HEAL_Q:
            vline(x, Y["heal"] + 34, Y["qband2"] + 15, LINE)
            stuck(x, Y["qband2"] + 15, QBAND)
        else:
            vline(x, Y["heal"] + 34, Y["visible2"] - 4, HEAL, 1.4, arrow=True)
            card(x, Y["visible2"], HEAL)
label(Y["heal"] - 2, "Heal tools", "3 per selected spiral, 3 drafts each", HEAL)
band(Y["band2"], "Novelty filter", "drafts ≥ 0.35, most novel first")
band(Y["qband2"], "Quality filter", "legible & colloquial ≥ 0.6, else next draft", QBAND)
label(Y["visible2"] + 14, "Visible heal cards", None, HEAL)


def bracket(y0, y1, text, color):
    x = 50
    svg.append(f'<path d="M {x + 14} {y0} L {x} {y0} L {x} {y1} L {x + 14} {y1}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    mid = (y0 + y1) / 2
    svg.append(f'<text x="{x - 14}" y="{mid}" transform="rotate(-90 {x - 14} {mid})" font-family="{FONT}" font-size="15" '
               f'font-weight="700" letter-spacing="3" fill="{color}" text-anchor="middle">{escape(text)}</text>')


bracket(Y["spiral"] - 40, Y["visible1"] + 40, "SPIRALING STAGE", SPIRAL)
bracket(Y["heal"] - 40, Y["visible2"] + 40, "HEALING STAGE", HEAL)

# legend
lx, ly = LEFT, H - 60
tool(lx + 13, ly + 22, INK)
t(lx + 36, ly + 4, "tool", 16, MUTED)
drafts(lx + 120, ly - 12, INK)
t(lx + 160, ly + 4, "3 drafts", 16, MUTED)
stuck(lx + 280, ly - 1)
stuck(lx + 304, ly - 1, QBAND)
t(lx + 322, ly + 4, "stuck: no draft both new and readable", 16, MUTED)
svg.append(f'<rect x="{lx + 720}" y="{ly - 13}" width="30" height="20" rx="3" fill="{INK}" fill-opacity="0.85"/>')
t(lx + 760, ly + 4, "selected by the person", 16, MUTED)

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W + 20}" height="{H}" viewBox="-20 0 {W + 20} {H}">'
       f'<defs><marker id="a" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="7" markerHeight="7" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="context-stroke"/></marker>'
       f'<marker id="s" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="7" markerHeight="7" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{INK}" fill-opacity="0.75"/></marker></defs>'
       f'<rect x="-20" width="{W + 20}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
OUT.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str((W + 20) * 2), str(OUT.with_suffix(".svg")), "-o", str(OUT.with_suffix(".png"))], check=True)
print(f"→ {OUT}.png ({W + 20}×{H})")
