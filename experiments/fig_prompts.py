"""Figure: what the spiral and heal writers are sent, at a high level.

    .venv/bin/python experiments/fig_prompts.py      → images/writer_prompts.svg (+ .png via rsvg-convert)

Two columns (the spiral writer, one call per rumination pattern; the heal writer, one call per kept
spiral card), each with its system prompt and user message, then the shared path from drafts to a
card: novelty filter, rewriter, deck. Example values are the context of a real session
(actions.context), for the "can't keep up a conversation" thought.
"""

import subprocess
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "images" / "writer_prompts"

W, PAD, GAP = 1600, 60, 40
COL = (W - 2 * PAD - GAP) // 2
INK, MUTED, LINE, CARD = "#1f1b2e", "#5d5a70", "#d9d6e3", "#f7f6fb"
SPIRAL, HEAL = "#4b3f8f", "#2f7fc9"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
CHAR = 0.46                                  # average glyph width per px of font size, for wrapping

svg = []


def text(x, y, s, size=20, color=INK, weight=400, anchor="start", italic=False, spacing=0):
    style = ' font-style="italic"' if italic else ""
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}"'
               f' letter-spacing="{spacing}"{style}>{escape(s)}</text>')


def wrap(s, width, size):
    words, lines, line = s.split(), [], ""
    for w in words:
        if len(line + " " + w) * size * CHAR > width and line:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return lines + [line]


def item(x, y, width, label, body, example=None, num=None, accent=INK):
    """One part of a prompt: a label, a line of description, maybe an example. Returns its height."""
    lines = wrap(body, width - 40, 18)
    ex = wrap(example, width - 56, 17) if example else []
    h = 42 + 24 * len(lines) + (32 + 23 * len(ex) if ex else 0) + 8
    svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{h}" rx="12" fill="{CARD}" stroke="{LINE}"/>')
    if num:
        svg.append(f'<circle cx="{x + 24}" cy="{y + 26}" r="13" fill="{accent}"/>')
        text(x + 24, y + 32, num, 15, "white", 700, "middle")
    text(x + (46 if num else 18), y + 32, label, 19, accent, 700)
    for i, ln in enumerate(lines):
        text(x + 18, y + 60 + 24 * i, ln, 18, MUTED)
    if ex:
        ey = y + 60 + 24 * len(lines) - 6
        svg.append(f'<rect x="{x + 18}" y="{ey}" width="{width - 36}" height="{14 + 23 * len(ex)}" rx="8" fill="white" stroke="{LINE}"/>')
        for i, ln in enumerate(ex):
            text(x + 30, ey + 23 + 23 * i, ln, 17, INK, italic=True)
    return h


def column(x, y, color, title, sub, system, user):
    svg.append(f'<rect x="{x}" y="{y}" width="{COL}" height="76" rx="16" fill="{color}"/>')
    text(x + 24, y + 34, title, 25, "white", 700)
    text(x + 24, y + 61, sub, 17, "white", 400)
    y += 100
    for heading, parts in (("SYSTEM PROMPT", system), ("USER MESSAGE", user)):
        text(x + 4, y + 18, heading, 15, MUTED, 700, spacing=3)
        y += 32
        for p in parts:
            y += item(x, y, COL, *p, accent=color) + 12
        y += 14
    return y


spiral_system = [
    ("Role", "You are one rumination pattern inside a person's mind: what it does, and its logic spelled out "
     "(never named in the card)."),
    ("Task", "The next thought they might have: one sentence, at most 30 words, first person, in the pattern's "
     "voice, leaning toward where the feeling goes if it worsens."),
    ("Spiral rules (tuned v10)", "Build it from their own words; one move per card; the pattern stays implicit; "
     "plain everyday words, no therapy terms."),
    ("Explore", "Start from the fresh scenarios dealt to this call, so the deck covers more of their life."),
    ("Drafts", "Write 3 candidates that differ from one another, each tagged with the scenarios it uses, the "
     "image, and 1–3 emotion words."),
]
heal_system = [
    ("Task", "A reappraisal per strategy: one short sentence in “you” or “I”, believable from where they are, "
     "leaving them a little lighter. No arguing, no lecturing."),
    ("Heal rules (tuned v2)", "A friend's plain voice; concrete, checkable things they said or did; no "
     "zoomed-out life lessons; no therapy talk (with plain vs. therapy-talk pairs)."),
    ("Strategies", "3 of the 7 decommit strategies, drawn by how often their cards were kept; each with its idea "
     "and the feeling to aim for."),
    ("Drafts", "3 candidates per strategy, each tagged with its strategy, the scenarios, the image, and the "
     "feeling it leaves."),
]
common = [
    ("Who they are", "The background sentence they wrote.", "Graduate researcher at MIT Media Lab, 30 years old, single, male", "1"),
    ("How they likely feel now", "Top 3 states of the agent's belief, and its valence.",
     "anxiety 36%, sadness 19%, fear 3% (valence 0.38)", "2"),
]
history = ("Their thoughts so far", "Their own thought, then every card they kept, with its pattern and feeling.",
           "[own, anxious] I feel like I won't be able to keep up a conversation with someone I meet", "4")
scenarios = ("What we imagine about their life", "The scenario log, strongest first: kept more than dropped, then least shown.",
             None, "5")
spiral_user = common + [
    ("Where it likely goes next, if it worsens", "The belief one step through Thornton & Tamir's transitions, "
     "unpleasant states only.", "anxiety 30%, sadness 21%, disgust 12%", "3"),
    history, scenarios,
    ("Fresh scenarios for this call", "A few unused scenarios dealt to this pattern only.", None, "+"),
]
heal_user = common + [
    ("Where it likely goes next, if it lifts", "The same step, neutral and pleasant states only.",
     "love 18%, joy 17%, hope 13%", "3"),
    history, scenarios,
    ("Already shown in Heal", "Every reappraisal shown so far: don't repeat its moments or images.", None, "+"),
    ("The storm thought to answer", "The kept spiral card this call reappraises.", None, "+"),
]

y0 = 120
text(PAD, 64, "What the tools are sent", 34, INK, 700)
text(PAD, 98, "Every card is written by one call to a tool; the user message has the same five parts in both stages.", 19, MUTED)
y1 = column(PAD, y0, SPIRAL, "Spiral tool", "one call per rumination pattern · 16 in parallel", spiral_system, spiral_user)
y2 = column(PAD + COL + GAP, y0, HEAL, "Heal tool", "one call per kept spiral card · in parallel", heal_system, heal_user)

# the shared path from drafts to a card
y = max(y1, y2) + 10
text(PAD + 4, y + 18, "THEN, FOR EVERY CARD", 15, MUTED, 700, spacing=3)
y += 36
steps = [("3 drafts", "candidates from the tool"),
         ("Novelty filter", "Jev: keep the draft least like anything already shown, if novelty ≥ 0.35; else drop the card"),
         ("Rewriter", "fits the chosen draft to their words and situation"),
         ("Deck", "shown to the person: keep, drop or edit")]
bw = (W - 2 * PAD - 3 * 44) // 4
for i, (head, body) in enumerate(steps):
    x = PAD + i * (bw + 44)
    lines = wrap(body, bw - 32, 17)
    h = 120
    svg.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{h}" rx="14" fill="{CARD}" stroke="{LINE}"/>')
    text(x + 18, y + 34, head, 20, INK, 700)
    for j, ln in enumerate(lines):
        text(x + 18, y + 62 + 22 * j, ln, 17, MUTED)
    if i < 3:
        ax = x + bw + 8
        svg.append(f'<path d="M {ax} {y + h / 2} L {ax + 24} {y + h / 2}" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#a)"/>')
H = y + 120 + PAD

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">'
       f'<defs><marker id="a" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{MUTED}"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
OUT.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str(W * 2), str(OUT.with_suffix(".svg")), "-o", str(OUT.with_suffix(".png"))], check=True)
print(f"→ {OUT}.svg, {OUT}.png ({W}×{H})")
