"""Figure: one spiral card for the same seed thought and the same rumination pattern, from the logs,
at three points in the design: not contextualized, contextualized (background + imagined scenarios),
and contextualized then rewritten to the person's shared context.

    .venv/bin/python experiments/fig_contextualize.py     → images/contextualize.svg (+ .png)

Sources (runs/): not contextualized = 20261119-223320 (background collected but not passed to the
tools); contextualized = the card's draft, rewritten = its text, both 20261126-175406.
"""

import json
import subprocess
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "images" / "contextualize"
PATTERN = "emotional_reasoning"
OLD, NEW = "20261119-223320", "20261126-175406"


def card(stem, field):
    e = json.loads((HERE / "runs" / f"{stem}.json").read_text())["agent"]["log"][0]
    c = next(c for c in e.get("deck", e.get("sky")) if c["theory"] == PATTERN)
    return c[field] if field in c else c["text"]


old, draft, rewritten = card(OLD, "text"), card(NEW, "draft"), card(NEW, "text")
seed = json.loads((HERE / "runs" / f"{NEW}.json").read_text())["psyche"]["initial_thought"]
# what the rewriter replaced: imagined details in the draft → the person's own context
IMAGINED = ["the group project", "my suggestion", "no one even saying no"]
GROUNDED = ["the class", "what I said", "no one even reacting"]
assert all(x in draft for x in IMAGINED) and all(x in rewritten for x in GROUNDED), "the logged cards changed"

INK, MUTED, LINE, CARD = "#1f1b2e", "#5d5a70", "#d9d6e3", "#f7f6fb"
SPIRAL, AMBER, GREEN = "#4b3f8f", "#b45309", "#15803d"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
W, PAD, GAP = 1600, 50, 96
CW = (W - 2 * PAD - 2 * GAP) // 3
svg = []


def words(text, marks, kind):
    """The text as words (split on its own spaces), each a list of (run, kind or None): marked phrases
    are found by character, so punctuation and dashes stay exactly where the card had them."""
    kinds = [None] * len(text)
    for m in marks:
        i = text.find(m)
        if i >= 0:
            kinds[i:i + len(m)] = [kind] * len(m)
    out, pos = [], 0
    for w in text.split(" "):
        runs, start = [], pos
        for j in range(pos, pos + len(w)):
            if j == pos or kinds[j] != kinds[j - 1]:
                runs.append([text[j], kinds[j]])
            else:
                runs[-1][0] += text[j]
        out.append(runs)
        pos += len(w) + 1
    return out


def wrapped(ws, width, size):
    lines, line, used = [], [], 0
    for w in ws:
        need = (sum(len(r) for r, _ in w) + 1) * size * 0.45
        if used + need > width and line:
            lines.append(line)
            line, used = [], 0
        line.append(w)
        used += need
    return lines + [line]


def text_block(x, y, ws, width, size=25, lh=36):
    lines = wrapped(ws, width, size)
    for j, line in enumerate(lines):
        parts = []
        for w in line:
            parts.append("".join(f'<tspan fill="{ {"imagined": AMBER, "grounded": GREEN}.get(k, INK) }" '
                                 f'font-weight="{700 if k else 400}"{" text-decoration=\"underline\"" if k else ""}>{escape(r)}</tspan>'
                                 for r, k in w))
        svg.append(f'<text x="{x}" y="{y + lh * j}" font-family="{FONT}" font-size="{size}" xml:space="preserve">'
                   + " ".join(parts) + "</text>")
    return len(lines)


# the seed thought and the pattern, across the top
svg.append(f'<text x="{PAD}" y="{PAD + 10}" font-family="{FONT}" font-size="17" font-weight="700" letter-spacing="3" fill="{MUTED}">SEED THOUGHT</text>')
svg.append(f'<text x="{PAD}" y="{PAD + 46}" font-family="{FONT}" font-size="26" fill="{INK}">“{escape(seed)}”</text>')
svg.append(f'<text x="{W - PAD}" y="{PAD + 10}" text-anchor="end" font-family="{FONT}" font-size="17" font-weight="700" letter-spacing="3" fill="{MUTED}">SPIRAL</text>')
svg.append(f'<text x="{W - PAD}" y="{PAD + 46}" text-anchor="end" font-family="{FONT}" font-size="26" font-weight="700" fill="{SPIRAL}">Emotional reasoning</text>')

top = PAD + 110
columns = [("1", "Not contextualized", "no background, no scenarios", words(old, [], None)),
           ("2", "Contextualized", "background + imagined scenarios", words(draft, IMAGINED, "imagined")),
           ("3", "Contextualized and rewritten", "rewritten to the person’s shared context", words(rewritten, GROUNDED, "grounded"))]
ch = 60 + 36 * max(len(wrapped(c[3], CW - 56, 25)) for c in columns) + 20
for i, (num, title, sub, segs) in enumerate(columns):
    x = PAD + i * (CW + GAP)
    svg.append(f'<circle cx="{x + 16}" cy="{top + 8}" r="16" fill="{SPIRAL}"/>')
    svg.append(f'<text x="{x + 16}" y="{top + 15}" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="white">{num}</text>')
    svg.append(f'<text x="{x + 44}" y="{top + 16}" font-family="{FONT}" font-size="23" font-weight="700" fill="{INK}">{escape(title)}</text>')
    svg.append(f'<text x="{x + 44}" y="{top + 44}" font-family="{FONT}" font-size="17" fill="{MUTED}">{escape(sub)}</text>')
    cy = top + 70
    svg.append(f'<rect x="{x}" y="{cy}" width="{CW}" height="{ch}" rx="20" fill="{CARD}" stroke="{LINE}" stroke-width="1.5"/>')
    text_block(x + 28, cy + 56, segs, CW - 56)
    if i < 2:
        ax = x + CW + 12
        svg.append(f'<path d="M {ax} {cy + ch / 2} L {ax + GAP - 26} {cy + ch / 2}" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#a)"/>')
        for k, label in enumerate(["+ background", "+ scenarios"] if i == 0 else ["+ rewriter"]):
            svg.append(f'<text x="{ax + (GAP - 26) / 2}" y="{cy + ch / 2 - 16 - 20 * (len(["+ background", "+ scenarios"] if i == 0 else [1]) - 1 - k)}" '
                       f'text-anchor="middle" font-family="{FONT}" font-size="15" fill="{MUTED}">{label}</text>')

# legend
ly = top + 70 + ch + 50
for k, (color, label) in enumerate(((AMBER, "imagined detail the person never mentioned"), (GREEN, "the rewriter’s replacement, from the person’s own context"))):
    x = PAD + k * 640
    svg.append(f'<text x="{x}" y="{ly}" font-family="{FONT}" font-size="19" font-weight="700" fill="{color}" text-decoration="underline">word</text>')
    svg.append(f'<text x="{x + 58}" y="{ly}" font-family="{FONT}" font-size="18" fill="{MUTED}">{escape(label)}</text>')
H = ly + PAD

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<defs><marker id="a" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{MUTED}"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
OUT.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str(W * 2), str(OUT.with_suffix(".svg")), "-o", str(OUT.with_suffix(".png"))], check=True)
print(f"→ {OUT}.png ({W}×{H})")
