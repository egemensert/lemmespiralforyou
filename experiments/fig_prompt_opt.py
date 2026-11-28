"""Figures for the reflective prompt optimization (experiments/prompt_opt.py, data/prompt_opt/).

    .venv/bin/python experiments/fig_prompt_opt.py
        → images/prompt_opt_scores.png   test-set scores per round, spiral and heal
        → images/prompt_opt_examples.png one matched test card per slot, before (v0) and after, with scores

The after versions are the ones in the app: spiral v10, heal v2.
"""

import json
import subprocess
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "prompt_opt"
IMG = HERE / "images"
SPIRAL, HEAL, GUARD, INK, MUTED, GRID = "#4b3f8f", "#2f7fc9", "#9b98ad", "#1f1b2e", "#5d5a70", "#e6e4ee"
CHOSEN = {"spiral": 10, "heal": 2}

versions = sorted(int(p.name[1:]) for p in DATA.glob("v*") if p.is_dir())
summary = {v: json.loads((DATA / f"v{v}" / "summary.json").read_text()) for v in versions}

# ---------------------------------------------------------------- 1. scores per round (test set)
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": "#cfcdd8", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300, sharey=True)
for ax, (slot, color, target, guard, title) in zip(axes, (
        ("spiral", SPIRAL, "legible", "colloquial", "Spiral prompt"),
        ("heal", HEAL, "colloquial", "legible", "Heal prompt"))):
    t = [summary[v][f"{slot}.test"][target] for v in versions]
    g = [summary[v][f"{slot}.test"][guard] for v in versions]
    ax.plot(versions, g, color=GUARD, lw=2, marker="o", ms=3.5, label=f"{guard} (guard)")
    ax.plot(versions, t, color=color, lw=2, marker="o", ms=3.5, label=f"{target} (target)")
    c = CHOSEN[slot]
    ax.scatter([c], [summary[c][f"{slot}.test"][target]], s=70, facecolor="white", edgecolor=color, lw=2, zorder=5)
    ax.annotate(f"v{c}, in the app: {t[0]:.2f} → {t[c]:.2f}", (c, t[c]), xytext=(8 if slot == "heal" else -10, 12),
                textcoords="offset points", ha="left" if slot == "heal" else "right", fontsize=7.5, color=INK)
    ax.set_title(title)
    ax.set_xticks(versions)
    ax.set_xlabel("round (0 = original prompt)")
    ax.set_ylim(0.6, 1.0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
axes[0].set_ylabel("mean score, test sessions")
fig.tight_layout()
fig.savefig(IMG / "prompt_opt_scores.png", facecolor="white")
fig.savefig(IMG / "prompt_opt_scores.svg", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 2. before / after cards


def rows(v):
    return [json.loads(x) for x in (DATA / f"v{v}" / "rows.jsonl").read_text().splitlines()]


def pair(slot, case, pattern, before_starts, after_starts):
    """A matched test pair: same case and pattern (a heal deck has several spirals, so the cards are
    also picked by how they start)."""
    def pick(v, start):
        return next(r for r in rows(v) if r["slot"] == slot and r["case"] == case and r["pattern"] == pattern
                    and r["card"].startswith(start))
    return pick(0, before_starts), pick(CHOSEN[slot], after_starts)


EXAMPLES = [("spiral", SPIRAL, "legible", "What-if",
             *pair("spiral", "20261126-222923-708eb14d17", "what_if", "What if the next person", "What if the conversation")),
            ("heal", HEAL, "colloquial", "Contrast permission",
             *pair("heal", "20261018-224732", "contrast_permission", "Tonight she may be", "Even if the principal"))]

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
W, PAD, GAP, CW = 1600, 50, 90, 700
svg = []


def wrap(s, width, size):
    words, lines, line = s.split(), [], ""
    for w in words:
        if len(line + " " + w) * size * 0.46 > width and line:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return lines + [line]


def chip(x, y, label, value, strong, color):
    w = 150
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="16" fill="{color if strong else "white"}" '
               f'stroke="{color if strong else "#cfcdd8"}" stroke-width="1.5"/>')
    svg.append(f'<text x="{x + w / 2}" y="{y + 22}" text-anchor="middle" font-family="{FONT}" font-size="16" '
               f'font-weight="{700 if strong else 400}" fill="{"white" if strong else MUTED}">{label} {value:.2f}</text>')
    return w + 10


y = PAD
for slot, color, target, name, before, after in EXAMPLES:
    svg.append(f'<text x="{PAD}" y="{y + 20}" font-family="{FONT}" font-size="15" font-weight="700" letter-spacing="3" fill="{color}">'
               f'{escape(slot.upper())} · {escape(name.upper())}</text>')
    svg.append(f'<text x="{PAD}" y="{y + 50}" font-family="{FONT}" font-size="20" fill="{INK}">Their thought: “{escape(before["thought"])}”</text>')
    y += 76
    texts = [wrap(before["card"], CW - 56, 23), wrap(after["card"], CW - 56, 23)]
    ch = 40 + 32 * max(len(t) for t in texts) + 64
    for k, (label, r, lines) in enumerate((("Before · original prompt", before, texts[0]),
                                           (f"After · v{CHOSEN[slot]}", after, texts[1]))):
        x = PAD + k * (CW + GAP)
        svg.append(f'<text x="{x}" y="{y + 18}" font-family="{FONT}" font-size="17" font-weight="700" fill="{INK}">{escape(label)}</text>')
        cy = y + 30
        svg.append(f'<rect x="{x}" y="{cy}" width="{CW}" height="{ch}" rx="18" fill="#f7f6fb" stroke="#d9d6e3" stroke-width="1.5"/>')
        for j, ln in enumerate(lines):
            svg.append(f'<text x="{x + 28}" y="{cy + 44 + 32 * j}" font-family="{FONT}" font-size="23" fill="{INK}">{escape(ln)}</text>')
        cx = x + 28
        for metric in ("legible", "colloquial"):
            cx += chip(cx, cy + ch - 50, metric, r[metric], metric == target, color)
        if k == 0:
            ay = cy + ch / 2
            svg.append(f'<path d="M {x + CW + 14} {ay} L {x + CW + GAP - 14} {ay}" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#a)"/>')
    y += 30 + ch + 50
H = y

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<defs><marker id="a" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto">'
       f'<path d="M1 1 L11 6 L1 11 Z" fill="{MUTED}"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(svg) + "</svg>")
out = IMG / "prompt_opt_examples"
out.with_suffix(".svg").write_text(doc)
subprocess.run(["rsvg-convert", "-w", str(W * 2), str(out.with_suffix(".svg")), "-o", str(out.with_suffix(".png"))], check=True)
print("→ images/prompt_opt_scores.png, images/prompt_opt_examples.png")
for slot in ("spiral", "heal"):
    print(slot, {k: [summary[v][f"{slot}.test"][k] for v in (0, CHOSEN[slot])] for k in ("legible", "colloquial")})
