"""Figure: how the initial emotional state is formed from the emotion chips the person picks.

    .venv/bin/python experiments/fig_initial_state.py      → images/initial_state.png (+ .svg)

(a) the chips, with the picked ones highlighted; (b) the picked words on the valence–arousal plane
(NRC-VAD, Mohammad 2018) and the Thornton & Tamir state each one is grouped under (vocab.py: by meaning,
except six words placed by nearest valence–arousal); (c) one-hot over the 18
states, normalized to one; (d) the initial state: 0.5 · (c) + 0.5 · uniform. Uses the app's own
vocabulary and lexicon values (vocab.py, emotions.py).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import emotions as em  # noqa: E402
from vocab import CARD  # noqa: E402

PICKED = ["anxious", "lonely", "overwhelmed"]
ACCENT, STATE, INK, MUTED, GRID, LIGHT = "#5b57e8", "#c96fd6", "#1f1b2e", "#6b6880", "#e6e4ee", "#cfcdd8"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": LIGHT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10})

named = em.named(PICKED)
uniform = 1 / len(em.STATES)
initial = em.start(PICKED)                                   # 0.5 · named + 0.5 · uniform, from the app
order = sorted(em.STATES, key=lambda s: em.VALENCE[s])      # bars ordered by valence, unpleasant at the top
picked_states = {em.WORDS[w] for w in PICKED}

fig = plt.figure(figsize=(7.2, 6.6), dpi=300, facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.05], wspace=0.5, hspace=0.45,
                      left=0.06, right=0.98, top=0.93, bottom=0.07)

# (a) the chips ----------------------------------------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
ax.set_title("a  The person picks emotion chips")
ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
words = sorted(w for ws in CARD.values() for w in ws)
x, y, row_h = 0.0, 0.97, 0.074
for w in words:
    width = 0.022 * len(w) + 0.05
    if x + width > 1.0:
        x, y = 0.0, y - row_h
    on = w in PICKED
    ax.add_patch(FancyBboxPatch((x, y - 0.056), width, 0.052, boxstyle="round,pad=0,rounding_size=0.026",
                                fc=ACCENT if on else "white", ec=ACCENT if on else LIGHT, lw=0.8))
    ax.text(x + width / 2, y - 0.030, w, ha="center", va="center", fontsize=6.3,
            color="white" if on else MUTED, fontweight="bold" if on else "normal")
    x += width + 0.012

# (b) valence–arousal plane ----------------------------------------------------------------------
ax = fig.add_subplot(gs[0, 1])
ax.set_title("b  Placed in valence–arousal (NRC-VAD),\n    grouped under one of 18 states")
ax.set_xlim(0, 1.05), ax.set_ylim(0, 1.05)
ax.set_xlabel("valence  (unpleasant → pleasant)"), ax.set_ylabel("arousal  (calm → activated)")
ax.grid(color=GRID, lw=0.6), ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for s in em.STATES:
    v, a = em.VALENCE[s], em.AROUSAL[s]
    hit = s in picked_states
    ax.scatter(v, a, s=46 if hit else 22, c=STATE if hit else "white", edgecolors=STATE if hit else "#a9a6b8",
               linewidths=1.2, zorder=3)
    if hit or s in ("joy", "satisfaction", "fear", "awe", "gratitude"):
        right = v > 0.8
        ax.annotate(s, (v, a), xytext=(-5 if right else 5, -3 if s != "fear" else 5), textcoords="offset points",
                    fontsize=6.5, ha="right" if right else "left",
                    color=INK if hit else MUTED, fontweight="bold" if hit else "normal")
for w in PICKED:
    v, a = em.WORD_VAD[w]
    sv, sa = em.VALENCE[em.WORDS[w]], em.AROUSAL[em.WORDS[w]]
    ax.add_patch(FancyArrowPatch((v, a), (sv, sa), arrowstyle="-|>", mutation_scale=7, color=ACCENT, lw=0.9,
                                 shrinkA=4, shrinkB=5, zorder=2))
    ax.scatter(v, a, s=30, marker="D", c=ACCENT, edgecolors="white", linewidths=0.8, zorder=4)
    off = {"anxious": (-8, 4), "overwhelmed": (6, -9), "lonely": (-7, -3)}[w]
    ax.annotate(f"“{w}”", (v, a), xytext=off, textcoords="offset points", ha="right" if off[0] < 0 else "left",
                fontsize=6.8, color=ACCENT, fontweight="bold")
ax.scatter([], [], marker="D", c=ACCENT, s=22, label="picked word")
ax.scatter([], [], c=STATE, s=30, label="its state")
ax.scatter([], [], c="white", edgecolors="#a9a6b8", s=18, label="other states")
ax.legend(loc="lower right", fontsize=6.5, frameon=False, handletextpad=0.3)


def bars(ax, title):
    ax.set_title(title)
    ax.set_xlim(0, 0.75)
    ax.set_yticks(range(len(order)), [s for s in order], fontsize=6.8)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("probability")
    for t in ax.get_yticklabels():
        if t.get_text() in picked_states:
            t.set_color(INK), t.set_fontweight("bold")


# (c) one-hot, normalized ------------------------------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
bars(ax, "c  One-hot over the 18 states,\n    normalized to one")
ys = range(len(order))
ax.barh(ys, [named[s] for s in order], height=0.62, color=STATE, edgecolor="white", linewidth=1)
for i, s in enumerate(order):
    if named[s]:
        ax.text(named[s] + 0.012, i, f"{named[s]:.2f}", va="center", fontsize=6.8, color=INK)
ax.text(0.74, len(order) - 0.6, "anxious, overwhelmed → anxiety\nlonely → sadness",
        ha="right", va="bottom", fontsize=6.5, color=MUTED)

# (d) the blend ----------------------------------------------------------------------------------
ax = fig.add_subplot(gs[1, 1])
bars(ax, "d  Initial state:\n    0.5 · one-hot + 0.5 · uniform")
ax.barh(ys, [0.5 * uniform] * len(order), height=0.62, color="#d9d7e2", edgecolor="white", linewidth=1,
        label="from uniform  (0.5 × 1/18)")
ax.barh(ys, [0.5 * named[s] for s in order], left=[0.5 * uniform] * len(order), height=0.62, color=STATE,
        edgecolor="white", linewidth=1, label="from the picked emotions  (0.5 × c)")
for i, s in enumerate(order):
    if named[s]:
        ax.text(initial[s] + 0.012, i, f"{initial[s]:.2f}", va="center", fontsize=6.8, color=INK)
ax.text(0.5 * uniform + 0.012, 0, f"{0.5 * uniform:.3f} each", va="center", fontsize=6.3, color=MUTED)
ax.legend(loc="lower right", fontsize=6.5, frameon=False, handlelength=1.2)

# the flow between panels
for (x0, y0), (x1, y1) in (((0.475, 0.73), (0.52, 0.73)), ((0.475, 0.25), (0.52, 0.25))):
    fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=9, color="#9b98ad", lw=1,
                                   connectionstyle="arc3,rad=-0.25" if x0 > x1 else "arc3"))

out = HERE / "images" / "initial_state"
fig.savefig(f"{out}.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
fig.savefig(f"{out}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.12)
print(f"→ {out}.png, {out}.svg")
print({s: round(p, 3) for s, p in sorted(initial.items(), key=lambda x: -x[1])[:3]}, "uniform", round(0.5 * uniform, 3))
