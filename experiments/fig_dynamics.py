"""Figure: how the emotional state moves after a deck.

    .venv/bin/python experiments/fig_dynamics.py      → images/state_dynamics.png (+ .svg)

(a) Thornton & Tamir's transition matrix T (study 3, hours apart); (b) the app's step T' = 0.8 I + 0.2 T
(minutes apart: the emotion mostly stays; the diagonal is drawn in solid ink with its range, and the
off-diagonal, at most 0.2 × T, gets its own color scale so its structure stays visible); (c) one update: the previous state v, drifted T'v, the
kept cards' average u, and the next state v' = 0.5 u + 0.5 T'v. The example continues the
initial-state figure (anxious, lonely, overwhelmed) and keeps five cards read as sad, sad, anxious,
sad, happy (one-hot here for readability; Jev gives each card a full distribution over the 18).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import emotions as em  # noqa: E402

STATE, CARDS, INK, MUTED, GRID = "#c96fd6", "#5b57e8", "#1f1b2e", "#6b6880", "#e6e4ee"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"], "font.size": 8,
                     "axes.edgecolor": "#cfcdd8", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "axes.titlepad": 9})
seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#e3e1fb", "#a9a5f2", "#5b57e8", "#2a2583"])

order = sorted(em.STATES, key=lambda s: em.VALENCE[s])
T = [[em.T_DATA[a][b] for b in order] for a in order]
Tp = [[em.STAY * (a == b) + (1 - em.STAY) * em.T_DATA[a][b] for b in order] for a in order]

v = em.start(["anxious", "lonely", "overwhelmed"])
drift = em.advance(v)
cards = [["sad"], ["sad"], ["anxious"], ["sad"], ["happy"]]
u = {s: sum(em.tags(t)[s] for t in cards) / len(cards) for s in em.STATES}
nxt = em.step(v, thoughts=cards)

fig = plt.figure(figsize=(7.2, 9.0), dpi=300, facecolor="white")
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.08], hspace=0.6)
top = gs[0].subgridspec(1, 5, width_ratios=[1, 0.045, 0.2, 1, 0.045], wspace=0.08)
bottom = gs[1].subgridspec(1, 4, wspace=0.12)


def heat(ax, M, title, labels_y, vmax):
    im = ax.imshow(M, cmap=seq, vmin=0, vmax=vmax, aspect="equal")
    ax.set_title(title)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=5.6)
    ax.set_yticks(range(len(order)), order if labels_y else [], fontsize=5.6)
    ax.tick_params(length=0)
    ax.set_xlabel("next emotion", fontsize=7)
    if labels_y:
        ax.set_ylabel("current emotion", fontsize=7)
    for side in ax.spines.values():
        side.set_visible(False)
    return im


import numpy as np  # noqa: E402

tmax = max(max(r) for r in T)
off = np.ma.masked_array(Tp, mask=np.eye(len(order), dtype=bool))      # T′ without its diagonal
diag = [Tp[i][i] for i in range(len(order))]
for k, (M, title, vmax, label_y, ticks) in enumerate((
        (T, "a  Thornton & Tamir's transitions T\n    (reports hours apart)", tmax, True, [0, 0.1, 0.2]),
        (off, "b  The app's step  T′ = 0.8 · I + 0.2 · T\n    (minutes apart: mostly stays)", float(off.max()), False,
         [0, 0.01, 0.02, 0.03]))):
    ax = fig.add_subplot(top[3 * k])
    im = heat(ax, M, title, label_y, vmax)
    if k == 1:                                     # the diagonal on its own: solid ink, labelled
        ax.imshow(np.ma.masked_array(np.ones((len(order), len(order))), mask=~np.eye(len(order), dtype=bool)),
                  cmap=LinearSegmentedColormap.from_list("ink", [INK, INK]), vmin=0, vmax=1, aspect="equal")
        ax.text(0.0, -0.455, "■", transform=ax.transAxes, fontsize=9, color=INK, va="center")
        ax.text(0.045, -0.47, f"diagonal, staying in the same emotion: {min(diag):.2f}–{max(diag):.2f}\n"
                "the colours show the off-diagonal, 0.2 · T", transform=ax.transAxes, fontsize=6.3, color=INK,
                va="center", linespacing=1.4)
    cb = fig.colorbar(im, cax=fig.add_subplot(top[3 * k + 1]), format="%.2g")
    cb.set_ticks(ticks)
    cb.outline.set_visible(False), cb.ax.tick_params(labelsize=5.5, length=0)
    cb.set_label("P(next | current)" if k == 0 else "off-diagonal P(next | current)", fontsize=6.5)

columns = [("v", "previous state", v, STATE), ("T′v", "after drift", drift, STATE),
           ("u", "kept cards' emotions\n(sad, sad, anxious, sad, happy)", u, CARDS), ("v′", "0.5 · u + 0.5 · T′v", nxt, STATE)]
for i, (sym, sub, vec, color) in enumerate(columns):
    ax = fig.add_subplot(bottom[i])
    ax.barh(range(len(order)), [vec[s] for s in order], height=0.66, color=color, edgecolor="white", linewidth=0.8)
    ax.set_xlim(0, 0.65), ax.invert_yaxis()
    ax.set_yticks(range(len(order)), order if i == 0 else [], fontsize=6.4)
    ax.tick_params(axis="y", length=0), ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color=GRID, lw=0.5), ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{sym}", fontsize=11, loc="center", pad=22)
    ax.text(0.5, 1.012, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=MUTED)
    for j, s in enumerate(order):
        if vec[s] >= 0.1:
            ax.text(vec[s] + 0.015, j, f"{vec[s]:.2f}", va="center", fontsize=6, color=INK)
    if color == STATE:
        ax.text(0.5, -0.11, f"valence {em.valence(vec):.2f} · arousal {em.arousal(vec):.2f}", transform=ax.transAxes,
                ha="center", fontsize=6.2, color=INK)
    if i < 3:
        ax.annotate("", xy=(1.13, 0.5), xytext=(1.0, 0.5), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "-|>", "color": "#9b98ad", "lw": 1})
first = fig.axes[-4].get_position()
fig.text(first.x0, first.y1 + 0.052, "c  One update after a deck", fontsize=10, fontweight="bold", color=INK)

out = HERE / "images" / "state_dynamics"
fig.savefig(f"{out}.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
fig.savefig(f"{out}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.12)
print(f"→ {out}.png")
print("diag of T: mean", round(sum(T[i][i] for i in range(18)) / 18, 3), "| v' top:",
      {s: round(p, 3) for s, p in sorted(nxt.items(), key=lambda x: -x[1])[:3]})
