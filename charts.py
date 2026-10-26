"""Charts across sessions: reward by stage, emotional change, and the reappraisal strategies used.

    .venv/bin/python charts.py runs/a.json runs/b.json runs/c.json [--out ../../website/week05/images]

Bars are the mean over sessions, error bars ±1 sample standard deviation, dots the sessions.
Writes reward.png, emotion.png and reappraisal.png. Reflections saved before replies were split
into pieces are re-judged piece by piece (from the Jev cache). Colours are the validated
dark-mode categorical steps (blue, orange, aqua) on a dark surface, to sit on the website.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#1a1a19", "#f0efec", "#c3c2b7", "#383835"
BLUE, ORANGE, AQUA = "#3987e5", "#d95926", "#199e70"
OUT = Path(__file__).parent.parent.parent / "website" / "week05" / "images"


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=11, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def sd(xs):
    return stdev(xs) if len(xs) > 1 else 0.0


def legend(ax, **kw):
    return ax.legend(frameon=False, fontsize=9, labelcolor=INK2, **kw)


def bars(ax, positions, groups, color, label, horizontal=False, width=0.36, signed=True):
    """Mean bars with ±1 sd and one dot per session; each labelled mean ± sd."""
    positions = list(positions)
    means, sds = [mean(g) for g in groups], [sd(g) for g in groups]
    # A count can't go below 0: its lower error bar stops there.
    err = [sds, sds] if signed else [[min(s_, m_) for m_, s_ in zip(means, sds)], sds]
    if horizontal:
        ax.barh(positions, means, height=width, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        ax.errorbar(means, positions, xerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    else:
        ax.bar(positions, means, width=width, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        ax.errorbar(positions, means, yerr=err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for pos, g in zip(positions, groups):
        offsets = [(i - (len(g) - 1) / 2) * 0.07 for i in range(len(g))]
        if horizontal:
            ax.scatter(g, [pos + o for o in offsets], s=22, color=INK2, edgecolor=SURFACE, linewidth=1, zorder=4)
        else:
            ax.scatter([pos + o for o in offsets], g, s=22, color=INK2, edgecolor=SURFACE, linewidth=1, zorder=4)
    fmt = "{:+.2f} ± {:.2f}" if signed else "{:.1f} ± {:.1f}"
    for pos, m_, s_, g in zip(positions, means, sds, groups):      # past the bar, its error and its dots
        if horizontal:
            ax.annotate(fmt.format(m_, s_), (max(m_ + s_, max(g)), pos), xytext=(8, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=8)
        else:
            edge = max(m_ + s_, max(g)) if m_ >= 0 else min(m_ - s_, min(g))
            ax.annotate(fmt.format(m_, s_), (pos, edge), xytext=(0, 6 if m_ >= 0 else -14),
                        textcoords="offset points", ha="center", color=INK2, fontsize=8)


# ---------------------------------------------------------------- loading


def load(path):
    """A saved session with its reflections judged piece by piece, and its metrics recomputed."""
    import env as E
    import metrics
    from env import Psyche
    d = json.loads(Path(path).read_text())
    p = d["psyche"]
    for r in p.get("reflections", []):
        if r["judged"] and "pieces" not in r["judged"]:
            r["judged"].setdefault("strategies_whole", r["judged"]["strategies"])
            r["judged"] |= E.judge_pieces(r["reply"], r["thoughts"], p["initial_thought"])
    d["metrics"] = metrics.compute(Psyche(**p), d["reward"])
    return d


# ---------------------------------------------------------------- charts


def reward_chart(runs, out):
    """Reward by stage: rumination (−Δv − 0.5Δa), reappraisal (+Δv − 0.5Δa) and the total."""
    keys = ["storm", "clearing", "total"]
    groups = [[r["metrics"]["reward"][k] for r in runs] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURFACE)
    style(ax, f"Reward by stage · mean ± sd over {len(runs)} sessions")
    bars(ax, range(len(keys)), groups, BLUE, "mean ± sd", width=0.5)
    ax.scatter([], [], s=22, color=INK2, label="one session")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(keys)), ["rumination\n−Δv − 0.5Δa", "reappraisal\n+Δv − 0.5Δa", "total"])
    ax.set_ylabel("reward", color=INK2, fontsize=9)
    legend(ax, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "reward.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def emotion_chart(runs, out):
    """Left: Δvalence and Δarousal, from the words named (start → end) and from the hidden state.
    Right: each session's named start → end in valence–arousal space, and the mean."""
    f = [r["metrics"]["feeling"] for r in runs]
    named = [[x["delta_valence"] for x in f], [x["delta_arousal"] for x in f]]
    hidden = [[x["hidden_delta_valence"] for x in f], [x["hidden_delta_arousal"] for x in f]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.2, 1]})
    style(a, f"Change in feeling · mean ± sd over {len(runs)} sessions")
    bars(a, [-0.2, 0.8], named, BLUE, "named words (NRC VAD)")
    bars(a, [0.2, 1.2], hidden, ORANGE, "hidden state")
    a.scatter([], [], s=22, color=INK2, label="one session")
    a.axhline(0, color=INK2, linewidth=0.8)
    a.set_xticks([0, 1], ["Δ valence (↑ more pleasant)", "Δ arousal (↓ calmer)"])
    a.set_ylim(-0.6, 1.0)
    legend(a, loc="upper right")

    style(b, "Named feeling, start → end")
    b.grid(axis="x", color=GRID, linewidth=0.6)
    b.axhspan(0, 0.5, xmin=0.5, xmax=1, color=AQUA, alpha=0.12, linewidth=0)
    b.text(0.97, 0.03, "target: pleasant, calm", color=INK2, fontsize=8, ha="right")
    b.axvline(0.5, color=GRID, linewidth=0.8)
    b.axhline(0.5, color=GRID, linewidth=0.8)
    starts = [(x["start"]["valence"], x["start"]["arousal"]) for x in f]
    ends = [(x["end"]["valence"], x["end"]["arousal"]) for x in f]
    for s, e in zip(starts, ends):
        b.annotate("", xy=e, xytext=s, arrowprops={"arrowstyle": "->", "color": INK2, "linewidth": 1.2, "alpha": 0.7})
    ms = (mean(v for v, _ in starts), mean(a_ for _, a_ in starts))
    me = (mean(v for v, _ in ends), mean(a_ for _, a_ in ends))
    b.annotate("", xy=me, xytext=ms, arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 2.5})
    b.plot([], [], color=INK2, linewidth=1.2, label="one session")
    b.plot([], [], color=BLUE, linewidth=2.5, label="mean")
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_xlabel("valence (unpleasant → pleasant)", color=INK2, fontsize=9)
    b.set_ylabel("arousal (calm → activated)", color=INK2, fontsize=9)
    legend(b, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "emotion.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def reappraisal_chart(runs, out):
    """How often each reappraisal strategy appears per session (reply pieces judged reappraisals),
    most used at the top."""
    from predictors import is_reappraisal
    per_run = []
    for r in runs:
        c = Counter()
        for ref in r["psyche"]["reflections"]:
            j = ref["judged"]
            if j and j["is_reappraisal"] >= is_reappraisal.THRESHOLD:
                c.update(x["strategy"] for x in j["pieces"] if x["is_reappraisal"] >= is_reappraisal.THRESHOLD)
        per_run.append(c)
    names = sorted({s for c in per_run for s in c}, key=lambda s: (-mean(c[s] for c in per_run), s))
    fig, a = plt.subplots(figsize=(9, 0.42 * len(names) + 2), facecolor=SURFACE)
    style(a, f"Reappraisal strategies used, per session · mean ± sd over {len(runs)} sessions")
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=GRID, linewidth=0.6)
    ys = list(range(len(names)))[::-1]                                   # most used at the top
    bars(a, ys, [[c[s] for c in per_run] for s in names], BLUE, "mean ± sd", horizontal=True,
         width=0.55, signed=False)
    a.scatter([], [], s=22, color=INK2, label="one session")
    a.set_yticks(ys, [s.replace("_", " ") for s in names])
    a.set_xlim(0, max(max(c[s] for c in per_run) for s in names) * 1.25)
    a.set_xlabel("reply pieces using it, per session", color=INK2, fontsize=9)
    legend(a, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "reappraisal.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--only", choices=["reward", "emotion", "reappraisal"])
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, chart in (("reward", reward_chart), ("emotion", emotion_chart), ("reappraisal", reappraisal_chart)):
        if not args.only or args.only == name:
            chart(runs, out)
    print(f"charts ({len(runs)} sessions) → {out}")


if __name__ == "__main__":
    main()
