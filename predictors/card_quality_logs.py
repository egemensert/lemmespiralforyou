"""Score every card in past runs for legibility, colloquialism and novelty (card_quality.py), to see
their distributions before setting thresholds.

Legibility is judged with the context the agent had when it wrote the card: the person's
background, their initial thought, and the cards they had kept in earlier decks. Novelty is judged
against every card shown before it in the same section (earlier decks, and earlier in its deck).

    .venv/bin/python predictors/card_quality_logs.py                 # runs from 2026-11-26 (current prompts)
    .venv/bin/python predictors/card_quality_logs.py 20261126 20261127
                                                → data/card_quality.jsonl, and a summary
"""

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from predictors import card_quality  # noqa: E402

RUNS = HERE / "runs"
OUT = HERE / "data" / "card_quality.jsonl"
KINDS = ("legible", "colloquial", "novel")


def cards(prefixes):
    """Every card with its context, in the order the person saw the decks."""
    for f in sorted(RUNS.glob("*.json")):
        if not f.stem.startswith(prefixes):
            continue
        d = json.loads(f.read_text())
        a, p = d.get("agent"), d["psyche"]
        if not a:                                          # limited disclosure: no cards kept
            continue
        shown = {"storm": [], "clearing": []}                  # cards seen so far, per section
        for e in a["log"]:
            kept = [s["text"] for s in p["selected"] if s["step"] < e["step"]]
            section = shown["clearing" if e["phase"] == "reappraise" else "storm"]
            picked, dropped = set(e.get("picked", [])), set(e.get("dropped", []))
            for i, t in enumerate(e.get("deck", e.get("sky", []))):
                yield {"run": f.stem, "step": e["step"], "phase": e["phase"], "index": i,
                       "kind": t.get("theory") or t.get("regulation") or "", "operator": t.get("operator"),
                       "card": t["text"], "verdict": "kept" if t["id"] in picked else "dropped" if t["id"] in dropped else "undecided",
                       "persona": p["persona"], "thought": p["initial_thought"], "kept_before": kept,
                       "seen_before": list(section)}
                section.append(t["text"])


def histogram(xs, bins=10, width=40):
    counts = [0] * bins
    for x in xs:
        counts[min(int(x * bins), bins - 1)] += 1
    top = max(counts) or 1
    return "\n".join(f"  {i / bins:.1f}–{(i + 1) / bins:.1f} {'█' * round(c / top * width):<{width}} {c}"
                     for i, c in enumerate(counts))


def summary(rows):
    for k in KINDS:
        xs = [r[k] for r in rows]
        q = statistics.quantiles(xs, n=10)
        print(f"\n{k}: n={len(xs)}  mean {statistics.mean(xs):.2f}  median {statistics.median(xs):.2f}  "
              f"p10 {q[0]:.2f}  p25 {statistics.quantiles(xs, n=4)[0]:.2f}")
        print(histogram(xs))
        for v in ("kept", "dropped"):
            ys = [r[k] for r in rows if r["verdict"] == v]
            if ys:
                print(f"  {v:<8} mean {statistics.mean(ys):.2f} (n={len(ys)})")
        for ph in ("seed", "operate", "reappraise"):
            ys = [r[k] for r in rows if r["phase"] == ph]
            if ys:
                print(f"  {ph:<10} mean {statistics.mean(ys):.2f} (n={len(ys)})")


def main():
    prefixes = tuple(sys.argv[1:]) or ("20261126",)
    todo = list(cards(prefixes))
    print(f"scoring {len(todo)} cards from runs {', '.join(prefixes)}…")
    with ThreadPoolExecutor(12) as pool:
        scores = list(pool.map(lambda r: card_quality.score(r["card"], r["thought"], r["persona"], r["kept_before"], r["seen_before"]), todo))
    rows = [{**r, **s} for r, s in zip(todo, scores)]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"→ {OUT.relative_to(HERE)}")
    summary(rows)


if __name__ == "__main__":
    main()
