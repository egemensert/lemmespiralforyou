"""Re-judge the saved reflections with the split reading and compare it with what was saved
(reappraisal strategies from the whole reply; relevance without coverage). Read-only: run files
are not changed.

    .venv/bin/python rescore.py
"""

import json
import math
from collections import Counter
from pathlib import Path

import env
from predictors import is_reappraisal

RUNS = Path(__file__).parent / "runs"


def entropy(c):
    n = sum(c.values())
    return max(0.0, -sum(v / n * math.log2(v / n) for v in c.values())) if n else 0.0


def main():
    for path in sorted(RUNS.glob("*.json")):
        d = json.loads(path.read_text())
        refs = [r for r in d["psyche"].get("reflections", []) if r["judged"]]
        if not refs:
            continue
        print(f"\n== {path.stem} · {d['psyche']['persona'][:40]}")
        old, new, cov = Counter(), Counter(), []
        for r in refs:
            j = r["judged"]
            before = j.get("strategies_whole", j["strategies"])
            after = env.judge_pieces(r["reply"], r["thoughts"], d["psyche"]["initial_thought"])
            counts = j["is_reappraisal"] >= is_reappraisal.THRESHOLD
            if counts:
                old.update(before)
                new.update(after["strategies"])
            cov.append(after["coverage"])
            print(f"  {r['feeling']:13s} {len(r['thoughts'])} thoughts · coverage {after['coverage']:.0%} "
                  f"({sum(p >= .5 for p in after['answers_each'])}/{len(r['thoughts'])})")
            print(f"     whole reply: {', '.join(before)}")
            for x in after["pieces"]:
                mark = x["strategy"] if x["is_reappraisal"] >= is_reappraisal.THRESHOLD else "(not a reappraisal)"
                print(f"     · {mark:22s} {x['p']:.2f}  {x['text'][:80]}")
        print(f"  distinct reappraisal strategies: {len(old)} → {len(new)} · entropy {entropy(old):.2f} → "
              f"{entropy(new):.2f} · mean coverage {sum(cov) / len(cov):.0%}")


if __name__ == "__main__":
    main()
