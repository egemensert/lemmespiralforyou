"""Read data/prompt_opt/: scores per version, the best version on the test cases, and the highest-
and lowest-scoring cards of the baseline and the best version.

    .venv/bin/python experiments/prompt_opt_report.py
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "prompt_opt"
SLOTS = {"spiral": ("legible", "colloquial"), "heal": ("colloquial", "legible")}
GUARD = 0.02          # a version may not lose more than this on the guard metric (test) vs the baseline


def rows(v):
    return [json.loads(x) for x in (OUT / f"v{v}" / "rows.jsonl").read_text().splitlines()]


def main():
    versions = sorted(int(p.name[1:]) for p in OUT.glob("v*") if p.is_dir())
    summ = {v: json.loads((OUT / f"v{v}" / "summary.json").read_text()) for v in versions}
    for slot, (target, guard) in SLOTS.items():
        print(f"\n=== {slot}: target {target}, guard {guard}")
        print(f"{'v':>3} {'train ' + target:>18} {'test ' + target:>17} {'test ' + guard:>17}")
        for v in versions:
            tr, te = summ[v][f"{slot}.train"], summ[v][f"{slot}.test"]
            print(f"{v:>3} {tr[target]:>18.3f} {te[target]:>17.3f} {te[guard]:>17.3f}")
        base = summ[0][f"{slot}.test"]
        ok = [v for v in versions if summ[v][f"{slot}.test"][guard] >= base[guard] - GUARD]
        best = max(ok, key=lambda v: summ[v][f"{slot}.test"][target])
        print(f"best on test (guard within {GUARD}): v{best}  "
              f"{target} {base[target]:.3f} → {summ[best][f'{slot}.test'][target]:.3f}, "
              f"{guard} {base[guard]:.3f} → {summ[best][f'{slot}.test'][guard]:.3f}")
        for v in (0, best):
            rs = sorted((r for r in rows(v) if r["slot"] == slot), key=lambda r: r[target])
            print(f"\n  v{v} lowest {target}:")
            for r in rs[:5]:
                print(f"    {r[target]:.2f} [{r['pattern']}] {r['card']}")
            print(f"  v{v} highest {target}:")
            for r in rs[-3:]:
                print(f"    {r[target]:.2f} [{r['pattern']}] {r['card']}")
        print(f"\n  share of {slot} cards with {target} < 0.75: "
              + ", ".join(f"v{v} {sum(r[target] < .75 for r in rows(v) if r['slot'] == slot) / max(1, sum(r['slot'] == slot for r in rows(v))):.0%}"
                          for v in (0, best)))
        (OUT / f"best_{slot}.txt").write_text(json.loads((OUT / f"v{best}" / "prompts.json").read_text())[slot])
        print(f"  → {OUT.name}/best_{slot}.txt")


if __name__ == "__main__":
    main()
