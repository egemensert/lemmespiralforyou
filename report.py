"""The metrics of every saved session, side by side, and their means.

    .venv/bin/python report.py            # all sessions in runs/
    .venv/bin/python report.py --closed   # only sessions that reached the end screen
"""

import argparse
import json
from pathlib import Path
from statistics import mean

RUNS = Path(__file__).parent / "runs"

COLUMNS = [   # (header, path into metrics, format)
    ("R storm", "reward.storm", "+.2f"), ("R clear", "reward.clearing", "+.2f"), ("R total", "reward.total", "+.2f"),
    ("Δv", "feeling.delta_valence", "+.2f"), ("Δa", "feeling.delta_arousal", "+.2f"),
    ("Δv hid", "feeling.hidden_delta_valence", "+.2f"), ("Δa hid", "feeling.hidden_delta_arousal", "+.2f"),
    ("edit%", "edits.all.rate", ".0%"), ("edit Δ", "edits.all.magnitude", ".2f"),
    ("reapp%", "reflection.reappraisal_rate", ".0%"), ("relev", "reflection.relevance_mean", ".2f"),
    ("strats", "reflection.technique_count", "d"), ("H", "reflection.technique_entropy", ".2f"),
]


def get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def cell(value, fmt):
    return "–" if value is None else format(value, fmt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--closed", action="store_true")
    args = p.parse_args()
    sessions = []
    for path in sorted(RUNS.glob("*.json")):
        d = json.loads(path.read_text())
        m = d.get("metrics")
        if not m or (args.closed and not get(m, "feeling.end_words")):
            continue
        sessions.append((path.stem, d["psyche"]["initial_thought"], m))
    if not sessions:
        return print("No sessions with metrics yet.")
    print(f"{'session':16s} " + " ".join(f"{h:>7s}" for h, _, _ in COLUMNS))
    for sid, _, m in sessions:
        print(f"{sid:16s} " + " ".join(f"{cell(get(m, k), f):>7s}" for _, k, f in COLUMNS))
    means = []
    for _, k, f in COLUMNS:
        vals = [get(m, k) for _, _, m in sessions if get(m, k) is not None]
        means.append(cell(mean(vals), f if f != "d" else ".1f") if vals else "–")
    print(f"{'mean (n=' + str(len(sessions)) + ')':16s} " + " ".join(f"{v:>7s}" for v in means))


if __name__ == "__main__":
    main()
