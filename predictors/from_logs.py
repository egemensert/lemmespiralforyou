"""Pull labelled examples out of the week-4 session logs, for the Jev predictors.

Every card the agent wrote carries the action that wrote it, so the logs are labelled by
construction: a storm thought by its rumination theory, a reappraisal by its strategy. A
reappraisal the person kept also answers a storm thread, so it is a relevant answer to that thread.

    python predictors/from_logs.py      → data/predictors/source/*.jsonl
"""

import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LOGS = sorted(glob.glob(str(HERE.parent / "week04" / "runs" / "*.json")))
OUT = HERE / "data" / "predictors" / "source"


def sessions():
    for path in LOGS:
        d = json.load(open(path))
        yield Path(path).stem, d


def write(name, rows):
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)}")


def main():
    storm, reappraisals, contexts, relevant = [], [], [], []
    for sid, d in sessions():
        a, first = d["agent"], d["psyche"]["initial_thought"]
        persona = d["psyche"]["persona"]
        picked = a["picked"]
        picked_ids = {p["id"] for p in picked}
        for e in a["log"]:
            kept_before = [p for p in picked if p["step"] < e["step"]]
            history = [first] + [p["text"] for p in kept_before]
            for t in e["sky"]:
                if t.get("regulation"):
                    path = [p for p in kept_before if p["chain"] == t["chain"] and not p.get("regulation")]
                    answers = path[-1]["text"] if path else first
                    row = {"session": sid, "text": t["text"], "strategy": t["regulation"],
                           "kept": t["id"] in picked_ids, "storm_thought": answers,
                           "thread": [p["text"] for p in path] or [first]}
                    reappraisals.append(row)
                    if row["kept"]:
                        relevant.append({**row, "persona": persona, "initial_thought": first})
                elif t.get("theory"):
                    storm.append({"session": sid, "text": t["text"], "theory": t["theory"],
                                  "operator": t.get("operator"), "kept": t["id"] in picked_ids})
            if e["tool"] == "reappraise":
                heads = {}
                for t in e["sky"]:
                    path = [p for p in kept_before if p["chain"] == t["chain"] and not p.get("regulation")]
                    heads[t["chain"]] = path[-1]["text"] if path else first
                for chain, head in heads.items():
                    contexts.append({"session": sid, "persona": persona, "now": e["state"]["now"],
                                     "valence": e["state"]["valence"], "history": history,
                                     "storm_thought": head})
    write("log_storm", storm)
    write("log_reappraisals", reappraisals)
    write("reappraise_contexts", contexts)
    write("log_relevant", relevant)


if __name__ == "__main__":
    main()
