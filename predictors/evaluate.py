"""Score a Jev predictor on its labelled data. Iterate prompts on train; score test once.

    python -m predictors.evaluate emotion  [--split train|test]
    python -m predictors.evaluate emotion_in_context     (as the env calls it: with a persona and history)
    python -m predictors.evaluate reappraisal | rumination | is_reappraisal | relevance

Data (data/predictors/):
    emotion      synthetic: 10 thoughts per state (18 states)
    reappraisal  logged reappraisals (label = the strategy that wrote them), topped up to 20 per
                 strategy by emulating the reappraise tool, plus 5 user-voice ones per strategy
    rumination   seed-phase storm thoughts, topped up to 20 per theory by emulating seed_spirals
    is_reappraisal  reappraisals (true) vs storm thoughts and non-reappraisal replies (false)
    relevance    kept reappraisals (3), on-theme misses (2), generic comfort (1), and the same
                 strategy written for a different situation (0); split by source, so a thread is in
                 one split. (Swapping in a reappraisal kept in another session made a noisy 0: the
                 class, demo and meeting sessions share fears, so those replies still answer.)

The split is fixed by a hash of the text (by source for relevance): 30% of each label is test.
Results go to data/predictors/results/<task>_<split>.json.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import actions as ac
import jev
from predictors import emotion, is_reappraisal, reappraisal, relevance, rumination

DATA = Path(__file__).resolve().parent.parent / "data" / "predictors"
TEST = 0.3


def rows(path):
    return [json.loads(line) for line in (DATA / path).read_text().splitlines() if line.strip()]


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def split(items, label, key=lambda x: x["text"]):
    """Mark 30% of each label as test, by hash order."""
    by = defaultdict(list)
    for x in items:
        by[label(x)].append(x)
    for group in by.values():
        group.sort(key=lambda x: h(key(x)))
        n = round(len(group) * TEST)
        for i, x in enumerate(group):
            x["split"] = "test" if i < n else "train"
    return items

# ---------------------------------------------------------------- datasets


def emotion_data():
    items = rows("synthetic/emotion_a.jsonl") + rows("synthetic/emotion_b.jsonl")
    return split([{"text": x["text"], "label": x["state"], "hard": x.get("hard")} for x in items],
                 lambda x: x["label"])


def reappraisal_data():
    logged = [{"text": x["text"], "label": x["strategy"], "voice": "tool", "from": "log"}
              for x in rows("source/log_reappraisals.jsonl")]
    made = [{"text": x["text"], "label": x["strategy"], "voice": x["voice"], "from": "synthetic"}
            for f in ("reappraisal_1", "reappraisal_2", "reappraisal_3") for x in rows(f"synthetic/{f}.jsonl")]
    return split(logged + made, lambda x: (x["label"], x["voice"]))


def rumination_data():
    """Seed thoughts only: an operated thought keeps its thread's theory but the operator moves it
    (a rules thread re-immersed reads as replay), so its label is noisy."""
    seen, items = set(), []
    for x in rows("source/log_storm.jsonl"):
        if x["operator"] is None and x["text"] not in seen:
            seen.add(x["text"])
            items.append({"text": x["text"], "label": x["theory"], "from": "log"})
    items += [{"text": x["text"], "label": x["theory"], "from": "synthetic"} for x in rows("synthetic/rumination.jsonl")]
    return split(items, lambda x: x["label"])


def is_reappraisal_data():
    """Balanced: every non-reappraisal reply, as many storm thoughts, and twice as many reappraisals."""
    no = [{"text": x["text"], "label": False, "kind": x["kind"]} for x in rows("synthetic/not_reappraisal.jsonl")]
    storm = sorted(rows("source/log_storm.jsonl"), key=lambda x: h(x["text"]))[:len(no)]
    no += [{"text": x["text"], "label": False, "kind": "storm_thought"} for x in storm]
    yes = sorted(reappraisal_data(), key=lambda x: h(x["text"]))[:len(no)]
    yes = [{"text": x["text"], "label": True, "kind": x["label"]} for x in yes]
    return split(no + yes, lambda x: (x["label"], x["kind"]))


def relevance_data():
    kept = rows("source/log_relevant.jsonl")
    items = []
    for i, x in enumerate(kept):
        base = {"source": i, "thoughts": x["thread"], "initial_thought": x["initial_thought"]}
        items.append({**base, "text": x["text"], "label": 3})
    for y in rows("synthetic/relevance.jsonl") + rows("synthetic/relevance_unrelated.jsonl"):
        x = kept[y["source_index"]]
        items.append({"source": y["source_index"], "thoughts": x["thread"], "initial_thought": x["initial_thought"],
                      "text": y["text"], "label": y["level"]})
    sources = sorted(range(len(kept)), key=lambda i: h(kept[i]["text"]))
    test = set(sources[:round(len(kept) * TEST)])
    for x in items:
        x["split"] = "test" if x["source"] in test else "train"
    return items


def in_context(x):
    """The env's reader sees who the person is and what they kept before: pair each thought with
    a logged session's persona and history (round robin, by hash)."""
    ctx = rows("source/reappraise_contexts.jsonl")
    c = ctx[int(h(x["text"]), 16) % len(ctx)]
    return emotion.predict(x["text"], c["persona"], c["history"])


TASKS = {
    "emotion": (emotion_data, lambda x: emotion.predict(x["text"])),
    "emotion_in_context": (emotion_data, in_context),
    "reappraisal": (reappraisal_data, lambda x: reappraisal.predict(x["text"])),
    "rumination": (rumination_data, lambda x: rumination.predict(x["text"])),
    "is_reappraisal": (is_reappraisal_data, lambda x: is_reappraisal.predict(x["text"])),
    "relevance": (relevance_data, lambda x: relevance.predict(x["text"], x["thoughts"], x["initial_thought"])),
}

# ---------------------------------------------------------------- metrics


def choice_report(items, task):
    n = len(items)
    top1 = sum(x["pred"] == x["label"] for x in items) / n
    top3 = sum(x["label"] in sorted(x["probs"], key=x["probs"].get)[-3:] for x in items) / n
    labels = sorted({x["label"] for x in items})
    out = {"n": n, "accuracy": top1, "top3": top3, "per_label": {}, "confusions": {}}
    for lab in labels:
        mine = [x for x in items if x["label"] == lab]
        guessed = [x for x in items if x["pred"] == lab]
        tp = sum(x["pred"] == lab for x in mine)
        out["per_label"][lab] = {"n": len(mine), "recall": tp / len(mine),
                                 "precision": tp / len(guessed) if guessed else None}
    pairs = Counter((x["label"], x["pred"]) for x in items if x["pred"] != x["label"])
    out["confusions"] = {f"{a} → {b}": c for (a, b), c in pairs.most_common()}
    if task == "reappraisal":
        for dim in ("mechanism", "change", "level"):
            out[f"{dim}_accuracy"] = sum(ac.REGULATION[x["pred"]][dim] == ac.REGULATION[x["label"]][dim]
                                         for x in items) / n
        for voice in ("tool", "user"):
            v = [x for x in items if x["voice"] == voice]
            out[f"accuracy_{voice}"] = sum(x["pred"] == x["label"] for x in v) / len(v) if v else None
    if task.startswith("emotion"):
        hard = [x for x in items if x.get("hard")]
        out["accuracy_hard"] = sum(x["pred"] == x["label"] for x in hard) / len(hard) if hard else None
    return out


def auc(pos, neg):
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def is_reappraisal_report(items):
    pos = [x["pred"] for x in items if x["label"]]
    neg = [x["pred"] for x in items if not x["label"]]
    errors = Counter(x["kind"] for x in items if (x["pred"] >= 0.5) != x["label"])
    return {"n": len(items), "auc": auc(pos, neg),
            "accuracy@.5": sum((x["pred"] >= 0.5) == x["label"] for x in items) / len(items),
            "errors_by_kind": dict(errors.most_common())}


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def relevance_report(items):
    """Labels on the 3-level scale: unrelated and generic → 0, misses → 1, kept → 2."""
    n = len(items)
    level = [{0: 0, 1: 0, 2: 1, 3: 2}[x["label"]] for x in items]
    pred = [x["pred"]["level"] for x in items]
    situational = [x for x, lv in zip(items, level) if lv > 0]
    return {"n": n,
            "accuracy": sum(a == b for a, b in zip(level, pred)) / n,
            "accuracy_relevant": sum((a > 0) == (b > 0) for a, b in zip(level, pred)) / n,
            "accuracy_answers": sum((x["label"] == 3) == (x["pred"]["answers"] >= 0.5) for x in situational)
                                / len(situational),
            "spearman": spearman(level, pred),
            "auc_specific": auc([x["pred"]["specific"] for x, lv in zip(items, level) if lv > 0],
                                [x["pred"]["specific"] for x, lv in zip(items, level) if lv == 0]),
            "auc_answers": auc([x["pred"]["answers"] for x in situational if x["label"] == 3],
                               [x["pred"]["answers"] for x in situational if x["label"] == 2]),
            "confusion": {f"{a} → {b}": c for (a, b), c in sorted(Counter(zip(level, pred)).items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--split", default="train", choices=["train", "test", "all"])
    args = p.parse_args()
    data, run = TASKS[args.task]
    items = [x for x in data() if args.split == "all" or x["split"] == args.split]
    with ThreadPoolExecutor(8) as pool:
        preds = list(pool.map(run, items))
    for x, pr in zip(items, preds):
        if isinstance(pr, dict) and args.task != "relevance":
            x["probs"], x["pred"] = pr, max(pr, key=pr.get)
        else:
            x["pred"] = pr
    report = (is_reappraisal_report(items) if args.task == "is_reappraisal"
              else relevance_report(items) if args.task == "relevance" else choice_report(items, args.task))
    report["jev"] = {**jev.spent, "models": sorted(jev.spent["models"])}
    out = DATA / "results" / f"{args.task}_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"report": report, "items": items}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
