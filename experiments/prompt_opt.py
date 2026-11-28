"""Tune the two writer prompt slots (agent.SPIRAL_RULES, agent.HEAL_RULES) by reflection, on Haiku.

Every model call goes to Claude Haiku through the `claude` CLI (print mode, the Claude
subscription; the API key is removed from its environment so nothing is billed to the API): the
writers, the rewriter, the imagination, and the reflector. Jev (OpenRouter) scores the cards
(predictors/card_quality.py). Everything runs on Haiku, baseline included, so the comparison is
prompt against prompt, not Qwen against Haiku.

  spiral slot: a first spiral deck (one card per pattern, rewritten) for each seed case; the
               objective is mean legibility, with colloquialism watched
  heal slot:   a Heal deck for each heal case, rebuilt from a saved run at the moment Heal began
               (its real kept storm spirals); the objective is mean colloquialism, legibility watched

Cases come from runs/ and are split into train (the reflector sees its cards) and test (only used
to pick the best version). Round 0 is the current prompts; each later round reflects on the best
version so far (by train), shown its lowest- and highest-scoring cards, and rewrites the prompt.

    .venv/bin/python experiments/prompt_opt.py --rounds 10      → data/prompt_opt/
"""

import argparse
import copy
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ["TRACE"] = "0"

import llm  # noqa: E402
import agent as ag  # noqa: E402
import actions as ac  # noqa: E402
from agent import Agent  # noqa: E402
from predictors import card_quality  # noqa: E402

RUNS, OUT = HERE / "runs", HERE / "data" / "prompt_opt"
SEED = {"train": ["20261126-180707", "20261018-194518", "20261018-224733", "20261021-182359", "20261119-224257"],
        "test": ["20261126-222923-708eb14d17", "20261018-224732", "20261119-160728"]}
HEAL = {"train": ["20261126-180707", "20261018-194518", "20261018-224733", "20261119-224257"],
        "test": ["20261126-222923-708eb14d17", "20261018-224732"]}
SLOTS = {"spiral": ("SPIRAL_RULES", "legible", "colloquial"), "heal": ("HEAL_RULES", "colloquial", "legible")}

# ---------------------------------------------------------------- Haiku through the claude CLI

CLI = threading.Semaphore(int(os.getenv("HAIKU_PARALLEL", "16")))
CLI_ENV = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
calls = {"n": 0, "failed": 0}


def haiku_json(system, user, schema, max_tokens=8000):
    """llm.llm_json on Haiku: the same system prompt, user message and schema."""
    args = ["claude", "-p", "--model", "haiku", "--system-prompt", llm.prose(system), "--tools", "",
            "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
            "--json-schema", json.dumps(schema)]
    last = ""
    for attempt in range(3):
        with CLI:
            r = subprocess.run(args, input=user, capture_output=True, text=True, cwd="/tmp", env=CLI_ENV, timeout=600)
        calls["n"] += 1
        try:
            d = json.loads(r.stdout)
            out = d.get("structured_output")
            if not d.get("is_error") and out is not None and llm.fits(out, schema):
                return out
            last = str(d.get("result"))[:300]
        except json.JSONDecodeError:
            last = (r.stderr or r.stdout)[-300:]
        time.sleep(2 + 3 * attempt)
    calls["failed"] += 1
    raise RuntimeError(f"Haiku call failed: {last}")


llm.llm_json = ag.llm_json = haiku_json

# ---------------------------------------------------------------- decks


def run(stem):
    return json.loads((RUNS / f"{stem}.json").read_text())


def imagined(stem):
    """The case's scenarios, imagined once on Haiku and reused by every round."""
    f = OUT / "imagination" / f"{stem}.json"
    if not f.exists():
        p = run(stem)["psyche"]
        a = Agent(file=None)
        a.start({"persona": p["persona"], "thought": p["initial_thought"], "emotions": start_words(p)})
        a.imagine()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(a.scenarios, indent=1))
    return json.loads(f.read_text())


def start_words(p):
    return next((e["words"] for e in p["emotions"] if e["step"] == "start"), [])


def seed_deck(stem):
    p = run(stem)["psyche"]
    a = Agent(file=None)
    a.start({"persona": p["persona"], "thought": p["initial_thought"], "emotions": start_words(p)})
    a.scenarios = imagined(stem)
    random.seed(zlib.crc32(stem.encode()))
    deck = [a.deck[t["id"]] for t in a.act()["deck"]]
    return [{"slot": "spiral", "case": stem, "pattern": t["theory"], "card": t["text"], "draft": t.get("draft"),
             "thought": p["initial_thought"], "persona": p["persona"], "context": []} for t in deck]


def heal_deck(stem):
    """The saved run's agent at the moment Heal began: its storm spirals open, its storm history."""
    d = run(stem)
    saved = copy.deepcopy(d["agent"])
    saved["file"] = None
    a = Agent.load(saved)
    a.history = [h for h in a.history if h.get("action") not in ac.REGULATION]
    for t in a.spirals:
        t["resolved"] = False
    a.phase, a.scenarios = "reappraise", imagined(stem)
    kept = [s["text"] for s in d["psyche"]["selected"] if s["stage"] == "storm"]
    random.seed(zlib.crc32(stem.encode()))
    deck = [a.deck[t["id"]] for t in a.act()["deck"]]
    p = d["psyche"]
    return [{"slot": "heal", "case": stem, "pattern": t["regulation"], "card": t["text"], "draft": t.get("draft"),
             "thought": p["initial_thought"], "persona": p["persona"], "context": kept} for t in deck]


def evaluate(prompts):
    """Both slots' decks for every case (train and test), scored by Jev."""
    ag.SPIRAL_RULES, ag.HEAL_RULES = prompts["spiral"], prompts["heal"]
    jobs = [(seed_deck, s, split) for split, ss in SEED.items() for s in ss] + \
           [(heal_deck, s, split) for split, ss in HEAL.items() for s in ss]

    def go(job):
        fn, stem, split = job
        try:
            return [{**c, "split": split} for c in fn(stem)]
        except Exception as e:                            # a failed deck is reported, not fatal
            print(f"  ! {fn.__name__}({stem}): {e}")
            return []
    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = [c for deck in pool.map(go, jobs) for c in deck]
    with ThreadPoolExecutor(12) as pool:
        scores = list(pool.map(lambda r: card_quality.score(r["card"], r["thought"], r["persona"], r["context"]), rows))
    return [{**r, **s} for r, s in zip(rows, scores)]


def summary(rows):
    out = {}
    for slot in SLOTS:
        for split in ("train", "test"):
            rs = [r for r in rows if r["slot"] == slot and r["split"] == split]
            out[f"{slot}.{split}"] = {k: round(statistics.mean(r[k] for r in rs), 4) if rs else None
                                      for k in ("legible", "colloquial", "novel")} | {"n": len(rs)}
    return out

# ---------------------------------------------------------------- reflection

REFLECT = """You improve one block of a system prompt. The block is part of the instructions an AI
writer follows in a reflective app: a person shares a thought that keeps them from being present,
and the app shows them cards, one sentence each, that they keep or drop.

{what}

A separate judge scores every card the writer produced with this block, 0 to 1:
- legible: would the person understand the card on first read, given only their background, their
  thought and the cards they kept? Low when it mentions people, places or events they never
  brought up as if known, or when its logic is garbled or needs rereading.
- colloquial: does it sound like everyday talk, how someone thinks or talks to a friend? Low for
  therapy talk (naming thoughts, patterns or techniques), clinical or academic wording, or
  convoluted, overwritten sentences.

Your goal: raise {target} without lowering {guard}, and without losing what the block is for.
Study the lowest-scoring cards against the highest-scoring ones and find what the block causes or
fails to prevent. Then rewrite the block. Change what the evidence points to; keep what works.
Keep it about the same length or shorter: plain instructions, no examples copied from the cards
below (they are this round's outputs, not targets), no headers, no placeholders in braces.

Return your reflection (what the low cards have in common, what you change and why) and the full
new block."""

WHAT = {
    "spiral": ("This block is shared by the writers of the spiral: each writes a thought the person might "
               "have next, in the voice of one rumination pattern (brooding, what-ifs, replaying the scene, "
               "the inner critic...), drawing on imagined scenarios of their life. The cards must sound like "
               "the person's own spiraling thoughts, specific to their life, with the pattern implicit."),
    "heal": ("This block is the start of the Heal writer's instructions: it writes reappraisals of the "
             "person's spiral thoughts, one per strategy (distancing in time or space, checking the "
             "evidence, acceptance, naming the thought, giving permission...). The cards must help them "
             "see the thought another way, in words a friend or their own calmer voice would use."),
}


def reflect(slot, prompt, rows, history):
    key, target, guard = SLOTS[slot]
    rs = sorted((r for r in rows if r["slot"] == slot and r["split"] == "train"), key=lambda r: r[target])
    show = lambda r: (f"- {target} {r[target]:.2f}, {guard} {r[guard]:.2f} · {r['pattern']} · their thought: "
                      f"\"{r['thought']}\"\n  card: \"{r['card']}\"")
    past = "\n".join(f"- version {h['version']}: train {target} {h[target]:.3f}, {guard} {h[guard]:.3f}"
                     + (f"; change: {h['change'][:300]}" if h.get("change") else "") for h in history)
    user = (f"The block now (best so far):\n<block>\n{prompt}\n</block>\n\nVersions tried so far:\n{past}\n\n"
            f"Lowest {target} this round:\n" + "\n".join(show(r) for r in rs[:10])
            + f"\n\nHighest {target} this round:\n" + "\n".join(show(r) for r in rs[-5:]))
    out = haiku_json(REFLECT.format(what=WHAT[slot], target=target, guard=guard), user,
                     llm.obj({"reflection": llm.STR, "block": llm.STR}), max_tokens=6000)
    return out["reflection"], out["block"].strip()

# ---------------------------------------------------------------- the loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):                       # imagine every case once, up front
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(imagined, sorted(set(SEED[split] + HEAL[split]))))
    prompts = {"spiral": ag.SPIRAL_RULES, "heal": ag.HEAL_RULES}
    best = {slot: None for slot in SLOTS}
    history = {slot: [] for slot in SLOTS}
    for v in range(args.rounds + 1):
        t0 = time.time()
        rows = evaluate(prompts)
        s = summary(rows)
        d = OUT / f"v{v}"
        d.mkdir(exist_ok=True)
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "prompts.json").write_text(json.dumps(prompts, indent=1))
        (d / "summary.json").write_text(json.dumps(s, indent=1))
        print(f"v{v} ({time.time() - t0:.0f}s, {calls['n']} Haiku calls, {calls['failed']} failed): "
              + " · ".join(f"{k} leg {x['legible']} coll {x['colloquial']} n={x['n']}" for k, x in s.items()), flush=True)
        for slot, (key, target, guard) in SLOTS.items():
            tr = s[f"{slot}.train"]
            history[slot].append({"version": v, target: tr[target], guard: tr[guard],
                                  "change": prompts.get(f"{slot}_change")})
            if best[slot] is None or tr[target] > best[slot]["score"]:
                best[slot] = {"version": v, "score": tr[target], "prompt": prompts[slot]}
        if v == args.rounds:
            break
        new = dict(prompts)
        for slot in SLOTS:                                # reflect on the best version so far
            try:
                why, block = reflect(slot, best[slot]["prompt"], rows_of(best[slot]["version"]), history[slot])
            except RuntimeError as e:
                print(f"  ! reflect {slot}: {e}")
                why, block = "(reflection failed; best kept)", best[slot]["prompt"]
            new[slot], new[f"{slot}_change"] = block, why
            (OUT / f"v{v + 1}_{slot}_reflection.txt").write_text(why)
        prompts = new
    (OUT / "best_by_train.json").write_text(json.dumps({k: {"version": b["version"], "score": b["score"]}
                                                        for k, b in best.items()}, indent=1))


def rows_of(v):
    return [json.loads(line) for line in (OUT / f"v{v}" / "rows.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    main()
