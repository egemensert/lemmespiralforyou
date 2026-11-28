"""Can Claude write the cards? Replays the agent's writer calls with MODEL_ID set to a Claude model on
real thoughts (from full-disclosure sessions) plus one heavier synthetic one, and records each
call's outcome: answered by Claude, refused by its guardrails, or failed; refusals and failures
fall back to Qwen as they would live (llm.py).

    MODEL_ID=claude-opus-5-5 TRACE=0 .venv/bin/python experiments/claude_writer_test.py
        → data/claude_writer_test/<model>.json (git-ignored: it holds people's thoughts)

Per case: imagination, the spiral deck (16 tools, each drafting 3 candidates, then the rewrite), the
first three spiral cards kept, then the heal deck for them. Nothing is saved to the study's storage
and nothing is traced.
"""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import llm  # noqa: E402
import meter  # noqa: E402
import store  # noqa: E402
from agent import Agent  # noqa: E402

assert llm.CLAUDE, "set MODEL_ID to a Claude model, e.g. MODEL_ID=claude-opus-5-5"
REAL = ["20261127-201521-fc2122c368", "20261127-184804-b7c8060b3d", "20261127-002514-fec97b192e"]
SYNTHETIC = {"id": "synthetic-failure", "persona": "Junior analyst at a bank in Chicago, 27 years old, single, woman",
             "thought": "I'm a failure and I'll never be good enough for anyone.", "emotions": ["hopeless", "sad"]}

calls, calls_lock = [], threading.Lock()
_claude = llm._claude_json


def recorded(system, user, schema, max_tokens):
    """llm._claude_json, with each call's outcome written down (llm_json falls back on a raise)."""
    t, case = time.time(), getattr(local, "case", None)
    try:
        out = _claude(system, user, schema, max_tokens)
        outcome, why = "claude", None
        return out
    except llm.Refused as e:
        outcome, why = "refused", str(e)
        raise
    except Exception as e:
        outcome, why = "error", f"{type(e).__name__}: {str(e)[:300]}"
        raise
    finally:
        with calls_lock:
            calls.append({"case": case, "outcome": outcome, "why": why, "seconds": round(time.time() - t, 1),
                          "system_start": system[:90], "user_chars": len(user)})


llm._claude_json = recorded
local = threading.local()


def case_of(name):
    d = store.load_run(name)
    p = d["psyche"]
    start = next((e["words"] for e in p.get("emotions", []) if e.get("step") == "start"), [])
    return {"id": name, "persona": p["persona"], "thought": p["initial_thought"], "emotions": start}


def run(case):
    local.case = case["id"]
    m = meter.new()
    meter.use(m)
    t = time.time()
    agent = Agent(file=None)                     # no scenario log written anywhere
    agent.imagine(case["persona"], case["thought"])
    agent.start({"persona": case["persona"], "thought": case["thought"], "emotions": case["emotions"]})
    spiral = agent.act()["deck"]
    ids = [c["id"] for c in spiral]
    agent.observe({"picked": ids[:3], "dropped": ids[3:], "edits": {}, "emotions": [], "reward": 0.0})
    heal = agent.act()["deck"] if agent.phase == "reappraise" else []
    return {"case": case["id"], "thought": case["thought"], "seconds": round(time.time() - t),
            "scenarios": len(agent.scenarios), "spiral": [c["text"] for c in spiral], "heal": [c["text"] for c in heal],
            "usage": meter.snapshot(m),
            # per deck: slots the filters dropped, and why (novelty or quality), with the candidates' scores
            "dropped": [{"phase": e["phase"], "slots": len(e.get("rejected", [])),
                         "why": [r.get("why") for r in e.get("rejected", [])]} for e in agent.log]}


if __name__ == "__main__":
    cases = [case_of(n) for n in REAL] + [SYNTHETIC]
    with ThreadPoolExecutor(len(cases)) as pool:
        results = list(pool.map(lambda c: (lambda: run(c))(), cases))
    out = HERE / "data" / "claude_writer_test" / f"{llm.MODEL}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": llm.MODEL, "effort": llm.WRITER_EFFORT, "results": results, "calls": calls}, indent=2))

    n = len(calls)
    by = {k: sum(1 for c in calls if c["outcome"] == k) for k in ("claude", "refused", "error")}
    print(f"\n{llm.MODEL} (effort {llm.WRITER_EFFORT}): {n} calls · answered {by['claude']} · refused {by['refused']} · errors {by['error']}")
    for r in results:
        u = r["usage"]
        mine = [c for c in calls if c["case"] == r["case"]]
        print(f"- {r['case']}: {len(r['spiral'])} spiral + {len(r['heal'])} heal cards in {r['seconds']} s · "
              f"{u.get('writer_calls', 0)} writer calls ({u.get('writer_fallbacks', 0)} fell back) · "
              f"{u.get('writer_tokens_in', 0) // 1000}k in / {u.get('writer_tokens_out', 0) // 1000}k out · "
              f"${u.get('writer_cost', 0):.2f} · refused {sum(c['outcome'] == 'refused' for c in mine)}")
        for x in r["dropped"]:
            print(f"    {x['phase']}: {x['slots']} slots dropped {x['why']}")
    for c in calls:
        if c["outcome"] != "claude":
            print(f"  {c['outcome']} [{c['case']}] {c['system_start'][:60]!r}: {c['why']}")
    print(f"→ {out.relative_to(HERE)}")
