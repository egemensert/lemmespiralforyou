"""Run one session: the agent against a simulated user (default) or you at the terminal.

    python3.12 run.py "I said something awkward in class today and I can't let it go"
    python3.12 run.py --human "..."
    python3.12 run.py --persona "A 34-year-old man, new manager at a startup in Berlin" "..."
    python3.12 run.py --reflect "..."     # the simulated person also does the reflection chapter

Without --persona, it asks for one sentence about the person.

Each session is saved to runs/<id>.json with its metrics (metrics.py), and traced to Langfuse when
its keys are set (tracing.py; TRACE=0 turns it off). At the terminal (--human), the reflection
chapter and a last "how do you feel?" follow the look-back. A simulated person skips both unless
--reflect: it isn't calibrated on real sessions yet, so its reflections are placeholders.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import lookback
import metrics
import tracing
from agent import Agent, summary
from env import Environment
from dotenv import load_dotenv

load_dotenv()

RUNS = Path(__file__).parent / "runs"


PERSONA_PLACEHOLDER = "A graduate student, 30 year old, single, male, studying at MIT Media Lab"


def ask_persona():
    """One sentence about who is thinking this. The hint asks for the key variables."""
    print("Who is this? One sentence: role, age, relationship status, gender, where they study or work.")
    return input(f"  [{PERSONA_PLACEHOLDER}] ").strip() or PERSONA_PLACEHOLDER


def new_id():
    return time.strftime("%Y%m%d-%H%M%S")


def save(env, agent, total, out=None):
    """Write the session (again, to the same file, once the reflection chapter is done)."""
    RUNS.mkdir(exist_ok=True)
    out = out or RUNS / f"{new_id()}.json"
    out.write_text(json.dumps({"psyche": asdict(env.psyche), "agent": asdict(agent), "reward": total,
                               "summary": summary(agent, env.psyche.initial_thought),
                               "metrics": metrics.compute(env.psyche, total)}, indent=2))
    return out


def play(sid, env, agent, total, show=print):
    """One step: the agent acts, the person responds, the agent observes. Each is traced."""
    phase, step = agent.phase, agent.step
    with tracing.step(sid, f"agent.{agent.action_space()[0]}", as_type="agent", input={"phase": phase, "step": step}) as o:
        action = agent.act()
        if o:
            o.update(output=[t["text"] for t in action["sky"]])
    with tracing.step(sid, "env.respond", input=[t["text"] for t in action["sky"]]) as o:
        obs = env.step(action)
        if o:
            o.update(output={k: obs[k] for k in ("picked", "edits", "emotions", "reward")},
                     metadata={"hidden": env.psyche.felt[-1]})
            o.score(name="reward", value=obs["reward"])
    with tracing.step(sid, "agent.observe", as_type="agent", input={k: obs[k] for k in ("picked", "edits", "emotions")}) as o:
        reward = agent.observe(obs)
        if o:
            o.update(output={"phase": agent.phase, "belief": agent.log[-1]["belief_after"]})
    total["reappraise" if phase == "reappraise" else "storm"] += reward
    return phase, step, action, obs, reward


def reflection_chapter(sid, env):
    """The last chapter: for each group of storm thoughts, the person's own way of seeing them; then
    how they feel now. Judged by the environment; no reward."""
    for i, g in enumerate(env.groups()):
        with tracing.step(sid, "env.reflect", as_type="evaluator", input={"group": g["word"], "thoughts": g["thoughts"]}) as o:
            reply = env.person.reflect(env.psyche, g)
            judged = env.reflect(i, reply)
            if o:
                o.update(output={"reply": reply, "judged": judged})
    with tracing.step(sid, "env.close") as o:
        words = env.person.feel_now(env.psyche)
        env.close(words)
        if o:
            o.update(output={"emotions": words, "hidden": env.psyche.felt[-1]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("thought")
    p.add_argument("--human", action="store_true")
    p.add_argument("--reflect", action="store_true")
    p.add_argument("--persona", default=None)
    args = p.parse_args()

    persona = args.persona or ask_persona()
    sid = new_id()
    env, agent = Environment(persona, args.thought, human=args.human), Agent()
    with tracing.step(sid, "session.start", input={"persona": persona, "thought": args.thought}) as o:
        obs = env.reset()
        agent.start(obs)
        if o:
            o.update(output=obs)
    total = {"storm": 0.0, "reappraise": 0.0}

    while agent.phase != "done":
        phase, step, action, obs, reward = play(sid, env, agent, total)
        e = agent.log[-1]
        print(f"\n[{step}] {phase} · {e['tool']} · {len(action['sky'])} thoughts · picked {len(obs['picked'])}")
        for t in (agent.sky[i] for i in obs["picked"]):
            label = t["regulation"] or "+".join(x for x in (t["theory"], t["operator"]) if x)
            print(f"   ✓ ({label}, {t['emotion']}) {t['text']}")
        now = ", ".join(f"{s} {p:.0%}" for s, p in e["belief_after"])
        print(f"   named: {obs['emotions']} · agent's belief {now} · reward {reward:+.2f}")
        f = env.psyche.felt[-1]          # the environment's hidden state, shown here for testing only
        print(f"   env: read {f['read']} → feels {', '.join(f'{s} {p:.0%}' for s, p in f['top'])} · "
              f"valence {f['valence']:.2f} · arousal {f['arousal']:.2f}")

    lookback.show(summary(agent, env.psyche.initial_thought))
    print(f"\nreward · storm {total['storm']:+.2f} · reappraise {total['reappraise']:+.2f}")
    if args.human or args.reflect:
        reflection_chapter(sid, env)
    m = metrics.compute(env.psyche, total)
    print(json.dumps(m, indent=2))
    print(f"saved {save(env, agent, total, RUNS / f'{sid}.json')}")
    tracing.score_session(sid, m)
    if tracing.ON:
        print(f"trace {tracing.url(sid)}")


if __name__ == "__main__":
    main()
