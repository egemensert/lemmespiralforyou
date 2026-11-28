"""Run one session: the agent against a simulated user (default) or you at the terminal.

    python3.12 run.py "I said something awkward in class today and I can't let it go"
    python3.12 run.py --human "..."
    python3.12 run.py --persona "A 34-year-old man, new manager at a startup in Berlin" "..."
    python3.12 run.py --reflect "..."     # the simulated person also does the reflection chapter

Without --persona, it asks for one sentence about the person.

Each session is saved (store.py: Supabase, or runs/<id>.json) with its metrics (metrics.py), and traced to Langfuse when
its keys are set (tracing.py; TRACE=0 turns it off). At the terminal (--human), the reflection
chapter and a last "how do you feel?" follow the look-back. A simulated person skips both unless
--reflect: it isn't calibrated on real sessions yet, so its reflections are placeholders.
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import lookback
import metrics
import tracing
from agent import Agent, summary
from env import Environment
from dotenv import load_dotenv

import store

load_dotenv()

RUNS = Path(__file__).parent / "runs"


# "Your turn": after the look-back, the person writes their own way through each group of storm
# thoughts. Off unless YOUR_TURN=1; the last "how do you feel now?" is asked either way.
YOUR_TURN = os.getenv("YOUR_TURN", "0") == "1"

PERSONA_PLACEHOLDER = "A graduate student, 30 years old, single, male, studying at MIT Media Lab"
PERSONA_HINT = "[Role] at [where], [age] years old, [relationship status], [gender]"   # the web page's placeholder: a template to fill


def ask_persona():
    """One sentence about who is thinking this. The hint asks for the key variables."""
    print("Who is this? One sentence: role, age, relationship status, gender, where they study or work.")
    return input(f"  [{PERSONA_PLACEHOLDER}] ").strip() or PERSONA_PLACEHOLDER


def new_id():
    return time.strftime("%Y%m%d-%H%M%S")


PRIVACY = ("full", "limited", "none")


def save(env, agent, total, name=None, privacy="full", source="terminal", sid=None, mechanics=None, arm="A", invite=None):
    """Write the session (again, to the same file, once the reflection chapter is done), as much of
    it as the person agreed to share:
    - full:    everything (who they are, the thought, surveys, cards, the agent's log)
    - limited: who they are, the thought, how it felt at the start and end, and the surveys
    - none:    nothing; returns None
    Written through store.py (Supabase, or runs/<name>.json); returns the name."""
    if privacy == "none":
        return None
    m, p = metrics.compute(env.psyche, total), env.psyche
    if privacy == "limited":
        record = {"psyche": {"persona": p.persona, "initial_thought": p.initial_thought, "surveys": p.surveys, "control": p.control,
                             "emotions": p.emotions},     # what they named: start, after each stage
                  "metrics": {"feeling": {k: v for k, v in m["feeling"].items() if not k.startswith("hidden")},
                              "surveys": m["surveys"]}}
    else:
        record = {"psyche": asdict(p), "agent": asdict(agent), "reward": total,
                  "summary": summary(agent, p.initial_thought), "metrics": m,
                  "trace": tracing.url(sid) if sid else None}
    if mechanics:                                     # usage, cost, timing: numbers only, kept for "limited" too
        record["mechanics"] = mechanics
    return store.save_run(name or new_id(), {"id": sid, "source": source, "privacy": privacy, "arm": arm, "invite": invite,
                                             "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **record})


def log_state(o, env, agent, total, reward):
    """After a step: the environment (hidden feeling, what they named, reward) and the agent (belief,
    pattern/operator/reappraisal picks, scenario hits) on the observe span, as numbers to chart as
    scores, and in the step's entry in the run file."""
    snap = {"env": env.snapshot(), "agent": agent.snapshot(), "reward": reward,
            "total": {k: round(v, 3) for k, v in total.items()}}
    if agent.log:
        agent.log[-1]["snapshot"] = snap
    if o:
        o.update(output=snap)
        for name, value in (("env.valence", snap["env"]["valence"]), ("env.arousal", snap["env"]["arousal"]),
                            ("agent.belief_valence", snap["agent"]["belief_valence"]),
                            ("reward.storm_total", total["storm"]), ("reward.reappraise_total", total["reappraise"]),
                            ("scenarios.storm_share", snap["agent"]["scenarios"]["coverage"]["storm_share"])):
            o.score(name=name, value=float(value))
    return snap


def play(sid, env, agent, total, show=print):
    """One step: the agent acts, the person responds, the agent observes. Each is traced."""
    phase, step = agent.phase, agent.step
    with tracing.step(sid, f"agent.{agent.action_space()[0]}", as_type="agent", input={"phase": phase, "step": step}) as o:
        action = agent.act()
        if o:
            o.update(output=[t["text"] for t in action["deck"]])
    with tracing.step(sid, "env.respond", input=[t["text"] for t in action["deck"]]) as o:
        obs = env.step(action)
        if o:
            o.update(output={k: obs[k] for k in ("picked", "edits", "emotions", "reward")},
                     metadata={"hidden": env.psyche.felt[-1]})
            o.score(name="reward", value=obs["reward"])
    with tracing.step(sid, "agent.observe", as_type="agent", input={k: obs[k] for k in ("picked", "edits", "emotions")}) as o:
        reward = agent.observe(obs)
        total["reappraise" if phase == "reappraise" else "storm"] += reward
        log_state(o, env, agent, total, reward)
    return phase, step, action, obs, reward


def reflection_chapter(sid, env, reflect=None):
    """The last chapter: for each group of storm thoughts, the person's own way of seeing them (only
    with YOUR_TURN, or reflect=True); then how they feel now. Judged by the environment; no reward."""
    for i, g in enumerate(env.groups() if (YOUR_TURN if reflect is None else reflect) else []):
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
    env, agent = Environment(persona, args.thought, human=args.human), Agent(file=sid)
    with tracing.step(sid, "session.start", input={"persona": persona, "thought": args.thought}) as o:
        obs = env.reset()
        agent.start(obs)
        if o:
            o.update(output=obs)
    with tracing.step(sid, "agent.imagine", as_type="agent") as o:
        agent.imagine()
        if o:
            o.update(output=[f"{x['id']} [{x['theory']}] {x['text']}" for x in agent.scenarios])
    print(f"imagined {len(agent.scenarios)} scenarios → {agent.file}")
    with tracing.step(sid, "state.start") as o:             # the baseline, before the first deck
        log_state(o, env, agent, {"storm": 0.0, "reappraise": 0.0}, 0.0)
    total = {"storm": 0.0, "reappraise": 0.0}

    while agent.phase != "done":
        phase, step, action, obs, reward = play(sid, env, agent, total)
        e = agent.log[-1]
        print(f"\n[{step}] {phase} · {e['tool']} · {len(action['deck'])} thoughts · picked {len(obs['picked'])}")
        for t in (agent.deck[i] for i in obs["picked"]):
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
        reflection_chapter(sid, env, reflect=True if args.reflect else None)
    m = metrics.compute(env.psyche, total)
    print(json.dumps(m, indent=2))
    print(f"saved {save(env, agent, total, sid, source='human' if args.human else 'sim', sid=sid)}")
    tracing.score_session(sid, m)
    if tracing.ON:
        print(f"trace {tracing.url(sid)}")


if __name__ == "__main__":
    main()
