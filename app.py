"""lemmespiralforyou in the terminal: you are the person.

    .venv/bin/python app.py            # you pick the thoughts and name your feelings
    .venv/bin/python app.py --debug    # also show the agent's belief, valence and reward each step

After the look-back comes your turn: write your own way of seeing each group of storm thoughts,
then say how you feel now. Ctrl-C ends the session at any point; whatever happened so far is
saved to runs/, with its metrics.
"""

import argparse

import questionary
from rich.console import Console
from rich.panel import Panel

import lookback
from agent import Agent, summary
from env import Environment, ask
import metrics
import tracing
from run import PERSONA_PLACEHOLDER, RUNS, YOUR_TURN, log_state, new_id, reflection_chapter, save

console = Console()

INTRO = {
    "seed": ("The storm", "Here are some ways a mind might keep going from your thought. "
                          "Pick the ones that sound like you."),
    "operate": ("The storm", "Following the spirals you picked."),
    "reappraise": ("The clearing", "Some other ways to see it. Pick any that land."),
}
WAIT = {"seed": "The clouds are gathering…", "operate": "The clouds are gathering…",
        "reappraise": "Looking for a way through…"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true")
    debug = p.parse_args().debug

    console.print(Panel("[bold]lemmespiralforyou[/bold] ❤︎\nThe agent spirals with you, so you can see how you spiral.",
                        expand=False))
    persona = ask(questionary.text(
        "Who are you? One sentence: role, age, relationship status, gender, where you study or work.",
        default=PERSONA_PLACEHOLDER))
    thought = ""
    while not thought.strip():
        thought = ask(questionary.text("What's on your mind?"))

    sid = new_id()
    env, agent = Environment(persona, thought, human=True), Agent(file=str(RUNS / "imagination" / f"{sid}.json"))
    total = {"storm": 0.0, "reappraise": 0.0}
    try:
        obs = env.reset()                            # asks how you feel about the thought
        with console.status("Reading your thought…"), tracing.step(sid, "session.start", input={"thought": thought}):
            agent.start(obs)
        with console.status("Picturing your world…"), tracing.step(sid, "agent.imagine", as_type="agent"):
            agent.imagine()
        shown = None
        while agent.phase != "done":
            phase = agent.phase
            if phase != shown:                       # a short intro when the phase changes
                title, line = INTRO[phase]
                console.rule(f"[bold]{title}[/bold]")
                console.print(line)
                shown = phase
            with console.status(WAIT[phase]), tracing.step(sid, f"agent.{agent.action_space()[0]}", as_type="agent"):
                action = agent.act()
            with tracing.step(sid, "env.respond") as o:  # you answer here, outside the spinner
                obs = env.step(action)
                if o:
                    o.score(name="reward", value=obs["reward"])
            with tracing.step(sid, "agent.observe", as_type="agent") as o:
                reward = agent.observe(obs)
                total["reappraise" if phase == "reappraise" else "storm"] += reward
                log_state(o, env, agent, total, reward)
            if phase == "reappraise" and agent.phase == "reappraise":   # after a clearing deck, you decide
                if not ask(questionary.confirm("Keep healing?", default=True)):
                    agent.phase = "done"
            if debug:
                e = agent.log[-1]
                now = ", ".join(f"{s} {p:.0%}" for s, p in e["belief_after"])
                console.print(f"[dim]belief {now} · valence {e['valence_after']:.2f} · reward {reward:+.2f}[/dim]")
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/dim]")

    lookback.show(summary(agent, env.psyche.initial_thought))
    try:
        console.rule("[bold]Your turn[/bold]" if YOUR_TURN else "[bold]Before you go[/bold]")
        reflection_chapter(sid, env)
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/dim]")
    console.print(f"[dim]saved {save(env, agent, total, RUNS / f'{sid}.json', source='terminal', sid=sid)}[/dim]")
    tracing.score_session(sid, metrics.compute(env.psyche, total))


if __name__ == "__main__":
    main()
