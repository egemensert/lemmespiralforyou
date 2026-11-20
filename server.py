"""Web app for lemmespiralforyou, week 5. The page is the person: it shows the agent's thoughts one
card at a time, and sends back which ones were adopted (and how they were edited) plus the
emotions named on the chips. Steps take a while, so each runs in a background thread and the
page polls the session.

After the look-back come the reflection chapter (the person writes their own reappraisal of each
group of storm thoughts) and a last "how do you feel?"; then the session's metrics are saved.

The EQ decentering subscale is asked three times: after the thought and its emotions, at the end
of the storm and at the end of the clearing. The page asks for whichever is due (`scale_due`),
while the next step is being written. During the storm and the clearing the person can skip to
the next stage.

    .venv/bin/uvicorn server:app --port 8005
"""

import random
import threading
import traceback
from pathlib import Path

import llm
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import actions as ac
import decentering as dc
import emotions as em
import metrics
import tracing
from agent import Agent, summary
from env import Environment
from run import PERSONA_PLACEHOLDER, save
from vocab import CARD

HERE = Path(__file__).parent
app = FastAPI()
lock = threading.Lock()

WORKING = {"start": "Reading your thought…", "seed": "The spiral is starting…",
           "operate": "Following your threads…", "reappraise": "Looking for a way through…",
           "edits": "Reading what you rewrote…"}


class Run:
    def __init__(self, persona, thought, emotions):
        self.id = random.Random().randbytes(5).hex()
        self.env, self.agent = Environment(persona, thought, emotions=emotions), Agent()
        self.action = None
        self.order = []                                       # this step's card ids, shuffled
        self.total = {"storm": 0.0, "reappraise": 0.0}
        self.busy, self.error, self.saved = None, None, None
        self.closed, self.metrics = False, None

    def act(self):
        self.busy = self.agent.phase
        with tracing.step(self.id, f"agent.{self.agent.action_space()[0]}", as_type="agent",
                          input={"phase": self.agent.phase, "step": self.agent.step}) as o:
            self.action = self.agent.act()
            if o:
                o.update(output=[t["text"] for t in self.action["sky"]])
        self.order = [t["id"] for t in self.action["sky"]]
        random.shuffle(self.order)                            # the order gives nothing away

    def finish(self):
        self.action = None
        self.save()

    def save(self):
        path = save(self.env, self.agent, self.total, HERE / self.saved if self.saved else None)
        self.saved = str(path.relative_to(HERE))


runs: dict[str, Run] = {}


def in_background(run, label, fn):
    with lock:
        if run.busy:
            raise HTTPException(409, "Still working on the last step.")
        run.busy, run.error = label, None

    def go():
        try:
            fn()
        except llm.AuthError:
            traceback.print_exc()
            run.error = ("The OpenRouter API key was rejected. Put a valid OPENROUTER_API_KEY "
                         "(it starts with sk-or-) in .env and try again.")
        except Exception as e:
            traceback.print_exc()
            run.error = str(e)
        finally:
            run.busy = None

    threading.Thread(target=go, daemon=True).start()


def view(run):
    a = run.agent
    out = {"id": run.id, "phase": a.phase, "stage": "done" if a.phase == "done" else a.stage(),
           "step": a.step, "busy": WORKING.get(run.busy) if run.busy else None, "error": run.error}
    if a.phase == "done":
        out["summary"] = summary(a, run.env.psyche.initial_thought)
        out["saved"] = run.saved
        out["groups"] = [{"word": g["word"], "thoughts": g["thoughts"]} for g in run.env.groups()]
        out["reflected"] = len(run.env.psyche.reflections)
        out["closed"], out["metrics"] = run.closed, run.metrics
    taken = {d["when"] for d in run.env.psyche.decentering}
    out["scale_due"] = next((w for w in dc.WHEN if w not in taken and due(run, w)), None)
    if run.action and not run.busy and a.phase != "done":
        text = {t["id"]: t["text"] for t in run.action["sky"]}
        out["cards"] = [{"id": i, "text": text[i]} for i in run.order]
        out["ask"] = run.action["card"] is not None          # the page draws all 40 chips, in its own order
    return out


def due(run, when):
    """Whether the decentering scale for `when` can be asked yet: at the start, once the storm is
    over (by its own end, a skip or ending the session), and once a clearing that began is over."""
    a = run.agent
    if when == "start":
        return True
    if when == "storm":
        return a.stage() != "storm" or a.phase == "done"
    return a.phase == "done" and any(e["phase"] == "reappraise" for e in a.log)


# ---------------------------------------------------------------- routes

class Start(BaseModel):
    persona: str = ""
    thought: str
    emotions: list[str] = []


class Step(BaseModel):
    picked: list[str] = []
    edits: dict[str, str] = {}
    emotions: list[str] = []
    skip: bool = False          # skip to the next stage after this deck (storm → clearing → look back)


class Scale(BaseModel):
    when: str
    answers: list[int]


class Reflection(BaseModel):
    index: int
    reply: str = ""


class Close(BaseModel):
    emotions: list[str] = []


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
def config():
    """What the page needs to draw chips: each word's emotion state, and each state's family and
    valence (for colour)."""
    return {"placeholder": PERSONA_PLACEHOLDER,
            "decentering": {"instructions": dc.INSTRUCTIONS, "scale": dc.SCALE, "items": dc.ITEMS},
            "spirals": len(ac.THEORIES),                 # cards in the first spiral deck, one per pattern
            "patterns": ac.THEORIES,                      # what each pattern, operator and reframe is (look-back hovers)
            "operators": {o: {k: v[k] for k in ("moves", "sounds_like")} for o, v in ac.OPERATORS.items()},
            "strategies": {r: {k: v[k] for k in ("mechanism", "change", "level", "sounds_like", "source")}
                           for r, v in ac.REGULATION.items()},
            "words": {w: s for s, ws in CARD.items() for w in ws},
            "states": {s: {"valence": em.VALENCE[s], "tier": em.tier(s)} for s in CARD}}


@app.post("/api/sessions")
def start(body: Start):
    if not body.thought.strip():
        raise HTTPException(400, "Write the thought first.")
    run = Run(body.persona.strip() or PERSONA_PLACEHOLDER, body.thought.strip(), body.emotions)
    runs[run.id] = run

    def first():
        with tracing.step(run.id, "session.start", input={"persona": run.env.psyche.persona,
                                                          "thought": run.env.psyche.initial_thought}):
            run.agent.start(run.env.reset())
        run.act()
    in_background(run, "start", first)
    return view(run)


@app.get("/api/sessions/{sid}")
def get(sid: str):
    if sid not in runs:
        raise HTTPException(404, "No such session.")
    return view(runs[sid])


@app.post("/api/sessions/{sid}/step")
def step(sid: str, body: Step):
    run = runs.get(sid)
    if not run or not run.action:
        raise HTTPException(404, "Nothing to respond to.")
    phase, action, stage = run.agent.phase, run.action, run.agent.stage()

    def go():
        with tracing.step(run.id, "env.respond", input=[t["text"] for t in action["sky"]]) as o:
            obs = run.env.record(action, body.model_dump())
            if o:
                o.update(output={k: obs[k] for k in ("picked", "edits", "emotions", "reward")},
                         metadata={"hidden": run.env.psyche.felt[-1]})
                o.score(name="reward", value=obs["reward"])
        if obs["edits"]:
            run.busy = "edits"
        with tracing.step(run.id, "agent.observe", as_type="agent") as o:
            reward = run.agent.observe(obs)
        run.total["reappraise" if phase == "reappraise" else "storm"] += reward
        if body.skip:
            run.agent.skip_stage(stage)
        if run.agent.phase == "done":
            run.finish()
        else:
            run.act()
    in_background(run, phase, go)
    return view(run)


@app.post("/api/sessions/{sid}/finish")
def finish(sid: str):
    """Stop early: show the look-back for whatever happened so far."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    if run.busy:
        raise HTTPException(409, "Still working on the last step.")
    run.agent.phase = "done"
    run.finish()
    return view(run)


@app.post("/api/sessions/{sid}/scale")
def scale(sid: str, body: Scale):
    """One administration of the decentering subscale."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    if body.when not in dc.WHEN or not dc.valid(body.answers):
        raise HTTPException(400, f"Rate all {len(dc.ITEMS)} items from 1 to {len(dc.SCALE)}.")
    psyche = run.env.psyche
    if any(d["when"] == body.when for d in psyche.decentering):
        raise HTTPException(409, "Already answered.")
    psyche.decentering.append({"when": body.when, "answers": body.answers, "score": dc.score(body.answers)})
    with tracing.step(run.id, "env.decentering", input={"when": body.when}) as o:
        if o:
            o.update(output={"answers": body.answers, "score": dc.score(body.answers)})
    if run.saved and not run.busy:              # already written once: write it again
        run.save()
    return view(run)


# ---------------------------------------------------------------- the last chapter


def done_run(sid):
    run = runs.get(sid)
    if not run or run.agent.phase != "done":
        raise HTTPException(404, "The session isn't over yet.")
    if run.closed:
        raise HTTPException(409, "This session is already closed.")
    return run


@app.post("/api/sessions/{sid}/reflect")
def reflect(sid: str, body: Reflection):
    """One reflection on group `index` (in order); an empty reply skips it. Judged by the
    environment, never shown to the agent, and it doesn't move the reward."""
    run = done_run(sid)
    if body.index != len(run.env.psyche.reflections) or body.index >= len(run.env.groups()):
        raise HTTPException(400, "Reflections go one group at a time, in order.")
    group = run.env.groups()[body.index]
    with tracing.step(run.id, "env.reflect", as_type="evaluator",
                      input={"group": group["word"], "thoughts": group["thoughts"]}) as o:
        judged = run.env.reflect(body.index, body.reply)
        if o:
            o.update(output={"reply": body.reply, "judged": judged})
    run.save()
    return view(run)


@app.post("/api/sessions/{sid}/close")
def close(sid: str, body: Close):
    """How they feel at the end; then the metrics, saved with the session."""
    run = done_run(sid)
    with tracing.step(run.id, "env.close", input={"emotions": body.emotions}):
        run.env.close(body.emotions)
    run.closed, run.metrics = True, metrics.compute(run.env.psyche, run.total)
    run.save()
    tracing.score_session(run.id, run.metrics)
    return view(run)
