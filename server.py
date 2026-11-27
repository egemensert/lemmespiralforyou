"""Web app for lemmespiralforyou, week 5. The page is the person: it shows the agent's thoughts one
card at a time, and sends back which ones were adopted (and how they were edited) plus the
emotions named on the chips. Steps take a while, so each runs in a background thread and the
page polls the session.

After the look-back come the reflection chapter (the person writes their own reappraisal of each
group of storm thoughts) and a last "how do you feel?"; then the session's metrics are saved.

The questionnaires (surveys.py) come before and after: the pre-survey (SES, EQ decentering) once
the thought and its feeling are in, while the first deck is being written; the post-survey (EQ
decentering again, R2T2, TSRI insight) when the session ends (before the look-back). The page asks for
whichever instrument is due (`survey_due`). During the storm and the clearing the person can skip
to the next stage.

    .venv/bin/uvicorn server:app --port 8005
"""

import json
import os
import random
import re
import threading
import traceback
from pathlib import Path

import llm
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

import actions as ac
import surveys as sv
import emotions as em
import metrics
import tracing
from agent import Agent, summary
from env import Environment
from run import PERSONA_HINT, PERSONA_PLACEHOLDER, PRIVACY, RUNS, YOUR_TURN, log_state, new_id, save
from vocab import CARD

HERE = Path(__file__).parent
app = FastAPI()
lock = threading.Lock()

WORKING = {"start": "Reading your thought…", "imagine": "Picturing your world…", "seed": "The spiral is starting…",
           "operate": "Checking if there are any thoughts left…", "reappraise": "Looking for a way through…",
           "edits": "Reading what you rewrote…"}


class Run:
    def __init__(self, persona, thought, emotions, privacy="full"):
        self.id = random.Random().randbytes(5).hex()
        self.privacy = privacy                                # what the person agreed to share (run.save)
        if privacy != "full":                                 # no logs: nothing of theirs goes to Langfuse
            tracing.mute(self.id)
        self.env = Environment(persona, thought, emotions=emotions)
        self.agent = Agent(file=str(HERE / "runs" / "imagination" / f"{self.id}.json") if privacy == "full" else None)
        self.action = None                                    # the finished step: every card, and whether to ask
        self.cards = []                                       # this step's cards so far, in the order they arrived
        self.cards_lock = threading.Lock()
        self.deck_size = 0                                    # how many cards this deck will have
        self.total = {"storm": 0.0, "reappraise": 0.0}
        self.busy, self.error, self.saved = None, None, None
        self.closed, self.metrics = False, None
        self.ask_continue = False                             # a clearing deck is done: keep healing, or end?
        self.felt = threading.Event()                         # the first feeling is in (imagining starts before it)
        self.stop_requested = False                           # "end session" while a deck was being written

    def act(self):
        """Write the next deck. Cards show up on the page as they arrive (a pattern that's quick to
        write isn't a pattern that's likely, so the arrival order gives nothing away); the step can
        be answered once all of them are in."""
        self.busy = self.agent.phase
        self.action, self.cards = None, []
        self.deck_size = self.agent.expected()                # known before its cards are written

        def arrived(cards):
            with self.cards_lock:
                self.cards = self.cards + cards
        with tracing.step(self.id, f"agent.{self.agent.action_space()[0]}", as_type="agent",
                          input={"phase": self.agent.phase, "step": self.agent.step}) as o:
            self.action = self.agent.act(on_cards=arrived)
            if o:
                o.update(output=[t["text"] for t in self.action["deck"]])

    def finish(self):
        """The session is over. Without the "Your turn" chapter it closes at once, so the post-survey
        comes next and the look-back after it."""
        self.action = None
        if not YOUR_TURN and not self.closed:
            self.close([])
        else:
            self.save()

    def close(self, emotions):
        with tracing.step(self.id, "env.close", input={"emotions": emotions}):
            self.env.close(emotions)
        self.closed, self.metrics = True, metrics.compute(self.env.psyche, self.total)
        self.save()
        tracing.score_session(self.id, {k: v for k, v in self.metrics.items() if k != "surveys"})   # surveys: once the post-survey is in

    def save(self):
        path = save(self.env, self.agent, self.total, HERE / self.saved if self.saved else RUNS / f"{new_id()}-{self.id}.json",
                    privacy=self.privacy, source="web", sid=self.id)
        self.saved = path and str(path.relative_to(HERE))


runs: dict[str, Run] = {}


def in_background(run, label, fn):
    with lock:
        if run.busy:
            raise HTTPException(409, "Still working on the last step.")
        run.busy, run.error = label, None

    def go():
        if run.privacy != "full":
            tracing.silence()                                 # this thread's model calls stay untraced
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
            if run.stop_requested:                            # ended mid-deck: end now that the work is done
                run.stop_requested = False
                end(run)
            run.busy = None

    threading.Thread(target=go, daemon=True).start()


def end(run):
    """End the session here: the look-back for whatever happened so far."""
    run.agent.phase = "done"
    run.ask_continue = False
    run.finish()


def view(run):
    a = run.agent
    out = {"id": run.id, "phase": a.phase, "stage": "done" if a.phase == "done" else a.stage(),
           "step": a.step, "busy": WORKING.get(run.busy) if run.busy else None, "error": run.error}
    if run.stop_requested:                                    # ending: no more cards, just wait
        out["busy"] = "Wrapping up…"
        return out
    if a.phase == "done":
        out["summary"] = summary(a, run.env.psyche.initial_thought)
        out["saved"] = run.saved
        out["groups"] = [{"word": g["word"], "thoughts": g["thoughts"]} for g in run.env.groups()]
        out["reflected"] = len(run.env.psyche.reflections)
        out["closed"], out["metrics"] = run.closed, run.metrics
    out["feeling_due"] = not run.felt.is_set()             # the page asks it right after BEGIN
    out["survey_due"] = survey_due(run)
    out["ask_continue"] = run.ask_continue and not run.busy and a.phase != "done"
    if run.cards and a.phase != "done":
        out["cards"] = list(run.cards)
        out["more"] = not (run.action and not run.busy)       # still being written: answer once it's all in
        rejected = len(getattr(a, "draft", {}).get("rejected", []))   # cards the novelty filter turned away
        out["total"] = max(run.deck_size - rejected, len(run.cards)) if out["more"] else len(run.cards)
        if not out["more"]:
            out["ask"] = run.action["card"] is not None      # the page draws all 40 chips, in its own order
    return out


def survey_due(run):
    """The next questionnaire to ask: the pre-survey from the start, the post-survey once the
    session is closed (as soon as it ends; after the "Your turn" chapter when that is on)."""
    taken = {(d["when"], d["instrument"]) for d in run.env.psyche.surveys}
    for when in ("pre", "post") if run.closed else ("pre",):
        if (i := sv.due(taken, when)):
            return {"when": when, "instrument": i, "first": i == sv.SCHEDULE[when][0]}
    return None


# ---------------------------------------------------------------- routes

class Start(BaseModel):
    persona: str = ""
    thought: str
    emotions: list[str] | None = None   # None: named next, with /feeling (imagining starts meanwhile)
    privacy: str = ""            # full | limited | none: what may be kept (asked on the first screen)


class Step(BaseModel):
    picked: list[str] = []
    dropped: list[str] = []     # cards swiped left (cards left undecided by a skip are in neither)
    edits: dict[str, str] = {}
    emotions: list[str] = []
    skip: bool = False          # skip to the next stage after this deck (storm → clearing → look back)


class Survey(BaseModel):
    when: str
    instrument: str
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
    return {"placeholder": PERSONA_HINT,
            "your_turn": YOUR_TURN,                       # the "Your turn" chapter after the look-back (off by default)
            "surveys": sv.INSTRUMENTS,                   # the questionnaires, asked before and after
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
    if not body.persona.strip():
        raise HTTPException(400, "Share your background first.")
    if body.privacy not in PRIVACY:
        raise HTTPException(400, "Choose what you'd like to share.")
    run = Run(body.persona.strip() or PERSONA_PLACEHOLDER, body.thought.strip(), body.emotions or [], body.privacy)
    runs[run.id] = run
    if body.emotions is not None:
        run.felt.set()

    def first():
        # The scenarios need only who they are and the thought, so they're imagined while the person
        # names the feeling (and then does the pre-survey); the rest waits for the feeling.
        run.busy = "imagine"
        with tracing.step(run.id, "agent.imagine", as_type="agent",
                          input={"persona": run.env.psyche.persona, "thought": run.env.psyche.initial_thought}) as o:
            run.agent.imagine(run.env.psyche.persona, run.env.psyche.initial_thought)
            if o:
                o.update(output=[f"{x['id']} [{x['theory']}] {x['text']}" for x in run.agent.scenarios])
        if not run.felt.wait(timeout=3 * 3600):
            raise RuntimeError("The session was left before the feeling was named.")
        run.busy = "start"
        with tracing.step(run.id, "session.start", input={"persona": run.env.psyche.persona,
                                                          "thought": run.env.psyche.initial_thought,
                                                          "emotions": run.env.initial_emotions}):
            run.agent.start(run.env.reset())
        run.agent.write_scenarios()
        with tracing.step(run.id, "state.start") as o:     # the baseline, before the first deck
            log_state(o, run.env, run.agent, run.total, 0.0)
        run.act()
    in_background(run, "imagine", first)
    return view(run)


class Feeling(BaseModel):
    emotions: list[str] = []


@app.post("/api/sessions/{sid}/feeling")
def feeling(sid: str, body: Feeling):
    """How the thought feels, named after BEGIN (the scenarios are being imagined meanwhile)."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    if run.felt.is_set():
        raise HTTPException(409, "The feeling is already in.")
    run.env.initial_emotions = body.emotions
    run.felt.set()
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
    if run.busy:
        raise HTTPException(409, "Still writing this deck.")
    phase, action, stage = run.agent.phase, run.action, run.agent.stage()
    run.action, run.cards = None, []                          # this deck is answered

    def go():
        with tracing.step(run.id, "env.respond", input=[t["text"] for t in action["deck"]]) as o:
            obs = run.env.record(action, body.model_dump())
            if o:
                o.update(output={k: obs[k] for k in ("picked", "dropped", "edits", "emotions", "reward")},
                         metadata={"hidden": run.env.psyche.felt[-1]})
                o.score(name="reward", value=obs["reward"])
        if obs["edits"]:
            run.busy = "edits"
        with tracing.step(run.id, "agent.observe", as_type="agent") as o:
            reward = run.agent.observe(obs)
            run.total["reappraise" if phase == "reappraise" else "storm"] += reward
            log_state(o, run.env, run.agent, run.total, reward)
        if body.skip:
            run.agent.skip_stage(stage)
        if run.agent.phase == "done":
            run.finish()
        elif phase == "reappraise":                           # after a clearing deck, the person decides
            run.ask_continue = True
        else:
            run.act()
    in_background(run, phase, go)
    return view(run)


class Swipe(BaseModel):
    card: str
    keep: bool = False
    undo: bool = False              # the person took back their last swipe on this card
    edited: str | None = None       # their words, if they rewrote the card before keeping it
    index: int = 0                  # its place in the deck
    ms: int | None = None           # how long it was on top before the swipe


@app.post("/api/sessions/{sid}/swipe")
def swipe(sid: str, body: Swipe):
    """One swipe, logged as it happens (the deck itself is answered as a whole, with /step). The
    person's hidden state moves only when the deck is answered, so the environment here is as of
    the last deck; the swipe, the card's tags and the deck's progress are new."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    a = run.agent
    card = a.deck.get(body.card, {})
    event = {"step": a.step, "phase": a.phase, **body.model_dump()}
    run.env.psyche.swipes.append(event)
    deck = [e for e in run.env.psyche.swipes if e["step"] == a.step and e["phase"] == a.phase]
    decided = {}
    for e in deck:                                            # the deck so far, undos applied
        if e["undo"]:
            decided.pop(e["card"], None)
        else:
            decided[e["card"]] = e["keep"]
    with tracing.step(run.id, "person.swipe", input=event) as o:
        if o:
            o.update(output={
                "card": {k: card.get(k) for k in ("text", "draft", "theory", "operator", "regulation",
                                                  "emotion", "emotions", "scenarios", "chain")},
                "deck": {"decided": len(decided), "kept": sum(decided.values()),
                         "arrived": len(run.cards), "size": max(run.deck_size, len(run.cards))},
                "env": {**run.env.snapshot(), "as_of": "last deck"},
                "agent": a.snapshot(), "total": run.total})
    return {"ok": True}


class Continue(BaseModel):
    go: bool


@app.post("/api/sessions/{sid}/continue")
def keep_healing(sid: str, body: Continue):
    """After a clearing deck: write the next one, or end the session and show the look-back."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    if run.busy or not run.ask_continue:
        raise HTTPException(409, "Nothing to decide right now.")
    run.ask_continue = False
    with tracing.step(run.id, "person.continue", input={"go": body.go}):
        pass
    if body.go:
        in_background(run, "reappraise", run.act)
    else:
        end(run)
    return view(run)


@app.post("/api/sessions/{sid}/finish")
def finish(sid: str):
    """Stop early: show the look-back for whatever happened so far."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    with lock:
        if run.busy:                                          # a deck is being written: end once it's in
            run.stop_requested = True
            return view(run)
    end(run)
    return view(run)


@app.post("/api/sessions/{sid}/survey")
def survey(sid: str, body: Survey):
    """One questionnaire, answered whole. Only the one that's due is taken."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    due = survey_due(run)
    if not due or (due["when"], due["instrument"]) != (body.when, body.instrument):
        raise HTTPException(409, "That questionnaire isn't due.")
    if not sv.valid(body.instrument, body.answers):
        raise HTTPException(400, "Answer every question.")
    score = sv.score(body.instrument, body.answers)
    run.env.psyche.surveys.append({"when": body.when, "instrument": body.instrument,
                                   "answers": body.answers, "score": score})
    with tracing.step(run.id, f"survey.{body.when}.{body.instrument}", as_type="evaluator", input=body.model_dump()) as o:
        if o:
            o.update(output=score)
    if run.closed:                                            # the post-survey: the metrics again, with it
        run.metrics = metrics.compute(run.env.psyche, run.total)
        if not survey_due(run):
            tracing.score_session(run.id, {"surveys": run.metrics["surveys"]})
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
    if not YOUR_TURN:
        raise HTTPException(404, "The Your turn chapter is off (YOUR_TURN=1 turns it on).")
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
    run.close(body.emotions)
    return view(run)


# ---------------------------------------------------------------- admin: the saved sessions
# ADMIN_TOKEN in .env: the panel and its API need ?token=<it>. Without one, only this machine
# (localhost) can open them. Only what each person agreed to share was saved, so that's all it shows.

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
RUN_FILE = re.compile(r"^[\w-]+\.json$")


def admin_only(request: Request):
    if ADMIN_TOKEN:
        if request.query_params.get("token") != ADMIN_TOKEN:
            raise HTTPException(403, "Wrong or missing admin token.")
    elif request.client.host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "Set ADMIN_TOKEN in .env to open the admin panel from another machine.")


def fresh(d):
    """A saved run with its reported feeling recomputed under the current rule (start → after
    Heal), so runs saved before the rule changed read the same as new ones."""
    p = d.get("psyche") or {}
    if p.get("emotions") is not None:
        d.setdefault("metrics", {})
        d["metrics"]["feeling"] = {**(d["metrics"].get("feeling") or {}),
                                   **metrics.reported(p["emotions"], p.get("selected") or [],
                                                      (d.get("agent") or {}).get("log") or [])}
    return d


def overview(name, d):
    d = fresh(d)
    m, p = d.get("metrics") or {}, d.get("psyche") or {}
    sv_, f = m.get("surveys") or {}, m.get("feeling") or {}
    dc_, r2 = sv_.get("decentering") or {}, sv_.get("r2t2") or {}
    return {"file": name, "id": d.get("id"), "saved_at": d.get("saved_at"), "privacy": d.get("privacy"),
            "source": d.get("source"), "persona": p.get("persona"), "thought": p.get("initial_thought"),
            "surveys": len(p.get("surveys") or []),
            "decentering_pre": dc_.get("pre"), "decentering_post": dc_.get("post"), "decentering_delta": dc_.get("delta"),
            "delta_valence": f.get("delta_valence"), "delta_arousal": f.get("delta_arousal"),
            "reflection": r2.get("reflection"), "rumination": r2.get("rumination"), "insight": sv_.get("tsri_insight")}


@app.get("/admin")
def admin_page(request: Request):
    admin_only(request)
    return FileResponse(HERE / "static" / "admin.html")


@app.get("/api/admin/sessions")
def admin_sessions(request: Request):
    admin_only(request)
    out = []
    for f in sorted(RUNS.glob("*.json"), reverse=True):
        try:
            out.append(overview(f.name, json.loads(f.read_text())))
        except (json.JSONDecodeError, AttributeError):
            continue
    return out


@app.get("/api/admin/sessions/{name}")
def admin_session(name: str, request: Request):
    admin_only(request)
    f = RUNS / name
    if not RUN_FILE.match(name) or not f.is_file():
        raise HTTPException(404, "No such session.")
    return fresh(json.loads(f.read_text()))
