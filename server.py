"""Web app for lemmespiralforyou, week 5. The page is the person: it shows the agent's thoughts one
card at a time, and sends back which ones were adopted (and how they were edited) plus the
emotions named on the chips. Steps take a while, so each runs in a background thread and the
page polls the session.

After the look-back come the reflection chapter (the person writes their own reappraisal of each
group of storm thoughts) and a last "how do you feel?"; then the session's metrics are saved.

Invites: the page needs an invite link (/?invite=CODE); codes are made in the admin panel, each can be
used by many people. A/B test: each session started with a code is assigned an arm at random (a code
can be pinned to one arm, for testing). A (treatment) is
the agent: spiral, heal, look-back. B (control) has the same start, feeling and pre-survey, then one
page that lists the rumination patterns and reappraisal strategies (no model calls), a feeling check,
and the post-survey.

The pre-survey is its own page, taken once per invite code before any session (/presurvey?invite=CODE):
what makes them spiral (their own words), how they feel when they spiral (the chips), then SES and EQ
decentering. It is kept under the code (store.py),
and every session started with that code begins from it: its feeling words are the session's first
feeling, and its answers are copied in as the session's pre-survey. A session can't start without it.
The post-survey (EQ decentering again, R2T2, TSRI insight) comes when the session ends (before the
look-back); the page asks for whichever instrument is due (`survey_due`). During the storm and the
clearing the person can skip to the next stage.

    .venv/bin/uvicorn server:app --port 8005
"""

import os
import html
import random
import re
import secrets
import threading
import time
import traceback
from pathlib import Path

import llm
import meter
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel

import actions as ac
import surveys as sv
import emotions as em
import metrics
import tracing
from agent import Agent, summary
from env import Environment
import store
from run import PERSONA_HINT, PERSONA_PLACEHOLDER, PRIVACY, YOUR_TURN, log_state, new_id, save
from vocab import CARD

HERE = Path(__file__).parent
app = FastAPI()
lock = threading.Lock()

WORKING = {"start": "Reading your thought…", "imagine": "Picturing your world…", "seed": "The spiral is starting…",
           "operate": "Checking if there are any thoughts left…", "reappraise": "Looking for a way through…",
           "edits": "Reading what you rewrote…"}


class Run:
    def __init__(self, persona, thought, emotions, privacy="full", arm="A", invite=None, id=None):
        self.id = id or random.Random().randbytes(5).hex()
        self.privacy = privacy                                # what the person agreed to share (run.save)
        self.arm = arm                                        # A: the agent (treatment); B: the content page (control)
        self.invite = invite                                  # the invite code the session started with
        if privacy != "full":                                 # no logs: nothing of theirs goes to Langfuse
            tracing.mute(self.id)
        self.env = Environment(persona, thought, emotions=emotions)
        self.agent = Agent(file=self.id if privacy == "full" else None)
        self.action = None                                    # the finished step: every card, and whether to ask
        self.cards = []                                       # this step's cards so far, in the order they arrived
        self.cards_lock = threading.Lock()
        self.deck_size = 0                                    # how many cards this deck will have
        self.total = {"storm": 0.0, "reappraise": 0.0}
        self.busy, self.error, self.saved = None, None, None
        self.closed, self.metrics = False, None
        self.ask_continue = False                             # a clearing deck is done: keep healing, or end?
        self.felt = threading.Event()                         # the first feeling is in (imagining starts before it)
        self.meter, self.started, self.imagine_seconds = meter.new(), time.time(), None   # usage and timing (mechanics)
        self.stop_requested = False                           # "end session" while a deck was being written
        self.save_due = False                                 # a save asked for while a deck was being written
        self.timeline = []                                    # [{screen, at}]: when each screen came up (mechanics)
        self.ended = None                                     # when the last questionnaire came in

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

    def mechanics(self):
        """Numbers only, so kept at every privacy level that saves: usage, cost and timing."""
        return {"usage": meter.snapshot(self.meter), "imagine_seconds": self.imagine_seconds,
                "session_seconds": round((self.ended or time.time()) - self.started), "decks": metrics.decks(self.agent.log),
                "timeline": list(self.timeline)}

    def save_soon(self):
        """Save now, or as soon as the deck being written is done (the agent can't be copied mid-step).
        So the invite code, the start and each survey are kept as they happen, not only at the end."""
        with lock:
            if self.busy:
                self.save_due = True
                return
            self.save()

    def save(self):
        self.saved = save(self.env, self.agent, self.total, self.saved or f"{new_id()}-{self.id}",
                    privacy=self.privacy, source="web", sid=self.id, mechanics=self.mechanics(), arm=self.arm,
                    invite=self.invite)


runs: dict[str, Run] = {}


def in_background(run, label, fn):
    with lock:
        if run.busy:
            raise HTTPException(409, "Still working on the last step.")
        run.busy, run.error = label, None

    def go():
        meter.use(run.meter)                                  # this session's model calls count toward it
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
            with lock:
                if run.save_due:
                    run.save_due = False
                    try:
                        run.save()
                    except Exception:
                        traceback.print_exc()
                run.busy = None

    threading.Thread(target=go, daemon=True).start()


def end(run):
    """End the session here: the look-back for whatever happened so far."""
    run.agent.phase = "done"
    run.ask_continue = False
    run.finish()


def view(run):
    a = run.agent
    out = {"id": run.id, "arm": run.arm, "phase": a.phase, "stage": "done" if a.phase == "done" else a.stage(),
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
            before = next((d["answers"] for d in run.env.psyche.surveys
                           if when == "post" and d["when"] == "pre" and d["instrument"] == i), None)
            return {"when": when, "instrument": i, "first": i == sv.SCHEDULE[when][0],
                    "before": before}             # a repeated questionnaire: their earlier answers, shown marked
    return None


# ---------------------------------------------------------------- routes

class Start(BaseModel):
    persona: str = ""
    thought: str
    emotions: list[str] | None = None   # unused: the first feeling comes from the pre-survey
    privacy: str = ""            # full | limited | none: what may be kept (asked on the first screen)
    invite: str = ""             # the invite code from the link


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


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/presurvey", methods=["GET", "HEAD"])          # the same page, in its pre-survey mode
def index(request: Request):
    """The page, with its link-preview tags pointing at this server's public address: behind the
    Cloudflare Worker that is the x-forwarded-host / -proto it sets, else the address asked for."""
    host = request.headers.get("x-forwarded-host")
    base = (f"{request.headers.get('x-forwarded-proto', 'https')}://{host}" if host
            else str(request.base_url).rstrip("/"))
    return HTMLResponse((HERE / "static" / "index.html").read_text().replace("{{BASE}}", html.escape(base)))


@app.get("/health", include_in_schema=False)
def health():
    """For the container platform: the server is up (no database or model call)."""
    return {"ok": True}


ICONS = {"favicon.svg": "image/svg+xml", "favicon.png": "image/png", "apple-touch-icon.png": "image/png",
         "favicon.ico": "image/png"}                     # /favicon.ico: browsers ask for it; a PNG works there


def _icon(name):
    def serve():
        return FileResponse(HERE / "static" / ("favicon.png" if name == "favicon.ico" else name), media_type=ICONS[name],
                            headers={"Cache-Control": "public, max-age=86400"})
    return serve


for _name in ICONS:                                      # one route each: a catch-all would shadow the API
    app.add_api_route(f"/{_name}", _icon(_name), methods=["GET", "HEAD"], include_in_schema=False)


@app.api_route("/og.png", methods=["GET", "HEAD"])
def og_image():
    return FileResponse(HERE / "static" / "og.png", media_type="image/png")


# ---------------------------------------------------------------- invites
# Codes live in store.py (Supabase table invites, or runs/invites/invites.json): code, label, arm, active, created, uses. arm is "random"
# (the study) or "A" / "B" (a code for testing one arm).

CODE_CHARS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"            # no 0/O, 1/I/L


def use_invite(code):
    inv = store.use_invite((code or "").strip().upper())
    if not inv:
        raise HTTPException(403, "This is an internal study: you need a sign-in link to take part.")
    return inv


@app.get("/api/invite/{code}")
def check_invite(code: str):
    """Whether a link's code works, whether its pre-survey is done, and (until the session is taken)
    what they wrote makes them spiral, shown back on the start page as a reminder. Nothing else."""
    code = code.strip().upper()
    inv = store.invite(code)
    if not inv or not inv.get("active", True):
        raise HTTPException(404, "No such invite.")
    pre = store.presurvey(code) or {}
    taken = bool(pre.get("session"))
    return {"ok": True, "presurvey": bool(pre.get("done_at")), "taken": taken,
            "spiral": None if taken else pre.get("spiral")}


# ---------------------------------------------------------------- the pre-survey: its own page, once per code
# Kept under the invite code as each answer comes in: {invite, started, spiral, feeling, surveys, done_at, session}.
# spiral: what makes them spiral, in their own words (the study's question: which experiences set it off).
# Each person takes the experience once: `session` is the one their code started ({id, started}).

PRE_STEPS = ["spiral", "feeling", *sv.SCHEDULE["pre"]]
WORDS = {w for ws in CARD.values() for w in ws}
pre_lock = threading.Lock()


def pre_code(code):
    code = code.strip().upper()
    inv = store.invite(code)
    if not inv or not inv.get("active", True):
        raise HTTPException(404, "No such invite.")
    return code


def pre_due(d):
    """The next step of the pre-survey (the feeling, then each questionnaire), or None when it's done."""
    taken = {x["instrument"] for x in d["surveys"]}
    return next((s for s in PRE_STEPS if (d.get(s) is None if s in ("spiral", "feeling") else s not in taken)), None)


def pre_view(d):
    due = pre_due(d)
    return {"due": due, "first": due == PRE_STEPS[0] and not d["surveys"], "done": due is None}


def pre_load(code):
    return store.presurvey(code) or {"invite": code, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "spiral": None, "feeling": None, "surveys": [], "done_at": None}


def pre_save(code, d):
    if pre_due(d) is None and not d["done_at"]:
        d["done_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    store.save_presurvey(code, d)
    return pre_view(d)


# ---------------------------------------------------------------- /join: a code of their own, from the booking
# Calendly's booking redirect (Confirmation page → Redirect to an external site) sends each person to
# /join?k=JOIN_KEY: a new invite code (arm at random), then straight to its pre-survey. Nothing about
# them comes along: the redirect must not pass event details, and anything it does pass is dropped
# here. The same browser coming back gets its code again, until its session has been taken.

JOIN_KEY = os.getenv("JOIN_KEY", "")
JOIN_COOKIE = "lsfy_code"


def new_code(label, arm="random"):
    while True:                                               # a new random code; retry on the rare clash
        code = "".join(random.SystemRandom().choice(CODE_CHARS) for _ in range(6))
        inv = store.new_invite(code, label.strip()[:80], arm)
        if inv:
            return inv


@app.get("/join")
def join(request: Request, k: str = ""):
    if not JOIN_KEY or not secrets.compare_digest(k.encode(), JOIN_KEY.encode()):
        return RedirectResponse("./", status_code=303)       # the invite gate: "you need a sign-in link"
    code = request.cookies.get(JOIN_COOKIE, "")
    inv = store.invite(code) if re.fullmatch(r"[A-Z0-9]{6}", code) else None
    if not inv or not inv.get("active", True) or (store.presurvey(code) or {}).get("session"):
        code = new_code(f"booked {time.strftime('%Y-%m-%d %H:%M')}")["code"]
    out = RedirectResponse(f"presurvey?invite={code}", status_code=303)
    out.set_cookie(JOIN_COOKIE, code, max_age=60 * 24 * 3600, httponly=True, samesite="lax",
                   secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https")
    return out


@app.get("/api/presurvey/{code}")
def presurvey_state(code: str):
    return pre_view(pre_load(pre_code(code)))


class PreSpiral(BaseModel):
    text: str


class PreFeeling(BaseModel):
    emotions: list[str] = []


class PreSurvey(BaseModel):
    instrument: str
    answers: list[int]


@app.post("/api/presurvey/{code}/spiral")
def presurvey_spiral(code: str, body: PreSpiral):
    """What makes them spiral, in their own words."""
    code, text = pre_code(code), body.text.strip()
    if not text:
        raise HTTPException(400, "Write a few words first.")
    with pre_lock:
        d = pre_load(code)
        if pre_due(d) != "spiral":
            raise HTTPException(409, "That's already in.")
        d["spiral"] = text[:2000]
        return pre_save(code, d)


@app.post("/api/presurvey/{code}/feeling")
def presurvey_feeling(code: str, body: PreFeeling):
    """How they feel right now (they may pick nothing): the first feeling of every session they start."""
    code = pre_code(code)
    with pre_lock:
        d = pre_load(code)
        if pre_due(d) != "feeling":
            raise HTTPException(409, "The feeling is already in.")
        d["feeling"] = [w for w in dict.fromkeys(body.emotions) if w in WORDS]
        return pre_save(code, d)


@app.post("/api/presurvey/{code}/survey")
def presurvey_survey(code: str, body: PreSurvey):
    """One questionnaire, answered whole. Only the one that's due is taken."""
    code = pre_code(code)
    with pre_lock:
        d = pre_load(code)
        if pre_due(d) != body.instrument:
            raise HTTPException(409, "That questionnaire isn't due.")
        if not sv.valid(body.instrument, body.answers):
            raise HTTPException(400, "Answer every question.")
        d["surveys"].append({"instrument": body.instrument, "answers": body.answers,
                             "score": sv.score(body.instrument, body.answers),
                             "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return pre_save(code, d)


@app.get("/api/config")
def config():
    """What the page needs to draw chips: each word's emotion state, and each state's family and
    valence (for colour)."""
    return {"placeholder": PERSONA_HINT,
            # where what they write goes, for the consent text on the start page
            "writer": (f"AI models (Claude by Anthropic, with {llm.FALLBACK.split('/')[0].title()} "
                       f"via OpenRouter as a backup)") if llm.CLAUDE else
                      f"an AI model ({llm.MODEL.split('/')[0].title()}, via OpenRouter)",
            "your_turn": YOUR_TURN,                       # the "Your turn" chapter after the look-back (off by default)
            "surveys": sv.INSTRUMENTS,                   # the questionnaires, asked before and after
            "control": {                                 # arm B's content page: the patterns the agent works with
                "rumination": [{"id": n, "title": n.replace("_", " ").capitalize(), "source": f"{t['theory']} · {t['source']}",
                                "text": t["does"], "example": t["sounds_like"]} for n, t in ac.THEORIES.items()],
                "reappraisal": [{"id": n, "title": n.replace("_", " ").capitalize(), "source": ac.REGULATION[n]["source"],
                                 "text": ac.REGULATION[n]["sounds_like"], "example": None} for n in ac.eligible(None)]},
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
    code = (body.invite or "").strip().upper()
    with pre_lock:                                        # one experience per person: claimed here, once
        pre = store.presurvey(code) or {}
        if not pre.get("done_at"):
            raise HTTPException(409, "Please do the pre-survey first.")
        if pre.get("session"):
            raise HTTPException(409, "You've already taken part. Each person takes the experience once.")
        invite = use_invite(body.invite)                  # 403 without a valid code
        sid = random.Random().randbytes(5).hex()
        pre["session"] = {"id": sid, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        store.save_presurvey(code, pre)
    arm = invite["arm"] if invite["arm"] in ("A", "B") else random.choice("AB")
    run = Run(body.persona.strip() or PERSONA_PLACEHOLDER, body.thought.strip(), pre["feeling"], body.privacy, arm,
              invite["code"], sid)
    run.env.psyche.surveys = [{"when": "pre", "instrument": x["instrument"], "answers": x["answers"],
                               "score": x["score"], "at": x["at"]} for x in pre["surveys"]]   # taken on its own page
    runs[run.id] = run
    run.felt.set()                                        # the first feeling is the pre-survey's
    run.save()                                            # the start, under its invite code, before anything can go wrong

    if arm == "B":                                        # control: no agent, just the person's starting state
        def control():
            if not run.felt.wait(timeout=3 * 3600):
                raise RuntimeError("The session was left before the feeling was named.")
            with tracing.step(run.id, "session.start", input={"arm": "B", "emotions": run.env.initial_emotions}):
                run.env.reset()
        in_background(run, "start", control)
        return view(run)

    def first():
        # The scenarios need only who they are and the thought, so they're imagined while the person
        # names the feeling (and then does the pre-survey); the rest waits for the feeling.
        run.busy = "imagine"
        with tracing.step(run.id, "agent.imagine", as_type="agent",
                          input={"persona": run.env.psyche.persona, "thought": run.env.psyche.initial_thought}) as o:
            t = time.time()
            run.agent.imagine(run.env.psyche.persona, run.env.psyche.initial_thought)
            run.imagine_seconds = round(time.time() - t, 1)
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


class ControlDone(BaseModel):
    emotions: list[str] = []      # how they feel after the content page
    seconds: int | None = None    # time on the page
    opened: list[str] = []        # the toggles they opened, in order


@app.post("/api/sessions/{sid}/control")
def control_done(sid: str, body: ControlDone):
    """Arm B: the content page is done. Record it and how they feel, and close the session (the
    post-survey comes next)."""
    run = runs.get(sid)
    if not run or run.arm != "B":
        raise HTTPException(404, "No such control session.")
    if run.closed:
        raise HTTPException(409, "Already done.")
    if run.busy:
        raise HTTPException(409, "Still starting.")
    run.env.psyche.control = {"seconds": body.seconds, "opened": body.opened}
    with tracing.step(run.id, "control.page", input=run.env.psyche.control):
        pass
    run.agent.phase = "done"
    run.close(body.emotions)
    return view(run)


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


class Screen(BaseModel):
    screen: str


@app.post("/api/sessions/{sid}/screen")
def screen(sid: str, body: Screen):
    """A new screen came up (spiral, heal, a questionnaire, the look-back…): its name and the time, so
    the heart-rate recording can be read by stage. Timing only, nothing they wrote."""
    run = runs.get(sid)
    if not run:
        raise HTTPException(404, "No such session.")
    if not re.fullmatch(r"[a-z0-9_ :-]{1,40}", body.screen):
        raise HTTPException(400, "Not a screen name.")
    if len(run.timeline) < 500:
        run.timeline.append({"screen": body.screen, "at": round(time.time(), 1)})
    if run.closed and not survey_due(run):                    # past the last questionnaire nothing else saves
        run.save_soon()
    return {"ok": True}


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
    if a.phase == "seed" and card:                           # start this spiral's heal job now (or call it off)
        if body.undo and body.keep:
            a.cancel_heal(body.card)
        elif body.keep and not body.undo:
            text = body.edited or card["text"]
            kept = [{"text": a.deck[i]["text"], "action": a.deck[i].get("theory"), "emotion": a.deck[i].get("emotion")}
                    for i, k in decided.items() if k and i != body.card and i in a.deck]
            if run.privacy != "full":
                tracing.silence()                             # this request's model calls stay untraced
            meter.use(run.meter)
            a.prefetch_heal(body.card, text, kept)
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
            run.ended = run.ended or time.time()
            tracing.score_session(run.id, {"surveys": run.metrics["surveys"]})
    run.save_soon()                                           # each questionnaire is kept as soon as it's in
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
# ADMIN_TOKEN in .env: the panel and its API need ?token=<it>. Run files marked "internal": true
# (our own test sessions) are kept but not listed. Without one, only this machine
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


def mechanics_of(d):
    """A run's mechanics: what the run file recorded, else per-deck numbers rebuilt from its log
    (older runs have no usage or timing)."""
    mech = dict(d.get("mechanics") or {})
    if not mech.get("decks") and (d.get("agent") or {}).get("log"):
        mech["decks"] = metrics.decks(d["agent"]["log"])
    decks, usage = mech.get("decks") or [], mech.get("usage") or {}
    sum_ = lambda xs: sum(x for x in xs if x is not None)

    def stage(phases):
        ds = [x for x in decks if x["phase"] in phases]
        shown = sum_(x["shown"] for x in ds)
        return {"decks": len(ds), "shown": shown, "kept": sum_(x["kept"] for x in ds) if ds else None,
                "filtered": sum_(x["filtered_novelty"] + x["filtered_quality"] for x in ds)}

    def weighted(k):
        pairs = [(x[k], x["shown"]) for x in decks if x.get(k) is not None and x["shown"]]
        return round(sum(v * n for v, n in pairs) / sum(n for _, n in pairs), 3) if pairs else None
    has_usage = bool(usage)
    # calls per model (writer and Jev), recorded from 2026-11-28; refusals/fallbacks: Claude → Qwen
    models = {k.removeprefix("model:"): v for k, v in usage.items() if k.startswith("model:")}
    return {**mech, "spiral": stage({"seed", "operate"}), "heal": stage({"reappraise"}),
            "models": models or None, "writer_refusals": usage.get("writer_refusals", 0) if has_usage else None,
            "writer_fallbacks": usage.get("writer_fallbacks", 0) if has_usage else None,
            **{k: weighted(k) for k in ("legible", "colloquial", "novelty")},
            "cost": round(usage.get("writer_cost", 0) + usage.get("jev_cost", 0), 4) if has_usage else None,
            "tokens": sum(usage.get(k, 0) for k in ("writer_tokens_in", "writer_tokens_out", "jev_tokens_in", "jev_tokens_out")) if has_usage else None,
            "first_card_seconds": decks[0].get("first_card_seconds") if decks else None}


def overview(name, d):
    d = fresh(d)
    mech = mechanics_of(d)
    m, p = d.get("metrics") or {}, d.get("psyche") or {}
    sv_, f = m.get("surveys") or {}, m.get("feeling") or {}
    dc_, r2 = sv_.get("decentering") or {}, sv_.get("r2t2") or {}
    return {"file": name, "id": d.get("id"), "arm": d.get("arm", "A"), "invite": d.get("invite"), "saved_at": d.get("saved_at"), "privacy": d.get("privacy"),
            "source": d.get("source"), "persona": p.get("persona"), "thought": p.get("initial_thought"),
            "surveys": len(p.get("surveys") or []),
            "decentering_pre": dc_.get("pre"), "decentering_post": dc_.get("post"), "decentering_delta": dc_.get("delta"),
            "delta_valence": f.get("delta_valence"), "delta_arousal": f.get("delta_arousal"),
            "reflection": r2.get("reflection"), "rumination": r2.get("rumination"), "thinking": r2.get("thinking"),
            "insight": sv_.get("tsri_insight"),
            "spiral_shown": mech["spiral"]["shown"], "spiral_kept": mech["spiral"]["kept"],
            "heal_shown": mech["heal"]["shown"], "heal_kept": mech["heal"]["kept"],
            "filtered": mech["spiral"]["filtered"] + mech["heal"]["filtered"],
            "slots": mech["spiral"]["shown"] + mech["heal"]["shown"] + mech["spiral"]["filtered"] + mech["heal"]["filtered"],
            "legible": mech["legible"], "colloquial": mech["colloquial"], "novelty": mech["novelty"],
            "cost": mech["cost"], "tokens": mech["tokens"], "first_card_seconds": mech["first_card_seconds"],
            "models": mech["models"], "writer_fallbacks": mech["writer_fallbacks"], "writer_refusals": mech["writer_refusals"],
            "imagine_seconds": mech.get("imagine_seconds"), "session_seconds": mech.get("session_seconds")}


@app.get("/admin")
def admin_page(request: Request):
    admin_only(request)
    return FileResponse(HERE / "static" / "admin.html")


@app.get("/api/admin/sessions")
def admin_sessions(request: Request):
    admin_only(request)
    return [overview(f"{name}.json", d) for name, d in store.runs()
            if not d.get("internal")                          # our own test sessions: kept, not shown
            and "deleted" not in d]                           # soft deleted by invite code: kept, not shown


@app.get("/api/admin/sessions/{name}")
def admin_session(name: str, request: Request):
    admin_only(request)
    d = store.load_run(name.removesuffix(".json")) if RUN_FILE.match(name) else None
    if d is None:
        raise HTTPException(404, "No such session.")
    d = fresh(d)
    d["mechanics_view"] = mechanics_of(d)
    return d


class NewInvite(BaseModel):
    label: str = ""
    arm: str = "random"              # random | A | B


@app.get("/api/admin/invites")
def admin_invites(request: Request):
    admin_only(request)
    done = {}
    for code, arm, deleted in store.run_arms():
        if code:
            x = done.setdefault(code, {"saved": 0, "A": 0, "B": 0, "deleted": 0})
            if deleted:
                x["deleted"] += 1
            else:
                x["saved"] += 1
                x[arm or "A"] = x.get(arm or "A", 0) + 1
    return [{**inv, "saved": done.get(inv["code"], {})} for inv in store.invites()]


@app.post("/api/admin/invites")
def admin_new_invite(body: NewInvite, request: Request):
    admin_only(request)
    if body.arm not in ("random", "A", "B"):
        raise HTTPException(400, "arm is random, A or B")
    return new_code(body.label, body.arm)


class DeleteRuns(BaseModel):
    deleted: bool = True             # false: restore


@app.get("/api/admin/participants/{code}")
def admin_participant(code: str, request: Request):
    """Everything kept under one invite code outside its session: the pre-survey and the heart-rate
    recordings from the lab laptop's monitor."""
    admin_only(request)
    code = code.strip().upper()
    if not store.invite(code):
        raise HTTPException(404, "No such invite.")
    return {"code": code, "presurvey": store.presurvey(code), "heartrate": store.heartrate(code)}


@app.post("/api/admin/invites/{code}/delete-results")
def admin_delete_invite_runs(code: str, body: DeleteRuns, request: Request):
    """Soft delete (or restore) the saved sessions from one invite code."""
    admin_only(request)
    if not store.invite(code):
        raise HTTPException(404, "No such invite.")
    return {"changed": store.delete_invite_runs(code, body.deleted)}


@app.post("/api/admin/invites/{code}/toggle")
def admin_toggle_invite(code: str, request: Request):
    admin_only(request)
    inv = store.toggle_invite(code)
    if not inv:
        raise HTTPException(404, "No such invite.")
    return inv
