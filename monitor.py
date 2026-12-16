"""Live researcher monitor: heart rate, HRV, baseline and calendar reminders, in a browser.

    .venv/bin/uvicorn monitor:app --port 8006          → http://localhost:8006
    HR_SOURCE=sim:60 .venv/bin/uvicorn monitor:app --port 8006     (no armband: a rise after 60 s)

It holds the armband's one Bluetooth connection, so stop hr.py or inputs.py first. Every session is
recorded to data/hr/<date>_<time>_<invite code>.jsonl, the same format inputs.py writes (hr.py can
replay it). This page is for researchers: it shows numbers. Participants never see it.

A participant is their invite code (made in the app's admin panel), the same id their pre-survey
and session are saved under. Each recording is also uploaded under that code (store.py: the
heartrate table, or runs/heartrate/ with STORE=files) every SYNC_S seconds and when the session ends,
so the admin panel shows it next to their answers. The start-up "test" session stays on this laptop.
"""
import asyncio
import json
import os
import re
import socket
import statistics
import subprocess
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

import calendar_feed  # noqa: E402  (after .env, so CALENDAR_ID and HR_SOURCE are set)
import hr  # noqa: E402
import hrv  # noqa: E402
import store  # noqa: E402  (the invite codes)

BASELINE_S = 180      # baseline = median heart rate over 3 minutes, from the first confirmed reading
BASELINE_N = 60       # and at least this many confirmed readings: it keeps collecting until it has them
BASELINE_RR_S = 600   # the HRV baseline keeps collecting past 3 min, up to 10, until it has enough clean beats
PULSE_MIN = 45        # below this the armband isn't reading a pulse: it sends 0, or 39–41 on a loose fit
CONFIRM_S = 5         # a reading is confirmed if it agrees with the beats received this close to it (hrv.agrees)
KEEP_S = 3600         # the page can show up to the last hour
HRV_S = 120           # HRV over 2 minutes: the armband's beat timing comes in patches
SYNC_S = 20           # upload the recording this often


class Session:
    def __init__(self, participant="test", invite=None):
        self.participant = participant
        self.invite = invite                        # the invite code; None for the start-up "test" session
        self.started = time.time()
        self.id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_{participant}"
        self.file = HERE / "data" / "hr" / f"{self.id}.jsonl"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.out = open(self.file, "a")
        self.samples = deque()                      # {ts, bpm, rmssd, rr_n}
        self.fired = []
        self.beats = []                             # every sample, for the upload: [seconds from start, bpm, rr_ms]
        self.events = []                            # reminders, check-ins, baseline resets
        self.synced, self.sync_error, self.dirty = None, None, False
        self.window = hrv.Window(HRV_S)
        self.reset_baseline(self.started)
        self.write({"kind": "session", "ts": self.started, "participant": participant, "invite": invite})

    def write(self, row):
        self.out.write(json.dumps(row) + "\n")
        self.out.flush()

    def close(self):
        self.out.close()

    def reset_baseline(self, now):
        """Start over: the baseline begins at the next confirmed reading."""
        self.baseline_from, self.baseline_rr, self.baseline_bpm = None, [], []
        self.baseline_done = self.baseline_logged = self.baseline_rmssd_logged = False
        self.pending, self.near = deque(), deque()      # samples waiting for the beats after them; recent (ts, rr_ms)

    def event(self, row):
        self.events.append(row)
        self.dirty = True

    def document(self):
        """The recording as uploaded: compact, one document per monitor session."""
        b = self.baseline(time.time())
        return {"id": self.id, "invite": self.invite, "started": self.started, "updated": time.time(),
                "baseline": {"bpm": b["bpm"], "rmssd": b["rmssd"], "from": b["from"], "until": b["until"], "done": b["done"],
                             "confirmed": b["confirmed"]},
                "beats": list(self.beats), "events": list(self.events)}

    def add(self, s: hr.Sample):
        self.window.add(s.ts, s.rr_ms)
        point = {"ts": s.ts, "bpm": s.bpm, "rmssd": self.window.rmssd(), "rr_n": len(s.rr_ms)}
        self.samples.append(point)
        while self.samples and self.samples[0]["ts"] < s.ts - KEEP_S:
            self.samples.popleft()
        self.write({"kind": "hr", **asdict(s)})
        self.beats.append([round(s.ts - self.started, 1), s.bpm, s.rr_ms])
        self.dirty = True
        self.pending.append(s)
        self.near.extend((s.ts, x) for x in s.rr_ms)
        self.settle(s.ts - CONFIRM_S)
        b = self.baseline(s.ts)
        if b["done"] and not self.baseline_logged and b["bpm"] is not None:
            self.write({"kind": "baseline", "ts": s.ts, "bpm": b["bpm"], "rmssd": b["rmssd"]})
            self.baseline_logged, self.baseline_rmssd_logged = True, b["rmssd"] is not None
        elif self.baseline_logged and not self.baseline_rmssd_logged and b["rmssd"] is not None:
            self.write({"kind": "baseline", "ts": s.ts, "bpm": b["bpm"], "rmssd": b["rmssd"]})   # HRV came later
            self.baseline_rmssd_logged = True
        return point

    def settle(self, until):
        """Take the samples up to `until` into the baseline: by then the beats around them have arrived."""
        while self.pending and self.pending[0].ts <= until:
            x = self.pending.popleft()
            while self.near and self.near[0][0] < x.ts - CONFIRM_S:
                self.near.popleft()
            ok = x.bpm >= PULSE_MIN and hrv.agrees(x.bpm, [v for ts, v in self.near if ts <= x.ts + CONFIRM_S])
            if ok and self.baseline_from is None:
                self.baseline_from = x.ts
            if self.baseline_from is None:
                continue
            age = x.ts - self.baseline_from
            if not self.baseline_done and age >= BASELINE_S and len(self.baseline_bpm) >= BASELINE_N:
                self.baseline_done = True
            if ok and not self.baseline_done:
                self.baseline_bpm.append(x.bpm)
            if x.bpm >= PULSE_MIN and age < BASELINE_RR_S and (age < BASELINE_S or hrv.rmssd(self.baseline_rr) is None):
                self.baseline_rr.append((x.ts, x.rr_ms))    # past 3 min only while HRV still lacks enough beats

    def baseline(self, now):
        start = self.baseline_from
        return {"bpm": statistics.median(self.baseline_bpm) if self.baseline_bpm else None,
                "rmssd": hrv.rmssd(self.baseline_rr), "done": self.baseline_done,
                "confirmed": len(self.baseline_bpm), "needed": BASELINE_N,
                "from": start, "until": start + BASELINE_S if start else None}

    def signal(self, now):
        """Beats with timing received in the last minute, against the beats there should have been."""
        xs = [p for p in self.samples if p["ts"] >= now - 60 and p["bpm"] >= PULSE_MIN]
        if len(xs) < 5:
            return None
        expected = statistics.mean(p["bpm"] for p in xs) * (xs[-1]["ts"] - xs[0]["ts"] + 1) / 60
        got = sum(p["rr_n"] for p in xs)
        return {"got": got, "expected": round(expected), "pct": min(100, round(100 * got / expected)) if expected else None}


session: Session | None = None
status = "starting"
calendar_state = "not connected"
upcoming: list[dict] = []
clients: set[asyncio.Queue] = set()


def broadcast(kind, data):
    msg = f"event: {kind}\ndata: {json.dumps(data)}\n\n"
    for q in list(clients):
        if q.qsize() < 500:
            q.put_nowait(msg)


def set_status(s):
    global status
    status = s
    broadcast("status", {"status": s})


def set_upcoming(reminders):
    global upcoming
    now = time.time()
    upcoming = [{"title": r.title, "fires_at": r.fires_at.timestamp(), "start": r.start.timestamp(), "minutes": r.minutes}
                for r in reminders if r.fires_at.timestamp() >= now - 60]
    broadcast("upcoming", upcoming)


def state():
    now = time.time()
    return {"participant": session.participant, "file": str(session.file.relative_to(HERE)),
            "started": session.started, "status": status, "calendar": calendar_state,
            "upcoming": upcoming, "fired": session.fired, "samples": list(session.samples),
            "baseline": session.baseline(now), "signal": session.signal(now), "sync": sync_state()}


async def take_samples(q):
    while True:
        s = await q.get()
        p = session.add(s)
        broadcast("sample", {**p, "baseline": session.baseline(s.ts), "signal": session.signal(s.ts)})


async def take_reminders(q):
    while True:
        r = await q.get()
        row = {"kind": "reminder", "ts": r.fires_at.timestamp(), "title": r.title,
               "start": r.start.isoformat(), "minutes": r.minutes}
        session.fired.append(row)
        session.write(row)
        session.event(row)
        broadcast("reminder", row)


def sync_state():
    return {"invite": session.invite, "synced": session.synced, "error": session.sync_error}


async def upload(s: Session):
    """Send the recording to the database under its invite code (none for the "test" session)."""
    if not s.invite or not s.dirty:
        return
    s.dirty = False
    try:
        await asyncio.to_thread(store.save_heartrate, s.id, s.invite, s.document())
        s.synced, s.sync_error = time.time(), None
    except Exception as e:
        s.dirty, s.sync_error = True, str(e)[:200]
        print(f"monitor: upload failed: {e!r}")
    if s is session:
        broadcast("sync", sync_state())


async def keep_uploading():
    while True:
        await asyncio.sleep(SYNC_S)
        await upload(session)


async def guarded(name, coro):
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(f"monitor: {name} stopped: {e!r}")
        if name == "calendar":
            global calendar_state
            calendar_state = f"error: {e}"
            broadcast("calendar", {"calendar": calendar_state})


@asynccontextmanager
async def lifespan(app):
    global session, calendar_state
    session = Session()
    samples, reminders = asyncio.Queue(), asyncio.Queue()
    tasks = [asyncio.create_task(guarded("hr", hr.source()(samples, on_status=set_status))),
             asyncio.create_task(take_samples(samples)),
             asyncio.create_task(take_reminders(reminders)),
             asyncio.create_task(keep_uploading())]
    if calendar_feed.TOKEN.exists() and os.environ.get("CALENDAR_ID"):
        calendar_state = "connected"
        tasks.append(asyncio.create_task(guarded(
            "calendar", calendar_feed.poll(reminders, calendar_feed.calendar_id(), on_refresh=set_upcoming))))
    yield
    for t in tasks:
        t.cancel()
    await upload(session)                               # the last few seconds
    session.close()
    if app_process and app_process.poll() is None:      # only stop the app if we started it
        app_process.terminate()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def page():
    return FileResponse(HERE / "static" / "monitor.html")


# --- the check-in: served here, because this is the process that's running during a study ---

APP_PORT = int(os.environ.get("APP_PORT", "8005"))
app_process: subprocess.Popen | None = None


def app_up() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", APP_PORT)) == 0


app_lock = asyncio.Lock()


async def start_app() -> bool:
    """Start server.py (the lemmespiralforyou experience) unless it's already running; wait until it answers."""
    async with app_lock:
        return await _start_app()


async def _start_app() -> bool:
    global app_process
    if not app_up():
        log = open(HERE / "data" / "hr" / "server.log", "a")
        app_process = subprocess.Popen([str(HERE / ".venv" / "bin" / "uvicorn"), "server:app", "--port", str(APP_PORT)],
                                       cwd=HERE, stdout=log, stderr=log)
    async with httpx.AsyncClient() as c:
        for _ in range(60):
            try:
                if (await c.get(f"http://127.0.0.1:{APP_PORT}/api/config", timeout=1)).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    return False


@app.get("/checkin/{cid}")
def checkin_page(cid: str):
    return FileResponse(HERE / "static" / "checkin.html")


class Answer(BaseModel):
    order: list[str] = []
    minutes: int | None = None
    at: str | None = None


@app.post("/api/checkins/{cid}/{what}")
async def checkin_answer(cid: str, what: str, body: Answer):
    if what not in ("open", "okay", "later", "spiral"):
        raise HTTPException(404)
    row = {"kind": "checkin", "ts": time.time(), "id": cid, "event": what, **body.model_dump(exclude_none=True)}
    session.write(row)
    session.event(row)
    session.fired.append({"ts": row["ts"], "title": f"check-in: {what}", "kind": "checkin"})
    broadcast("reminder", session.fired[-1])
    if what == "open":                       # warm the app up now, so "Spiralforme now" is instant
        asyncio.create_task(start_app())
    if what != "spiral":
        return {"ok": True}
    if not session.invite:                   # the app only opens with an invite link
        raise HTTPException(409, "Start a session with the participant's invite code first.")
    if not await start_app():
        raise HTTPException(503, "The app didn't start. See data/hr/server.log.")
    return {"url": f"http://localhost:{APP_PORT}/?invite={session.invite}"}


@app.get("/api/state")
def get_state():
    return state()


@app.get("/api/stream")
async def stream():
    q = asyncio.Queue()
    clients.add(q)

    async def events():
        try:
            yield ": hello\n\n"
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            clients.discard(q)
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class NewSession(BaseModel):
    participant: str


@app.post("/api/session")
async def new_session(body: NewSession):
    global session
    code = body.participant.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]{1,32}", code):
        raise HTTPException(400, "Enter the participant's invite code.")
    inv = await asyncio.to_thread(store.invite, code)
    if not inv:
        raise HTTPException(400, f"There's no invite code {code}. Make one in the admin panel (localhost:{APP_PORT}/admin).")
    if not inv.get("active", True):
        raise HTTPException(400, f"Invite code {code} is turned off in the admin panel.")
    await upload(session)                               # the last of the previous recording
    old, session = session, Session(code, code)
    old.close()
    broadcast("reset", state())
    return state()


@app.post("/api/baseline")
def reset_baseline():
    session.reset_baseline(time.time())
    session.write({"kind": "baseline_reset", "ts": time.time()})
    session.event({"kind": "baseline_reset", "ts": time.time()})
    broadcast("reset", state())
    return state()
