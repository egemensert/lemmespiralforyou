"""Reminders from one Google calendar, read-only.

    .venv/bin/python calendar_feed.py --calendars   # sign in (once), list your calendars and their ids
    .venv/bin/python calendar_feed.py               # what's coming: each event and when its reminder fires
    .venv/bin/python calendar_feed.py --watch       # print each reminder as it fires

We can't read the macOS notification itself, so we work out when each popup reminder fires
(start − minutes) and log it when that time passes. Setup is in docs/week06_code.md: an OAuth
client file at data/google/credentials.json, and CALENDAR_ID in .env.
"""
import argparse
import asyncio
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/calendar.events.readonly",
          "https://www.googleapis.com/auth/calendar.calendarlist.readonly"]
DIR = Path(__file__).parent / "data" / "google"
CREDENTIALS, TOKEN = DIR / "credentials.json", DIR / "token.json"


@dataclass
class Reminder:
    event_id: str
    title: str
    start: datetime
    end: datetime
    minutes: int           # before the start
    fires_at: datetime
    attendees: int


def reminders(events: list[dict], defaults: list[dict]) -> list[Reminder]:
    """Popup reminders for timed events, soonest first. `defaults` are the calendar's own default
    reminders, used when an event says useDefault. All-day, cancelled and declined events are skipped."""
    out = []
    for ev in events:
        if ev.get("status") == "cancelled" or "dateTime" not in ev.get("start", {}):
            continue
        if any(a.get("self") and a.get("responseStatus") == "declined" for a in ev.get("attendees", [])):
            continue
        start = datetime.fromisoformat(ev["start"]["dateTime"])
        end = datetime.fromisoformat(ev["end"]["dateTime"])
        r = ev.get("reminders", {})
        for x in (defaults if r.get("useDefault", True) else r.get("overrides", [])):
            if x.get("method") != "popup":
                continue
            m = int(x["minutes"])
            out.append(Reminder(ev["id"], ev.get("summary", "(no title)"), start, end, m,
                                start - timedelta(minutes=m), len(ev.get("attendees", []))))
    return sorted(out, key=lambda r: r.fires_at)


def service():
    """A Calendar API client. Opens a browser to sign in the first time, then reuses token.json."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.exists() else None
    if creds and not creds.valid and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception:                             # refresh tokens expire after 7 days in Testing
            creds = None
    if not creds or not creds.valid:
        if not CREDENTIALS.exists():
            raise SystemExit(f"calendar: put the OAuth client file at {CREDENTIALS} (docs/week06_code.md, Calendar setup).")
        creds = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS), SCOPES).run_local_server(port=0)
    DIR.mkdir(parents=True, exist_ok=True)
    TOKEN.write_text(creds.to_json())
    TOKEN.chmod(0o600)
    return build("calendar", "v3", credentials=creds, cache_discovery=False)


def upcoming(svc, calendar_id, hours=24) -> list[Reminder]:
    """Reminders for events starting in the next `hours` (a reminder can fire well before its event)."""
    now = datetime.now(timezone.utc)
    events = svc.events().list(calendarId=calendar_id, timeMin=now.isoformat(),
                               timeMax=(now + timedelta(hours=hours)).isoformat(),
                               singleEvents=True, orderBy="startTime", maxResults=100).execute().get("items", [])
    defaults = svc.calendarList().get(calendarId=calendar_id).execute().get("defaultReminders", [])
    return reminders(events, defaults)


async def poll(out: asyncio.Queue, calendar_id, every=60, on_refresh=None):
    """Refresh from Google every `every` s; put each Reminder on `out` once, within ~5 s of firing.
    Reminders that fired before we started are not replayed. `on_refresh` gets each fresh list."""
    svc = await asyncio.to_thread(service)
    started, seen, pending, next_fetch = datetime.now(timezone.utc), set(), [], 0.0
    while True:
        if time.time() >= next_fetch:
            try:
                pending = await asyncio.to_thread(upcoming, svc, calendar_id)
                if on_refresh:
                    on_refresh(pending)
            except Exception as e:                    # network down, token revoked: keep the last list
                print(f"calendar: {e!r}")
            next_fetch = time.time() + every
        now = datetime.now(timezone.utc)
        for r in pending:
            key = (r.event_id, r.fires_at)
            if key not in seen and started <= r.fires_at <= now:
                seen.add(key)
                out.put_nowait(r)
        await asyncio.sleep(5)


def calendar_id():
    return os.environ.get("CALENDAR_ID") or "primary"


def clock(d: datetime) -> str:
    return d.astimezone().strftime("%a %-I:%M %p")


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--calendars", action="store_true", help="list your calendars and their ids")
    p.add_argument("--watch", action="store_true", help="print reminders as they fire")
    a = p.parse_args()
    cal = calendar_id()

    if a.calendars:
        for c in service().calendarList().list().execute().get("items", []):
            mark = "→" if c["id"] == os.environ.get("CALENDAR_ID") else " "
            print(f"{mark} {c.get('summary', ''):32} {c['id']}")
        print("\nPut the id of your lemmespiralforyou calendar in .env as CALENDAR_ID=…")
    elif a.watch:
        async def run():
            q = asyncio.Queue()
            task = asyncio.create_task(poll(q, cal))
            print(f"Watching {cal}. Ctrl-C to stop.")
            while True:
                r = await q.get()
                print(f"{time.strftime('%H:%M:%S')}  reminder: {r.title} at {clock(r.start)} ({r.minutes} min before)")
            task.cancel()
        try:
            asyncio.run(run())
        except KeyboardInterrupt:
            pass
    else:
        rs = upcoming(service(), cal)
        if cal == "primary":
            print("(No CALENDAR_ID in .env, so this is your primary calendar.)")
        for r in rs:
            print(f"{clock(r.start):18} {r.title[:34]:34} reminder {clock(r.fires_at)} ({r.minutes} min before)")
        if not rs:
            print("No popup reminders in the next 24 h. Add an event with a notification and try again.")
