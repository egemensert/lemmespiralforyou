"""A study session's calendar, as a .ics file to import into the lemmespiralforyou calendar.

    .venv/bin/python study_ics.py K7MQ2P --event "Thesis talk" --event "Paper draft due" --event "1:1 with advisor"
    .venv/bin/python study_ics.py K7MQ2P --start 15:00 --baseline 10 --event "Thesis talk"

The session starts at --start (default: the next 5 minutes). The first --baseline minutes are quiet,
so the armband can set a resting baseline. Then the reminders pile up: the first fires at
start + baseline and each next one --gap minutes later, all with the same lead (--reminder, default
10 min), so the events start one after another in the order given. Each event carries a popup
reminder (VALARM).

Writes studies/<date>_<participant>.ics (git-ignored: it holds a participant's dreaded events).
"""
import argparse
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "studies"
DEFAULT_EVENTS = ["Thesis talk", "Paper draft due", "1:1 with advisor"]


@dataclass
class Planned:
    title: str
    start: datetime
    end: datetime
    reminder_min: int

    @property
    def fires_at(self):
        return self.start - timedelta(minutes=self.reminder_min)


def plan(start: datetime, titles: list[str], baseline=10, reminder=10, gap=1, duration=30) -> list[Planned]:
    """Reminder i fires at start + baseline + i·gap; its event begins `reminder` minutes later."""
    out = []
    for i, title in enumerate(titles):
        fires = start + timedelta(minutes=baseline + i * gap)
        begin = fires + timedelta(minutes=reminder)
        out.append(Planned(title, begin, begin + timedelta(minutes=duration), reminder))
    return out


def _text(s: str) -> str:
    """RFC 5545 TEXT escaping."""
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    """Fold lines longer than 75 octets (RFC 5545 §3.1)."""
    raw, parts = line.encode(), []
    while len(raw) > 75:
        cut = 75 if not parts else 74
        while cut and (raw[cut] & 0xC0) == 0x80:      # don't split a UTF-8 character
            cut -= 1
        parts.append(raw[:cut].decode())
        raw = raw[cut:]
    parts.append(raw.decode())
    return "\r\n ".join(parts)


def _utc(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ics(events: list[Planned], participant: str) -> str:
    now = _utc(datetime.now(timezone.utc))
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//lemmespiralforyou//study//EN",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH"]
    for e in events:
        lines += ["BEGIN:VEVENT",
                  f"UID:{uuid.uuid4()}@lemmespiralforyou",
                  f"DTSTAMP:{now}",
                  f"DTSTART:{_utc(e.start)}",
                  f"DTEND:{_utc(e.end)}",
                  f"SUMMARY:{_text(e.title)}",
                  f"DESCRIPTION:{_text(f'lemmespiralforyou study {participant}')}",
                  "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_text(e.title)}",
                  f"TRIGGER:-PT{e.reminder_min}M", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(x) for x in lines) + "\r\n"


def parse_start(s: str | None) -> datetime:
    """now | +30 (minutes from now) | 15:00 or 3:00pm (today) | 2026-11-23T15:00. Default: the next 5 minutes."""
    now = datetime.now().astimezone().replace(second=0, microsecond=0)
    if not s or s == "now":
        return now + timedelta(minutes=5 - now.minute % 5)
    if s.startswith("+"):
        return now + timedelta(minutes=int(s[1:]))
    m = re.fullmatch(r"(\d{1,2}):(\d{2})\s*([ap]m)?", s.strip().lower())
    if m:
        h, mi, ampm = int(m[1]), int(m[2]), m[3]
        if ampm == "pm" and h < 12:
            h += 12
        if ampm == "am" and h == 12:
            h = 0
        return now.replace(hour=h, minute=mi)
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.astimezone()


def clock(d: datetime) -> str:
    return d.astimezone().strftime("%-I:%M %p")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("participant", help="the participant's invite code, e.g. K7MQ2P (no names)")
    p.add_argument("--event", action="append", dest="events", help="an event title; repeat, in order (default: three examples)")
    p.add_argument("--start", help="session start: now | +30 | 15:00 | 3:00pm | ISO (default: next 5 min)")
    p.add_argument("--baseline", type=int, default=10, help="quiet minutes before the first reminder (default 10)")
    p.add_argument("--reminder", type=int, default=10, help="minutes each reminder fires before its event (default 10)")
    p.add_argument("--gap", type=int, default=1, help="minutes between reminders (default 1)")
    p.add_argument("--duration", type=int, default=30, help="event length in minutes (default 30)")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", a.participant):
        raise SystemExit("Use the participant's invite code: letters, digits, - and _ only.")

    start = parse_start(a.start)
    events = plan(start, a.events or DEFAULT_EVENTS, a.baseline, a.reminder, a.gap, a.duration)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{start:%Y-%m-%d_%H%M}_{a.participant}.ics"
    path.write_text(ics(events, a.participant), newline="")

    print(f"{path.relative_to(HERE)}\n")
    print(f"  {clock(start):>8}  session starts, quiet baseline")
    for e in events:
        print(f"  {clock(e.fires_at):>8}  reminder: {e.title} (at {clock(e.start)})")
    if start < datetime.now().astimezone():
        print("\n  Note: the start is in the past.")
