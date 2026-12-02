from datetime import timedelta

from calendar_feed import reminders


def ev(id, start="2026-11-22T15:00:00-08:00", end="2026-11-22T16:00:00-08:00", **kw):
    return {"id": id, "summary": id, "start": {"dateTime": start}, "end": {"dateTime": end}, **kw}


def test_override_popup():
    (r,) = reminders([ev("talk", reminders={"useDefault": False, "overrides": [{"method": "popup", "minutes": 10}]})], [])
    assert r.title == "talk" and r.start - r.fires_at == timedelta(minutes=10)


def test_calendar_defaults_when_use_default():
    rs = reminders([ev("1:1", reminders={"useDefault": True})], [{"method": "popup", "minutes": 30}])
    assert [r.minutes for r in rs] == [30]


def test_skips_email_all_day_cancelled_declined():
    events = [
        ev("email", reminders={"useDefault": False, "overrides": [{"method": "email", "minutes": 10}]}),
        {"id": "allday", "start": {"date": "2026-11-22"}, "end": {"date": "2026-11-23"}},
        ev("cancelled", status="cancelled"),
        ev("declined", attendees=[{"self": True, "responseStatus": "declined"}]),
    ]
    assert reminders(events, [{"method": "popup", "minutes": 10}]) == []


def test_soonest_first():
    rs = reminders([ev("late", start="2026-11-22T17:00:00-08:00", end="2026-11-22T18:00:00-08:00"), ev("early")],
                   [{"method": "popup", "minutes": 10}])
    assert [r.title for r in rs] == ["early", "late"]
