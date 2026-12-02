from datetime import datetime, timedelta, timezone

from study_ics import _fold, _text, ics, plan

T0 = datetime(2026, 11, 22, 15, 0, tzinfo=timezone.utc)


def test_reminders_pile_up_after_baseline():
    es = plan(T0, ["a", "b", "c"], baseline=10, reminder=10, gap=1)
    assert [e.fires_at - T0 for e in es] == [timedelta(minutes=m) for m in (10, 11, 12)]
    assert all(e.start - e.fires_at == timedelta(minutes=10) for e in es)


def test_ics_has_event_and_alarm():
    out = ics(plan(T0, ["Thesis talk"]), "P01")
    assert "DTSTART:20261122T152000Z" in out
    assert "BEGIN:VALARM" in out and "TRIGGER:-PT10M" in out
    assert out.endswith("END:VCALENDAR\r\n") and "\r\n" in out


def test_escaping_and_folding():
    assert _text("a, b; c\\d") == "a\\, b\; c\\\\d"
    folded = _fold("SUMMARY:" + "x" * 200)
    assert all(len(line.encode()) <= 75 for line in folded.split("\r\n"))
    assert folded.replace("\r\n ", "") == "SUMMARY:" + "x" * 200
