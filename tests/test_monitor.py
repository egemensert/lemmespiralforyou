"""The monitor's baseline, on made-up samples one second apart (nothing is uploaded: no invite)."""
import pytest

pytest.importorskip("bleak")
import hr  # noqa: E402
import monitor  # noqa: E402


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "HERE", tmp_path)
    s = monitor.Session("test")
    yield s
    s.close()


def feed(s, start, n, bpm, rr=None):
    for t in range(start, start + n):
        s.add(hr.Sample(t, bpm, [rr] if rr else [], "sim"))


def test_readings_without_beats_are_left_out(session):
    feed(session, 1000, 120, 95)                        # no beats yet: a made-up rate
    assert session.baseline(0)["from"] is None
    feed(session, 1120, 200, 70, 857.0)
    b = session.baseline(0)
    assert b["bpm"] == 70 and b["done"] and b["from"] >= 1115


def test_it_waits_for_enough_confirmed_readings(session):
    feed(session, 1000, 30, 70, 857.0)
    feed(session, 1030, 300, 95)                        # beats lost
    assert not session.baseline(0)["done"]
    feed(session, 1330, 60, 72, 833.0)
    b = session.baseline(0)
    assert b["done"] and b["confirmed"] == 60 and 70 <= b["bpm"] <= 72


def test_no_contact_never_sets_a_baseline(session):
    feed(session, 1000, 300, 0)
    feed(session, 1300, 300, 40, 1500.0)
    assert session.baseline(0)["bpm"] is None


def test_reset_starts_over(session):
    feed(session, 1000, 250, 70, 857.0)
    session.reset_baseline(1250)
    assert session.baseline(0)["bpm"] is None
    feed(session, 1250, 250, 80, 750.0)
    assert session.baseline(0)["bpm"] == 80
