import pytest

from hrv import Window, agrees, differences, rmssd


def live(rr, start=0.0):
    """Beats arriving as they happen, one per packet."""
    out, t = [], start
    for x in rr:
        t += x / 1000
        out.append((t, [x]))
    return out


def test_rmssd_known_series():
    assert rmssd(live([800, 810] * 15)) == pytest.approx(10.0)


def test_rmssd_needs_enough_beats():
    assert rmssd(live([800, 810] * 5)) is None


def test_nothing_is_compared_across_a_dropout():
    a, b = live([800] * 5), live([900] * 5, start=30)     # 12% apart: the jump rule alone would keep it
    assert differences(a + b) == [0] * 8


def test_the_burst_after_a_dropout_is_left_out():
    a, b = live([800] * 5), live([900] * 5, start=30)
    assert differences(a + [(30, [850, 850, 850, 850])] + b) == [0] * 8


def test_bad_beats_break_the_chain():
    assert differences(live([800, 800, 1600, 850, 850])) == [0, 0]       # a missed beat
    assert differences(live([800, 800, 200, 850, 850])) == [0, 0]        # an impossible one


def test_a_late_packet_is_not_a_dropout():
    assert differences([(0, [800]), (1, [810]), (2, []), (3, [800, 810])]) == [10, -10, 10]


def test_window_forgets_old_beats():
    w = Window(seconds=60)
    for ts, rr in live([800, 810] * 15):
        w.add(ts, rr)
    assert w.rmssd() == pytest.approx(10.0)
    w.add(100, [800])
    assert len(w.packets) == 1 and w.rmssd() is None


def test_a_reading_needs_beats_that_agree_with_it():
    assert agrees(70, [850, 860, 870])
    assert not agrees(110, [850, 860, 870])       # a made-up rate just before the beats arrive
    assert not agrees(95, [])
    assert not agrees(40, [5000, 9000])           # impossible intervals from a loose band
