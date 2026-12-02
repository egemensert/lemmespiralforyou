import pytest

from hrv import Window, clean, rmssd


def test_rmssd_known_series():
    assert rmssd([800, 810] * 15) == pytest.approx(10.0)


def test_rmssd_needs_enough_beats():
    assert rmssd([800, 810] * 5) is None


def test_clean_drops_doubled_and_impossible_beats():
    assert clean([800] * 5 + [1600] + [800] * 5 + [200]) == [800] * 10


def test_clean_follows_a_real_change():
    rising = [900] * 5 + [700] * 6        # a real jump in rate: kept after three misses
    assert clean(rising)[-3:] == [700] * 3


def test_window_forgets_old_beats():
    w = Window(seconds=60)
    w.add(0, [800, 810] * 15)
    w.add(100, [800] * 3)
    assert len(w.beats) == 3 and w.rmssd() is None
