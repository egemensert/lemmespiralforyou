"""Heart-rate variability from RR intervals (the time between beats, in ms).

RMSSD, the root mean square of successive differences, is the standard short-window measure: it
works on a minute of beats and mostly reflects the parasympathetic ("rest") system. Under stress it
drops while heart rate rises.
"""
import math
from collections import deque


def clean(rr: list[float], jump=0.2) -> list[float]:
    """Drop impossible beats (outside 300–2000 ms, i.e. 30–200 bpm) and beats that jump more than 20%
    from the last good one (a missed or doubled beat, common on optical sensors). After three
    rejections in a row the reference resets, so a real change in rate isn't thrown away."""
    out, misses = [], 0
    for x in rr:
        if not 300 <= x <= 2000:
            continue
        if out and abs(x - out[-1]) > jump * out[-1] and misses < 3:
            misses += 1
            continue
        out.append(x)
        misses = 0
    return out


def rmssd(rr: list[float], min_beats=20) -> float | None:
    """RMSSD in ms, or None with fewer than `min_beats` beats."""
    if len(rr) < min_beats:
        return None
    d = [b - a for a, b in zip(rr, rr[1:])]
    return math.sqrt(sum(x * x for x in d) / len(d))


class Window:
    """The last `seconds` of beats; .rmssd() on demand."""

    def __init__(self, seconds=60):
        self.seconds = seconds
        self.beats = deque()                          # (ts, rr_ms)

    def add(self, ts: float, rr: list[float]):
        for x in rr:
            self.beats.append((ts, x))
        while self.beats and self.beats[0][0] < ts - self.seconds:
            self.beats.popleft()

    def rmssd(self) -> float | None:
        return rmssd(clean([x for _, x in self.beats]))
