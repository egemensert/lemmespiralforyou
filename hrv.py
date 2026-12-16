"""Heart-rate variability from RR intervals (the time between beats, in ms).

RMSSD, the root mean square of successive differences, is the standard short-window measure: it
works on a minute of beats and mostly reflects the parasympathetic ("rest") system. Under stress it
drops while heart rate rises.
"""
import math
import statistics
from collections import deque


GAP_S = 0.75          # more time than this between packets, beyond the beats received: some were missed
BURST = 3             # a packet this big isn't live: after a dropout the HW807 sends 4-5 near-identical values


def differences(packets) -> list[float]:
    """Differences (ms) between beats that really followed one another. `packets` is [(ts, [rr_ms, ...]), ...],
    about one a second. Nothing is compared across a dropout, a burst of filler, an impossible beat (outside
    300-2000 ms, i.e. 30-200 bpm) or a jump of more than 20% (a missed or doubled beat)."""
    out, prev, last_ts = [], None, None
    for ts, rr in packets:
        if not rr:
            continue
        if last_ts is None or (ts - last_ts) - sum(rr) / 1000 > GAP_S:
            prev = None
        last_ts = ts
        if len(rr) >= BURST:
            prev = None
            continue
        for x in rr:
            if not 300 <= x <= 2000:
                prev = None
                continue
            if prev is not None and abs(x - prev) <= 0.2 * prev:
                out.append(x - prev)
            prev = x
    return out


def agrees(bpm, near, within=10) -> bool:
    """Whether a heart-rate reading is backed by the beats (RR intervals, ms) received around it. Without
    beats the HW807 keeps reporting a rate, often 90-120 bpm, that drops to the 60s or 70s once they arrive."""
    rr = [x for x in near if 300 <= x <= 2000]
    return bool(rr) and abs(bpm - 60000 / statistics.median(rr)) <= within


def rmssd(packets, min_diffs=20) -> float | None:
    """RMSSD in ms, or None with fewer than `min_diffs` usable differences."""
    d = differences(packets)
    return math.sqrt(sum(x * x for x in d) / len(d)) if len(d) >= min_diffs else None


class Window:
    """The last `seconds` of packets; .rmssd() on demand."""

    def __init__(self, seconds=60):
        self.seconds = seconds
        self.packets = deque()                        # (ts, [rr_ms, ...])

    def add(self, ts: float, rr: list[float]):
        if rr:
            self.packets.append((ts, rr))
        while self.packets and self.packets[0][0] < ts - self.seconds:
            self.packets.popleft()

    def rmssd(self) -> float | None:
        return rmssd(self.packets)
