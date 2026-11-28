"""Per-session usage: model calls, tokens and cost, counted across the threads a session's work runs
in. A session's thread calls use(its meter); carry() copies that into every pool thread it starts,
so the writer, the rewriter and the Jev scorers all add to the same counts.

    m = meter.new(); meter.use(m); ...; meter.snapshot(m)
"""

import contextvars
import threading

_current = contextvars.ContextVar("meter", default=None)


def new():
    return {"_lock": threading.Lock()}


def use(m):
    _current.set(m)


def add(**counts):
    m = _current.get()
    if m is None:
        return
    with m["_lock"]:
        for k, v in counts.items():
            m[k] = m.get(k, 0) + (v or 0)


def snapshot(m):
    with m["_lock"]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items() if not k.startswith("_")}
