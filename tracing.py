"""Langfuse tracing: one trace per session, one observation per step, a generation per Claude or
Jev call, and the session's metrics as scores. Off when the Langfuse keys are missing or TRACE=0
(a session with your own thoughts goes to Langfuse Cloud otherwise).

    with tracing.step(run_id, "agent.seed_spirals", as_type="agent", input=...) as obs: ...
    with tracing.generation("claude", model=..., input=...) as gen: gen.update(output=...)
    tracing.score_session(run_id, metrics)

The agent and env call Claude and Jev from thread pools, and the server runs each step in its own
thread. OpenTelemetry's context doesn't cross threads by itself, so carry(fn) wraps a function to
run inside the caller's context: nested calls land under the right step.
"""

import contextlib
import contextvars
import os

import llm  # noqa: F401  (loads .env)

ON = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")) and os.getenv("TRACE", "1") != "0"
if ON:
    from langfuse import Langfuse, is_langfuse_span, propagate_attributes

    # Only our own observations: the Anthropic SDK also emits a span per call (usage, no prompt),
    # which would count every Claude call's cost twice.
    client = Langfuse(base_url=os.getenv("LANGFUSE_BASE_URL"), should_export_span=is_langfuse_span)


# Sessions whose person didn't agree to share logs: nothing of theirs goes to Langfuse. A muted
# step marks its context, so the model calls under it (in any thread it carries to) aren't traced.
MUTED_RUNS = set()
_muted = contextvars.ContextVar("muted", default=False)


def mute(run_id):
    MUTED_RUNS.add(run_id)


def silence():
    """Mark the current context muted (for a thread that works on a muted session)."""
    _muted.set(True)


def trace_id(run_id):
    """The session's trace id, derived from its run id, so every step joins the same trace."""
    return client.create_trace_id(seed=run_id) if ON else None


@contextlib.contextmanager
def step(run_id, name, as_type="span", **kwargs):
    """A top-level observation in the session's trace."""
    if not ON or run_id in MUTED_RUNS or _muted.get():
        token = _muted.set(True) if run_id in MUTED_RUNS else None
        try:
            yield None
        finally:
            if token:
                _muted.reset(token)
        return
    with propagate_attributes(session_id=run_id, trace_name="session", tags=["week05"]):
        with client.start_as_current_observation(trace_context={"trace_id": trace_id(run_id)}, name=name,
                                                 as_type=as_type, **kwargs) as obs:
            yield obs


@contextlib.contextmanager
def generation(name, **kwargs):
    """A model call, nested under whatever observation is current (or its own trace if none)."""
    if not ON or _muted.get():
        yield None
        return
    with client.start_as_current_observation(name=name, as_type="generation", **kwargs) as gen:
        yield gen


def carry(fn):
    """fn, run in the context of the thread that wrapped it (each call in its own copy)."""
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.copy().run(fn, *args, **kwargs)


def flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flatten(v, key + ".")
        elif isinstance(v, bool):
            yield key, float(v)
        elif isinstance(v, (int, float)):
            yield key, float(v)


SCORED = ("reward.", "feeling.delta", "feeling.hidden_delta", "edits.all.", "edits.storm.rate", "edits.clearing.rate",
          "reflection.", "surveys.decentering.", "surveys.r2t2.", "surveys.tsri_insight")


def score_session(run_id, metrics):
    """The session's numeric metrics as trace scores (counts and rates; lists stay in the run file)."""
    if not ON or run_id in MUTED_RUNS:
        return
    for name, value in flatten(metrics):
        if name.startswith(SCORED):
            client.create_score(trace_id=trace_id(run_id), name=name, value=value,   # one target only:
                                data_type="NUMERIC")                                # Langfuse refuses trace + session
    client.flush()


def flush():
    if ON:
        client.flush()


def url(run_id):
    return client.get_trace_url(trace_id=trace_id(run_id)) if ON else None
