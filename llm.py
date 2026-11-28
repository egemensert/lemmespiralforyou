"""One LLM call (the writer), through OpenRouter's chat completions API with a strict JSON schema."""

import json
import os
import re
import time
from pathlib import Path

import httpx

# Load .env next to this file (KEY=value lines). Variables already set in the shell win.
ENV = Path(__file__).parent / ".env"
if ENV.exists():
    for line in ENV.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))

import meter  # noqa: E402
import tracing  # noqa: E402  (after .env is loaded)

MODEL = os.getenv("MODEL_ID", "qwen/qwen4-max")
EFFORT = os.getenv("EFFORT", "low")
URL = "https://openrouter.ai/api/v1/chat/completions"
# Pinned to one provider (PROVIDER=alibaba by default), no fallbacks. People's own thoughts go into
# these calls: data_collection=deny keeps them out of training. Alibaba isn't zero-data-retention on
# OpenRouter, so "zdr" can't be required while it's pinned; PROVIDER=any goes back to the old
# routing (ZDR providers that honour the schema, Novita skipped: it answers Qwen in plain text).
# Alibaba takes response_format but not strict structured outputs, so replies are checked against
# the schema here (`fits`).
_PIN = os.getenv("PROVIDER", "alibaba")
PROVIDER = ({"zdr": True, "data_collection": "deny", "require_parameters": True, "ignore": ["Novita"]} if _PIN == "any"
            else {"only": [_PIN], "allow_fallbacks": False, "data_collection": "deny"})
# Reasoning tokens count against max_tokens here (unlike Claude's effort), so they get their own room.
REASONING_ROOM = int(os.getenv("REASONING_ROOM", "4000"))

# Claude as the writer: MODEL_ID=claude-opus-5-5 (or claude-sonnet-5-5) sends the calls to the Anthropic
# API (ANTHROPIC_API_KEY) with structured JSON output. A call Claude refuses (its guardrails can decline
# a spiral about someone's dark thought) or that fails is written by the fallback model on OpenRouter
# instead, so a person never waits on an empty card; both are counted (meter: writer_refusals,
# writer_fallbacks). Opus 5.5 always thinks; WRITER_EFFORT (default low) sets how much.
CLAUDE = MODEL.startswith("claude-")
FALLBACK = os.getenv("FALLBACK_MODEL", "qwen/qwen4-max")
WRITER_EFFORT = os.getenv("WRITER_EFFORT", "low")   # not CLAUDE_EFFORT: Claude Code sets that one in its shells
# $ per million tokens: input, output, cache read, 5-minute cache write (1.25x input).
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20, 5.0), "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5)}


class AuthError(Exception):
    pass


class Refused(Exception):
    pass


LIST_ITEM = re.compile(r"(- |\d+\. )")


def prose(text):
    """Prompts are wrapped at 100 columns in the source; the model should get paragraphs. A line
    that starts a list item ("- ", "1. ") or follows a blank line starts a new line; any other line
    (indented or not) continues the one before it. Blank lines stay as paragraph breaks (runs of
    them become one)."""
    lines = []
    for line in text.strip().splitlines():
        line = line.strip()
        if line and lines and lines[-1] and not LIST_ITEM.match(line):
            lines[-1] += " " + line
        elif not line and lines and not lines[-1]:
            continue                       # an empty optional section: one paragraph break is enough
        else:
            lines.append(line)
    return "\n".join(lines)


def llm_json(system, user, schema, max_tokens=8000):
    """One writer call: JSON matching `schema`. Claude first if MODEL_ID is a Claude model (falling
    back to FALLBACK on a refusal or an error), else OpenRouter."""
    system = prose(system)
    if CLAUDE:
        try:
            return _claude_json(system, user, schema, max_tokens)
        except Exception as e:                               # refusal, bad JSON, API error: Qwen writes it
            meter.add(writer_fallbacks=1, writer_refusals=int(isinstance(e, Refused)))
            print(f"writer: {MODEL} → {FALLBACK} ({type(e).__name__}: {str(e)[:160]})")
            return _openrouter_json(system, user, schema, max_tokens, FALLBACK)
    return _openrouter_json(system, user, schema, max_tokens, MODEL)


_client = None


def _anthropic():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=3, timeout=300)    # ANTHROPIC_API_KEY from the environment
    return _client


def _claude_json(system, user, schema, max_tokens):
    """The call on the Anthropic API. The system prompt is cached (the same rules go to every tool of
    a deck); thinking is on (Opus 5.5 can't turn it off), so it gets the same extra room as Qwen's
    reasoning."""
    with tracing.generation("llm", model=MODEL, input={"system": system, "user": user},
                            model_parameters={"effort": WRITER_EFFORT, "max_tokens": max_tokens}) as gen:
        r = _anthropic().messages.create(
            model=MODEL, max_tokens=max_tokens + REASONING_ROOM,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": WRITER_EFFORT, "format": {"type": "json_schema", "schema": schema}})
        u = r.usage
        read, wrote = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        p_in, p_out, p_read, p_write = PRICES.get(MODEL, (0, 0, 0, 0))
        cost = (u.input_tokens * p_in + u.output_tokens * p_out + read * p_read + wrote * p_write) / 1e6
        meter.add(writer_calls=1, writer_tokens_in=u.input_tokens + read + wrote, writer_tokens_out=u.output_tokens,
                  writer_cost=round(cost, 6), writer_cache_read=read)
        if gen:
            gen.update(usage_details={"input": u.input_tokens + read + wrote, "output": u.output_tokens},
                       cost_details={"total": cost}, metadata={"stop_reason": r.stop_reason, "cache_read": read})
        if r.stop_reason == "refusal":
            d = getattr(r, "stop_details", None)
            if gen:
                gen.update(level="WARNING", status_message="refused")
            raise Refused(f"{getattr(d, 'category', None)}: {getattr(d, 'explanation', None)}")
        text = next((b.text for b in r.content if b.type == "text"), "")
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            out = None
        if out is None or not fits(out, schema):
            raise RuntimeError(f"{MODEL} sent no JSON matching the schema (stop_reason={r.stop_reason}): {text[:200]!r}")
        meter.add(**{f"model:{MODEL}": 1})                  # which model wrote it (admin panel)
        if gen:
            gen.update(output=out)
        return out


def _openrouter_json(system, user, schema, max_tokens, model):
    body = {
        "model": model,
        "max_tokens": max_tokens + REASONING_ROOM,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "reasoning": {"effort": EFFORT},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "out", "strict": True, "schema": schema}},
        "provider": PROVIDER,
    }
    with tracing.generation("llm", model=model, input={"system": system, "user": user},
                            model_parameters={"effort": EFFORT, "max_tokens": max_tokens}) as gen:
        for attempt in range(2):   # a reply that isn't the schema's JSON gets one more try
            response = _post(body)
            usage = response.get("usage") or {}
            meter.add(writer_calls=1, writer_tokens_in=usage.get("prompt_tokens"), writer_tokens_out=usage.get("completion_tokens"),
                      writer_cost=usage.get("cost"))
            if gen:
                gen.update(model=response.get("model"),
                           usage_details={"input": usage.get("prompt_tokens", 0), "output": usage.get("completion_tokens", 0)},
                           cost_details={"total": usage.get("cost") or 0},
                           metadata={"provider": response.get("provider"), "attempt": attempt})
            choice = response["choices"][0]
            message = choice.get("message") or {}
            if (choice.get("finish_reason") == "content_filter" or choice.get("native_finish_reason") == "refusal"
                    or message.get("refusal")):
                if gen:
                    gen.update(level="WARNING", status_message="refused")
                raise Refused(message.get("refusal") or "declined")
            try:
                out = json.loads(message.get("content") or "")
            except json.JSONDecodeError:
                out = None
            if schema.get("type") == "object" and isinstance(out, list) and len(out) == 1:
                out = out[0]                              # some providers wrap the object in a list
            if out is not None and fits(out, schema):
                break
            bad = (f"{response.get('provider')} sent no JSON matching the schema (finish_reason="
                   f"{choice.get('finish_reason')}): {(message.get('content') or '')[:200]!r}")
        else:
            raise RuntimeError(bad)
        meter.add(**{f"model:{model}": 1})
        if gen:
            gen.update(output=out)
        return out


def _post(body):
    for attempt in range(5):
        r = httpx.post(URL, json=body, timeout=300,
                       headers={"Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}"})
        if r.status_code in (429, 500, 502, 503, 524, 529):
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 401:
            raise AuthError(r.text)
        if r.status_code >= 400:
            raise RuntimeError(f"OpenRouter {r.status_code}: {r.text}")
        out = r.json()
        if "error" in out:   # errors can also arrive with a 200
            raise RuntimeError(f"OpenRouter: {out['error']}")
        return out
    r.raise_for_status()


def fits(x, schema):
    """Whether x matches the (strict, simple) schema: types, required keys, enums."""
    t = schema.get("type")
    if "enum" in schema and x not in schema["enum"]:
        return False
    if t == "object":
        props = schema.get("properties", {})
        return (isinstance(x, dict) and all(k in x for k in schema.get("required", []))
                and all(fits(x[k], s) for k, s in props.items() if k in x))
    if t == "array":
        return isinstance(x, list) and all(fits(i, schema.get("items", {})) for i in x)
    if t == "string":
        return isinstance(x, str)
    if t == "integer":
        return isinstance(x, int) and not isinstance(x, bool)
    if t == "number":
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    if t == "boolean":
        return isinstance(x, bool)
    return True


def obj(props):
    """A strict JSON schema object with every property required."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR = {"type": "string"}
STRS = {"type": "array", "items": STR}
