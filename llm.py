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
    system = prose(system)
    body = {
        "model": MODEL,
        "max_tokens": max_tokens + REASONING_ROOM,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "reasoning": {"effort": EFFORT},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "out", "strict": True, "schema": schema}},
        "provider": PROVIDER,
    }
    with tracing.generation("llm", model=MODEL, input={"system": system, "user": user},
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
