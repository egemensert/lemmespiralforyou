"""One LLM call (the writer), through OpenRouter's chat completions API with a strict JSON schema."""

import json
import os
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

import tracing  # noqa: E402  (after .env is loaded)

MODEL = os.getenv("MODEL_ID", "qwen/qwen3.8-2.4t-a95b")
EFFORT = os.getenv("EFFORT", "low")
URL = "https://openrouter.ai/api/v1/chat/completions"
# People's own thoughts go into these calls: only providers that keep nothing and train on nothing.
# require_parameters: only providers that honour the JSON schema and the effort. Novita claims
# structured outputs for Qwen but answers in plain text, so it's skipped.
PROVIDER = {"zdr": True, "data_collection": "deny", "require_parameters": True, "ignore": ["Novita"]}
# Reasoning tokens count against max_tokens here (unlike Claude's effort), so they get their own room.
REASONING_ROOM = int(os.getenv("REASONING_ROOM", "4000"))


class AuthError(Exception):
    pass


class Refused(Exception):
    pass


def llm_json(system, user, schema, max_tokens=8000):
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
                break
            except json.JSONDecodeError:
                bad = (f"{response.get('provider')} sent no JSON (finish_reason={choice.get('finish_reason')}): "
                       f"{(message.get('content') or '')[:200]!r}")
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


def obj(props):
    """A strict JSON schema object with every property required."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR = {"type": "string"}
STRS = {"type": "array", "items": STR}
