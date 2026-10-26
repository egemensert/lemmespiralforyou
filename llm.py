"""One Claude call, as in week03: server-side fallbacks re-run a declined request on another model."""

import json
import os
from pathlib import Path

import anthropic

# Load .env next to this file (KEY=value lines). Variables already set in the shell win.
ENV = Path(__file__).parent / ".env"
if ENV.exists():
    for line in ENV.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))

import tracing  # noqa: E402  (after .env is loaded)

MODEL = os.getenv("MODEL_ID", "claude-opus-5-5")
EFFORT = os.getenv("EFFORT", "low")

client = anthropic.Anthropic()


class Refused(Exception):
    pass


def llm_json(system, user, schema, max_tokens=8000):
    with tracing.generation("claude", model=MODEL, input={"system": system, "user": user},
                            model_parameters={"effort": EFFORT, "max_tokens": max_tokens}) as gen:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
        )
        if gen:
            gen.update(model=response.model, usage_details={"input": response.usage.input_tokens,
                                                            "output": response.usage.output_tokens})
        if response.stop_reason == "refusal":
            if gen:
                gen.update(level="WARNING", status_message="refused")
            raise Refused(getattr(response.stop_details, "explanation", None) or "declined")
        out = json.loads(next(b.text for b in response.content if b.type == "text"))
        if gen:
            gen.update(output=out)
        return out


def obj(props):
    """A strict JSON schema object with every property required."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR = {"type": "string"}
STRS = {"type": "array", "items": STR}
