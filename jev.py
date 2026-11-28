"""Jev (TypeSafe's decision model) through OpenRouter's Decisions API. Every predictor in week 5
runs on it: the environment's emotion reader, the agent's card tags and edit re-classifier, and
the reflection judge. Claude only writes.

A call sends a state (what to judge) and named questions; each question is one of
    choice: pick one option         → {"choice", "probabilities": {option: p}, "confidence"}
    noul:   a probability of true   → {"noul": p}
    score:  a point on an ordered scale → {"score", "probabilities": {"0": p, ...}}

Answers are cached on disk by request, so re-running an evaluation with an unchanged prompt costs
nothing.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import httpx

import llm  # noqa: F401  (loads .env)
import meter
import tracing

MODEL = os.getenv("JEV_MODEL", "typesafe/jev-1.14")
URL = "https://openrouter.ai/api/alpha/decisions"
# People's own thoughts go into these calls: only providers that keep nothing and train on nothing.
PROVIDER = {"zdr": True, "data_collection": "deny"}
CACHE = Path(__file__).parent / ".jev_cache.jsonl"

_lock = threading.Lock()
_cache = None
spent = {"calls": 0, "cost": 0.0, "models": set()}   # models: the dated versions that answered


def _load():
    """The cache, read once. Under the lock: the first calls come from thread pools, and a thread
    that saw a half-read cache would call Jev again (and Jev's answers can vary between calls).
    The first answer saved for a request is the one kept."""
    global _cache
    with _lock:
        if _cache is None:
            cache = {}
            if CACHE.exists():
                for line in CACHE.read_text().splitlines():
                    key, answers = json.loads(line)
                    cache.setdefault(key, answers)
            _cache = cache
    return _cache


def decide(state, questions, cache=True):
    """The answers to `questions` about `state`, keyed by question name."""
    body = {"model": MODEL, "state": state, "questions": questions}
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()   # routing doesn't change answers
    body["provider"] = PROVIDER
    if cache and key in _load():
        with tracing.generation("jev", model=MODEL, input=state, metadata={"questions": list(questions), "cached": True}) as gen:
            if gen:
                gen.update(output=_cache[key])
        meter.add(jev_cached=1)
        return _cache[key]
    with tracing.generation("jev", model=MODEL, input=state, metadata={"questions": list(questions)}) as gen:
        answers = _call(body, key, cache)
        u = answers.get("usage", {})
        meter.add(jev_calls=1, jev_tokens_in=u.get("input_tokens"), jev_tokens_out=u.get("output_tokens"), jev_cost=u.get("cost"),
                  **{f"model:{MODEL}": 1})
        if gen:
            gen.update(output=answers["answers"], model=answers.get("model"),
                       usage_details={"input": answers["usage"]["input_tokens"], "output": answers["usage"]["output_tokens"]},
                       cost_details={"total": answers["usage"].get("cost") or 0})
        return answers["answers"]


def _call(body, key, cache):
    for attempt in range(5):
        r = httpx.post(URL, json=body, timeout=60,
                       headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        if r.status_code in (429, 500, 502, 503, 524, 529):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        break
    out = r.json()
    with _lock:
        spent["calls"] += 1
        spent["cost"] += out.get("usage", {}).get("cost") or 0
        spent["models"].add(out.get("model"))
        if cache and key not in _cache:
            _cache[key] = out["answers"]
            with CACHE.open("a") as f:
                f.write(json.dumps([key, out["answers"]]) + "\n")
    return out


def choice(text_or_state, instructions, criteria):
    """One choice question: the probability of each option."""
    a = decide(text_or_state, {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}})
    return a["q"]["probabilities"]
