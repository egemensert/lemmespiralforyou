# lemmespiralforyou ❤︎ · week 5

Week 4 gave the agent an environment: you, with a hidden emotional state. Week 5 evaluates it.

**What's new**
- **Predictors on Jev.** Every judgement call (how a kept thought makes you feel, which pattern
  or reappraisal strategy a card uses, how good your own reappraisal is) runs on Jev, TypeSafe's
  decision model, through OpenRouter. Each was tuned on a train split and scored on a held-out
  test split. Only the environment uses them; the agent never sees them. See `docs/predictors.md`.
- **A calmer reward.** The target is pleasant and calm. Storm reward = −Δvalence − 0.5·Δarousal,
  clearing reward = +Δvalence − 0.5·Δarousal, on the hidden state. Arousal should come down in both
  stages: a spiral should deepen, not wind you up into anger or panic.
- **Your turn.** After the look-back, a new chapter shows the storms you kept, grouped by
  feeling, and asks you to write your own way of seeing each one. Then it asks how you feel now.
- **Metrics.** Each session is saved with its evaluation (`metrics.py`).
- **Six new feeling words** so both low-energy ends can be named: relaxed, peaceful, tired,
  bored, excited, curious (46 in all). Each sits under its nearest Thornton & Tamir state in
  valence–arousal space (`vocab.py`).

## Metrics

| Group | Metric | Better |
|---|---|---|
| reward | storm, clearing and total reward, from the hidden state | higher |
| feeling | Δvalence and Δarousal of the words you named, start → end (word-level NRC VAD); also the hidden state's | valence up, arousal down |
| edits | share of kept cards you rewrote, how much you changed (by words), whether the rewrite changed the pattern | lower: the agent modelled you better |
| reflection | share of your replies that are reappraisals; their relevance to the group (0 not relevant, 1 about the situation, 2 answers the thoughts); the reappraisal strategies used, how many distinct, their entropy, and the Uusberg dimensions covered | higher |

The order of feelings we aim for: pleasant and calm > pleasant and excited > unpleasant and flat >
unpleasant and wound up.

## The page

**Cards, one at a time.** Each thought is a card hinged at the bottom.
- Drag it right to keep it, or left to drop it. The buttons and ← / → do the same.
- **Edit** (E) rewrites a card in your words. The agent re-classifies it with its own model; the
  environment records both versions for the edit metrics.
- **Undo** (Z) takes back the last card.

**Feeling chips.** You pick how you feel from 46 words three times: after typing the thought,
after the first clearing deck, and at the very end. The chips are shuffled once per session.

**Look-back.** How you felt step by step, your storms by feeling, the patterns you ran on, and
every thread from start to finish.

**Your turn.** One group of storm thoughts at a time; write another way to see it, or skip. Then
the last feelings ask, and a page with where you ended up: the change in how you feel, your
reappraisals, and the session's numbers.

## Run it

```bash
cd weekly_builds/week05
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                 # ANTHROPIC_API_KEY=sk-ant-api03-...  OPENROUTER_API_KEY=sk-or-...
.venv/bin/python fetch_vad.py        # the NRC VAD lexicon (not redistributable, so not in git)
.venv/bin/uvicorn server:app --port 8005
```

Open http://localhost:8005. Every session is saved to `runs/<timestamp>.json`, with its metrics.

**Other ways to run it:**
- `.venv/bin/python app.py`: the same session in the terminal, including your turn.
- `.venv/bin/python run.py "…"`: a simulated person, for testing the agent. Simulated people
  skip the reflection chapter and the last ask until they are calibrated on real sessions.

## Privacy

Session logs (`runs/`), predictor data (`data/predictors/`), the Jev cache, `.env` and the NRC
lexicon are git-ignored. Your thoughts are sent to Anthropic (Claude writes the cards) and to
OpenRouter → TypeSafe (Jev), with zero data retention and no data collection requested.

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI server. The page is the person: it gets ids and text, and sends back what you kept, how you edited it, what you feel, and your reflections. |
| `static/index.html` | The page: start, card deck, chips, look-back, your turn, where you ended up. |
| `agent.py` | The agent: belief, the three tools, observation, re-classifying edits, the summary. Never imports the predictors. |
| `actions.py` | The 16 theories, 10 operators and 19 reappraisal strategies, and the context every tool sees. |
| `emotions.py` | The 18 states, transition data, valence and arousal, belief updates, the reward, word-level VAD. |
| `env.py` | The environment: the psyche, its predictors, the reflection chapter, and the simulated and terminal persons. |
| `metrics.py` | The session's evaluation, from the environment's records. |
| `jev.py` | The Jev client (OpenRouter Decisions API), cached, zero data retention. |
| `predictors/` | The five predictors and their evaluation (`python -m predictors.evaluate <name>`). |
| `vocab.py` | The 46 feeling words, the only thing the agent and environment share. |
| `fetch_vad.py` | Downloads the NRC VAD lexicon and writes the card words' values. |
| `data/thornton_tamir_2017/` | The transition data (CC-BY 4.0). |
| `docs/predictors.md` | The predictors: data, splits, results, thresholds, privacy, reproduction. |
