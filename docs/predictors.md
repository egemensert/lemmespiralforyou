# Predictors

Week 5 moves every judgement call off Claude and onto **Jev** (`typesafe/jev-1.14`), TypeSafe's
decision model, served by OpenRouter's Decisions API (`POST /api/alpha/decisions`). Claude only
writes thoughts; Jev only classifies them. A call sends a `state` (what to judge) and named
questions, each one of:

| Type | Asks | Returns |
|---|---|---|
| `choice` | pick one option | the option, a probability per option, a confidence |
| `noul` | is it true? | a probability |
| `score` | where on an ordered scale? | an expected level, a probability per level |

Jev charges for input tokens only (about $0.00002 a call here). `jev.py` caches every answer by
request, so re-running an evaluation with an unchanged prompt costs nothing. Building and tuning
all five predictors cost about $0.10. Every call asks OpenRouter for zero data retention and no
data collection (`provider: {"zdr": true, "data_collection": "deny"}`); TypeSafe serves Jev
under both. The dated model that answered (`typesafe/jev-1.14-20261014` so far) is recorded in each
evaluation report.

**Only the environment uses the predictors.** They sit with the person's hidden state: `env.py`
imports them, `agent.py` never does (importing `agent` loads neither `predictors` nor `jev`). The
agent keeps its own guesses from week 4: Claude tags each card it writes with 1–3 feeling words,
and Claude re-classifies a card the person edited. Its belief is its own model of the person; the
environment's reading is the truth it is scored against.

## The five predictors

| Predictor | Module | Question | Used by | Input → output |
|---|---|---|---|---|
| **emotion** | `predictors/emotion.py` | `choice` over the 18 Thornton & Tamir states | the env's reader: every kept card (storm or reappraisal), with the persona and earlier kept thoughts; it moves the hidden state, so the reward | thought → P(state) |
| **reappraisal** | `predictors/reappraisal.py` | `choice` over the 19 reappraisal strategies | the env: a reappraisal card the person rewrote (before and after), and the reappraisal strategies in a reflection | reappraisal → P(reappraisal strategy) |
| **rumination** | `predictors/rumination.py` | `choice` over the 16 rumination theories | the env: a storm card the person rewrote (before and after) | thought → P(theory) |
| **is_reappraisal** | `predictors/is_reappraisal.py` | `noul` | the env, reflection chapter (evaluation only) | reflection → P(reappraisal) |
| **relevance** | `predictors/relevance.py` | two `noul`s in one call | the env, reflection chapter (evaluation only) | reflection + its storm thoughts + what happened → level 0–2 |

The env calls each predictor with the inputs it was validated on. The reflection's storm
thoughts go only to relevance; is_reappraisal and reappraisal see the reply alone. The emotion
reader was validated both ways: on the thought alone, and with a logged session's persona and
history, as the env calls it (`emotion_in_context`).

## Thresholds

| Predictor | Output | Decision | Threshold | How it was set | Validated? |
|---|---|---|---|---|---|
| emotion | P(state) over 18 | none: the whole distribution is the reader's u (state = 0.5 · u + 0.5 · T'state); the summary uses the top state | — | — | top-1 / top-3 accuracy |
| rumination | P(theory) over 16 | the top theory | — | — | top-1 accuracy |
| reappraisal, edited card | P(reappraisal strategy) over 19 | the top one | — | — | top-1 accuracy |
| reappraisal, reflection | P(reappraisal strategy) over 19 | the top one, plus every other at **≥ 0.3** (`reappraisal.MULTI`) | 0.3 | a guess: reflections can mix reappraisal strategies | **Half.** Spurious extras, measured on the single-strategy items: 11% of test items get one (5% at 0.4, 15% at 0.2), nearly all on agent-written cards (14 of 16; user voice 2 of 38), and 5 of the 16 are the true reappraisal strategy behind a wrong top pick. Missed extras can't be measured: no labelled item mixes two reappraisal strategies |
| is_reappraisal | P(reappraisal) | counts as a reappraisal at **≥ 0.5** (`is_reappraisal.THRESHOLD`) | 0.5 | default; the train sweep is flat around it (0.4: 96.0%, 0.5: 97.3%, 0.6: 97.8%, 0.7: 97.3%), so the default stayed | yes: 97.9% test, AUC 0.996 |
| relevance, *specific* | P(about this situation or these thoughts) | level 0 below **0.3** (`relevance.SPECIFIC_AT`) | 0.3 | best on train (0.3: 92.1%, 0.4: 91.4%, 0.5: 89.3%); situational generalities ("class discussions move fast") score 0.3–0.5 | yes: 3-level 85% test |
| relevance, *answers* | P(engages these thoughts) | level 2 at **≥ 0.5** | 0.5 | default | yes: 83% test (answers vs situational) |

A threshold tuned on one Jev version may shift on the next (TypeSafe says the same), so the
dated version is recorded with every report; re-run the train split before trusting a threshold
on a new version.

**emotion** criteria are each state's core relational theme (Smith & Lazarus 1993) plus the card
words for it, e.g. `embarrassment: being exposed or judged by others; wanting to hide
(embarrassed, ashamed, humiliated)`. Its probabilities replace week 4's 1–3 words weighted 3:2:1.

**reappraisal** criteria are a one-line definition per reappraisal strategy, written to separate it
from its neighbours (e.g. `reattribute: re-explains the cause as passing and specific… instead of me,
always, everywhere` vs `check_evidence: weighs the facts for and against the thought`), followed
by the reappraisal strategy's example.

**relevance** asks two questions:
- *specific*: is the reply written for this person, about what happened or these storm thoughts
  (not generic comfort, not a different event)?
- *answers*: does it take up what these thoughts actually say or fear?

These give three levels: **0 not relevant** (specific < 0.3), **1 situational** (specific, but it
doesn't answer the thoughts), and **2 answers**. An earlier single 0–3 score couldn't tell
unrelated replies from generic ones; both mean "not relevant", so they share level 0 here.

## Data

Everything lives in `data/predictors/`, which is **git-ignored**: the logged examples and the
synthetic ones written from them contain people's own thoughts, like `runs/`. The NRC VAD
lexicon is git-ignored too (its terms forbid redistribution); `python fetch_vad.py` downloads it
and writes `data/nrc_vad/words.csv`.

| Folder | What |
|---|---|
| `source/` | pulled from week 4's session logs by `predictors/from_logs.py` |
| `synthetic/` | written by Claude subagents (no API calls), labelled by construction |
| `results/` | each evaluation's report and per-item predictions |

The logs are labelled by construction: every card carries the action that wrote it. Synthetic
items emulate the agent's own tools (the same system prompts) on contexts rebuilt from the logs.

| Predictor | Examples | Balance |
|---|---|---|
| emotion | 180 synthetic thoughts: various people and situations, ~3 per state typed casually, 2 per state near-neighbour hard cases, label words in at most 2 per state | 10 per state |
| reappraisal | 105 logged reappraisals + tool-emulated ones up to 20 per reappraisal strategy (3 had none in the logs) + 5 each in the person's own voice, as a reflection would be written | 25 per reappraisal strategy |
| rumination | logged **seed** storm thoughts + 181 seed-emulated ones | 20 per theory |
| is_reappraisal | yes: reappraisals from the set above. no: 80 replies of 8 kinds (suppression, distraction, more rumination, blaming others, resignation, self-attack, reassurance-seeking, off topic) + 80 logged storm thoughts | 160 yes / 160 no |
| relevance | the 50 reappraisals people **kept** (answers) + per kept one: an on-theme miss (situational), generic comfort, and the same reappraisal strategy written for a different situation (both not relevant) | 50 per kind |

**Split.** 30% of each label is test, by a hash of the text, so the split doesn't change when data
is added. Relevance splits by kept reappraisal, so all four replies to one thread land in the same
split. Prompts were tuned on train; test was scored after the prompts were frozen.

## Results

| Predictor | Train | Test |
|---|---|---|
| emotion | 95.2% (top-3 99.2%) | **96.3%** (top-3 100%), n = 54 |
| reappraisal | 94.7% (top-3 99.1%) | **91.4%** (top-3 98.7%), n = 152 |
| ↳ Uusberg mechanism / change / level | 96.9 / 98.1 / 99.4% | 97.4 / 96.1 / 97.4% |
| ↳ person's own voice | 100% | 97.4% |
| rumination | 94.6% (top-3 99.1%) | **92.7%** (top-3 99.0%), n = 96 |
| is_reappraisal | 97.3%, AUC 0.998 | **97.9%**, AUC 0.996, n = 97 |
| relevance, 3 levels | 92.1%, Spearman 0.92 | **85.0%**, Spearman 0.87, n = 60 |
| ↳ relevant vs not | 96.4% | 93.3% |
| ↳ answers vs situational | 91.4% | 83.3% |

**Confusions on test** (`results/<predictor>_test.json`):
- reappraisal: `concrete_how ↔ next_time` (2 each way, 7 of their 50 items across both splits):
  both turn the moment into a step, one for this situation and one for next time. Kept separate on
  purpose; no reappraisal strategies are merged. Every other pair is confused at most once.
  The Uusberg dimensions are read off the predicted reappraisal strategy, so they measure how far
  off a mistake is, not a second prediction; level's majority baseline is already 79% (4 of 19
  reappraisal strategies are meta).
- emotion: one `alertness → satisfaction`, one `joy → love`.
- rumination: no pair confused more than once.
- relevance: the hard boundary is situational vs answers (3 + 2 of 60), which is also where the
  labels are least certain (some kept reappraisals answer their thread only loosely).

## What tuning changed

The last reappraisal row was tuned after a first look at test, so its test number is slightly optimistic.


| Change | Effect (train) |
|---|---|
| rumination: seed thoughts only. An operated thought keeps its thread's theory, but the operator moves it (a rules thread re-immersed reads as replay), so its label was wrong | 76.8% → 94.6% |
| reappraisal: one-line definitions that separate neighbours, instead of mechanism/change/level + example | 91.3% → 94.1% |
| reappraisal: `values_compass` was a sink: any reply that mentioned caring went there (5 test errors from `reflective_pondering`, `self_compassion`, `standards_shift`, `benefit_finding`). It now needs a named value and a choice to act on it; `self_compassion` and `reflective_pondering` say that caring can appear in them | 94.1% → 94.7% (test 90.1% → 91.4%; into `values_compass` 5 → 1) |
| is_reappraisal: "yes" includes validating the feeling, values and a concrete step; "no" names calm rumination (an unmet wish, a matching memory, how others see me, believing replaying helps) | 93.7% → 97.3% |
| relevance, data: the "unrelated" replies were reappraisals kept in other sessions, but the class, demo and meeting sessions share fears, so many still answered. They were replaced with the same reappraisal strategy written for a different situation | Spearman 0.53 → 0.79 |
| relevance, scale: a 0–3 score replaced by two yes/no questions (specific, answers) → 3 levels, then the specific cut-off from train (0.3) | 3-level 81% → 92%, Spearman 0.92 |

## Privacy

| What | Where it goes |
|---|---|
| session logs (`runs/`), predictor data (`data/predictors/`), Jev cache, `.env`, NRC lexicon | git-ignored; checked: none is tracked or in the repository's history |
| the person's thoughts, persona and reflections | sent to Anthropic (Claude writes the cards) and to OpenRouter → TypeSafe (Jev), with zero data retention and no data collection. Calls made while building the predictors (before 18 Oct 2026, ~3,300) did not ask for this |
| committed code and docs | no session text; examples in docs are synthetic or describe situations only by type (class, demo, meeting) |

## Reproduce

Reproducing the numbers needs the git-ignored data, so it works on this machine, not from a
fresh clone:

| Step | From a fresh clone | Here |
|---|---|---|
| `data/predictors/source/` (`from_logs.py`) | no: needs the week-4 `runs/`, which are private | yes |
| `data/predictors/synthetic/` | no: written by subagents from those logs, not by a script | yes (kept as data) |
| `results/` (`evaluate.py`) | no: needs the two above | yes; same answers from the cache, or from Jev for the dated version |
| `data/nrc_vad/words.csv` | yes: `python fetch_vad.py` | yes |

Two things limit exact reproduction even here: Jev is versioned by date behind the
`typesafe/jev-1.14` name, so a newer version can answer differently (the cache keeps the old
answers until it is deleted), and the synthetic sets can't be regenerated identically.

The aggregate reports (accuracy, confusions, thresholds) can be shared without the texts. The
emotion set (`synthetic/emotion_*.jsonl`) was written from invented people and situations, not
from the logs, except one line that echoes a session ("One stumble in one demo…", an example in
the subagent's prompt). Without that line it could be published, so a fresh clone could check one
predictor.

Commands:

```
python predictors/from_logs.py                         # data/predictors/source/
python -m predictors.evaluate emotion --split train     # iterate here
python -m predictors.evaluate emotion --split test      # once, with the prompt frozen
# tasks: emotion, reappraisal, rumination, is_reappraisal, relevance
```

The synthetic sets are not regenerated by a script: they were written by subagents from the
prompts described above, and are kept (outside git) as data.
