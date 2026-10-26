# lemmespiralforyou: observations, belief and actions

Builds on `affect_simple.md` (emotions, data matrix, valence). It draws its actions from
`agent_spaces.md` §3.

Code:
- `emotions.py` holds the belief.
- `actions.py` holds the actions and the context every writer receives.
- `env.py` is the environment (the person's psyche).
- `agent.py` is the agent.
- `run.py` runs a session.

---

## 1. Flow

```
first thought (typed)
   │  named observation: "How are you feeling right now?"
   ▼
belief over 18 emotions ─────────────────────────────────────────────┐
   │                                                                  │
   ▼                                                                  │
STORM, stage 1  each rumination theory is an action → a sky of thoughts│
   │  person picks thoughts       → derived: each pick's 1–3 words     │
   │  "What are you feeling?"     → selected: the person's own words  │
   ▼                                                                  │
STORM, stage 2  continue the picked threads with operators ───────────┤ updated
   │  (same two observations every step)                              │ every step
   ▼                                                                  │
CLEARING        reappraisals, eligible by the valence band ───────────┘
   │  (same two observations every step)
   ▼
look back
```

---

## 2. Observations and belief

| Observation | Kind | Where it comes from | How it enters the belief |
|---|---|---|---|
| Emotion words named for the first thought | **named** (real) | Asked right after the thought is typed, before the first deck | b₀ = 0.5 · named + 0.5 · uniform. Skipped → the model's 1–3 guesses from the thought (3:2:1) stand in, and the storm asks after its first deck |
| Emotion words of each kept thought | **derived** | Tagged when the thought is written: 1–3 words, most fitting first, weighted 3:2:1. Storm thoughts: how the thought feels to think. Reappraisals: how it leaves the person if it lands (non-negative words only) | u = the average over the kept thoughts; b = 0.5 · u + 0.5 · b |
| Emotion words named later | **named** (real) | Asked once in the clearing (and once in the storm, if skipped at the start) | b = 0.8 · named + 0.2 · b. Split evenly over the words, so a mixed answer stays mixed |

**Each step** (`emotions.step`):

```
T'(a → s) = 0.8 · I + 0.2 · T_data(a → s)     # an emotion mostly stays over one app step
b = Σₐ b(a) · T'(a → s)                       # drift
b = 0.5 · u + 0.5 · b                         # if anything was kept
b = 0.8 · named + 0.2 · b                     # if the person named their emotions
```

Every update is a mixture, not a likelihood.

Evaluating how well the belief tracks the selected words comes later.

---

## 3. The context every thought-writer gets

Every action is an LLM call that writes thoughts, and every call receives the same three things
(`actions.context`):

1. **Emotion now:** top 3 states from the belief, plus the expected valence.
2. **Likely next emotions:** `predict(belief)`. Each phase sees only its own direction:
   - spiral tools (seed, operate) get "if it worsens": the top negative states;
   - reappraise gets "if it lifts": the top middle and positive states.
3. **Thought history:** every thought they picked or typed, in order, with its action and
   emotion word.

**Example:**

```
1. How they likely feel now: embarrassment 36%, fear 7%, disgust 7% (valence 0.21)
2. Where it likely goes next, if it worsens: anxiety 24%, sadness 19%, disgust 13%
   (in reappraisal instead: "..., if it lifts: love 18%, joy 16%, alertness 14%")
3. Their thoughts so far:
   1. [own, embarrassed] I said something awkward in class today
```

---

## 4. Action space

### 4.1 Storm, stage 1: rumination theories

Each theory is one action. The first sky samples them by weight, using the existing weights
and resampling. A pick adds weight to the theory that wrote the thought.

| Action | Theory | Sounds like | Source |
|---|---|---|---|
| `brooding` | Response styles theory | "Why can't I handle things like other people do?" | Nolen-Hoeksema 1991; Treynor et al. 2003 |
| `abstract_why` | Processing mode | "Why does this always happen to me?" | Watkins 2008 |
| `unmet_goal` | Goal-progress theory | "I just needed them to see I belong there." | Martin & Tesser 1996 |
| `metacognitive` | Metacognitive model (CAS) | "I need to figure out why before I can let it go." | Wells & Matthews 1994; Wells 2009 |
| `what_if` | Avoidance theory of worry | "What if everyone saw?" | Borkovec et al. 2004 |
| `contrast_avoidance` | Contrast-avoidance model | "Don't feel better yet, it'll just hurt more later." | Newman & Llera 2011 |
| `hopeless_attribution` | Hopelessness theory | "This proves I'm too much for people." | Abramson et al. 1978, 1989 |
| `rules_and_assumptions` | Beck's cognitive model | "If I say something wrong, people decide I'm not worth listening to." | Beck 1979; J. Beck 2020 |
| `mood_congruent_recall` | Mood-congruent memory | "This is exactly what happened last spring." | Bower 1981; Teasdale 1988 |
| `emotional_reasoning` | Affect-as-information | "I feel humiliated, so it must have been." | Schwarz & Clore 1983 |
| `post_event_processing` | Social anxiety model | "I keep picturing how I looked to them." | Clark & Wells 1995 |
| `inner_critic` | Self-criticism | "You idiot. You always do this." | Gilbert et al. 2004 |
| `anger_rumination` | Anger rumination | "He made me look stupid on purpose." | Sukhodolsky et al. 2001 |
| `self_immersed_replay` | Self-immersion | "I keep hearing how I said it." | Ayduk & Kross 2010 |
| `if_only` | Counterfactual thinking | "If only I hadn't said anything." | Epstude & Roese 2008 |
| `suppression` | Ironic process theory | "Just stop thinking about it." | Wegner et al. 1987 |

**Left out of the agent_spaces table:** habit-goal (a cross-session idea), impaired
disengagement (the reason for EJECT) and co-rumination (an ethics constraint). None of these
writes thoughts.

**Rule kept from before:** `rules_and_assumptions` never states a core belief ("I'm
worthless") as a cloud.

### 4.2 Storm, stage 2: operators

Once the person picks spiral thoughts, the next sky **continues those threads**:

```
action = (thread, theory of the picked thought, operator)
```

The theory keeps the voice; the operator sets the direction.

| Operator | Moves the thought… | Tends to evoke |
|---|---|---|
| `descend` | down from the situation to the rule under it | embarrassment, sadness |
| `generalize` | this event → everywhere | sadness, embarrassment |
| `stabilize` | this time → always | sadness |
| `personalize` | the situation → me as the cause | guilt, embarrassment |
| `socialize` | my view → what others must think | embarrassment, anxiety |
| `recall` | now → similar times before | sadness, guilt |
| `project` | now → what happens next | anxiety, fear |
| `intensify` | more likely, worse | anxiety, fear |
| `re_immerse` | back into the sensory scene | (deepens the current emotion) |
| `go_meta` | the thought → worry about the thinking | anxiety |

**Choosing operators** (`actions.operator_scores`): each operator's score is how likely its
emotions are *next*, from `predict(belief)`. The spiral goes where this person's emotion
already tends to go. For example, from embarrassment the data says anxiety and sadness come
next, so `project`, `intensify` and `socialize` score highest.

The "tends to evoke" column is our mapping. It uses appraisal themes (Smith & Lazarus 1993):
- uncertain future threat → anxiety;
- permanence → sadness;
- self as cause → guilt;
- being judged → embarrassment.

### 4.3 Clearing: reappraisals

Only reappraisals that have all three Uusberg et al. (2023) dimensions are kept:
- **mechanism:** decommit or commit;
- **change:** reconstrual or repurposing;
- **level:** object or meta.

**Dropped:** detached mindfulness, postponement, validation, affect labeling, breathing,
grounding and behavioral experiments. Each is missing at least one dimension.

| Action | Mechanism | Change | Level | Aims for | Source |
|---|---|---|---|---|---|
| `distanced_why` | decommit | reconstrual | object | alertness | Ayduk & Kross 2010 |
| `temporal_distancing` | decommit | reconstrual | object | hope | Bruehlman-Senecal & Ayduk 2015 |
| `spatial_distancing` | decommit | reconstrual | object | alertness | Powers & LaBar 2019 |
| `check_evidence` | decommit | reconstrual | object | alertness | Beck; McRae et al. 2012 |
| `name_the_thought` | decommit | reconstrual | meta | alertness | Masuda et al. 2004 |
| `acceptance` | decommit | repurposing | meta | satisfaction | Hayes (ACT) |
| `contrast_permission` | decommit | repurposing | meta | hope | answers Newman & Llera 2011 |
| `friend_advice` | commit | reconstrual | object | love | Grossmann & Kross 2014 |
| `decatastrophize` | commit | reconstrual | object | satisfaction | Clark & Beck 2010 |
| `reattribute` | commit | reconstrual | object | satisfaction | Abramson et al. 1978 |
| `coping_potential` | commit | reconstrual | object | pride | Lazarus; McRae et al. 2012 |
| `concrete_how` | commit | reconstrual | object | hope | Watkins et al. 2009 |
| `arousal_reappraisal` | commit | reconstrual | meta | alertness | Jamieson et al. 2012 |
| `next_time` | commit | repurposing | object | hope | Epstude & Roese 2008 |
| `self_compassion` | commit | repurposing | object | love | Neff; Raes 2010 |
| `reflective_pondering` | commit | repurposing | object | alertness | Treynor et al. 2003 |
| `standards_shift` | commit | repurposing | object | satisfaction | Shafran et al. 2002 |
| `values_compass` | commit | repurposing | object | pride | Hayes (ACT values) |
| `benefit_finding` | commit | repurposing | object | gratitude | Garland et al. 2010 |

**Eligibility by valence** (`actions.eligible`):

| Expected valence | Eligible |
|---|---|
| < .15 | decommit only (loosen the current view) |
| .15–.4 | + commit with reconstrual (adopt another view of what happened) |
| ≥ .4 (middle tier or above) | everything, including repurposing (change what you want) |

Among the eligible actions, the existing pick-based weights still choose. "Aims for" is passed
to the writer so the thought aims at a reachable, better emotion. It is our mapping, not data.

---

## 5. Environment and agent loop

**Environment (`env.Environment`)** is the person. It never imports or reads the agent.

```
obs    = env.reset()        → {"thought": initial thought, "emotions": [words named for it]}
obs    = env.step(action)   → {"picked": [thought ids], "edits": {id: text}, "emotions": [emotion words], "reward": r}
action = {"sky": [{"id", "text"}], "card": [emotion words to suggest first] | None, "stage": "storm" | "clearing"}
```

**The interface is narrow:**
- The agent's tags (theory, operator, reappraisal, emotion word) never cross into the
  environment.
- The only thing both sides share is the card vocabulary in `vocab.py`, the way a gym
  environment shares its observation space.

**The psyche (`env.Psyche`)** holds what the person gave us:
- the persona: one sentence about who they are. `run.py` asks for it with the hint
  "role, age, relationship status, gender, where they study or work". The placeholder is
  "A graduate student, 25 year old, single, male, studying at MIT Media Lab".
- the initial thought;
- the thoughts they selected;
- the emotion words they picked;
- **how they feel** (`state`): a probability over the 18 states. The agent never sees it.

**How the feeling moves.** The environment has its own reader, an LLM whose prompt lives only
in `env.py`. It reads each kept thought (in the person's words, if they edited it), given who they
are and what they have thought so far, and gives 1–3 feeling words. The words map to states, and
the state updates with the same rules as §2: drift, 0.5 · kept thoughts, 0.8 · named words.

**The score** is the state's signed distance from neutral (valence .5, arousal .5, both NRC VAD):
`score = Σ state(s) · signed(s)`, where `signed(s)` is the distance, + for positive states, − for
negative ones, 0 for awe and alertness. Anxiety (−.43) is a stronger bad feeling than contempt (−.30).

**Who responds** is the environment's dynamics:
- `SimUser` is an LLM playing the persona. It picks 0–3 clouds and 1–2 emotion words.
- `HumanUser` is you at the terminal.

**Agent state (`agent.Agent`):**
- the belief (estimated emotion);
- the predicted next emotion (one data-matrix step);
- valence;
- the thought history;
- the storm threads;
- the pick weights.

**Each step:**
1. Retrieve the action space for the phase.
2. Build the context (the three-part template in §3).
3. Act: the tool writes the sky, and each thought carries its emotion tag.
4. The person responds.
5. Observe: update the belief, then the weights and threads, and take the reward.

| Phase | Tool | What it writes | Next phase |
|---|---|---|---|
| seed | `seed_spirals` | 1 thought from each of the 16 theories (16 parallel calls) | operate, if anything was picked |
| operate | `operate_spirals` | for each thread (a picked thought and its picked successions): K = 3 continuations, each with a different operator, drawn by operator score × weight | reappraise, after 3 steps, no picks, *hopeless*, valence < .15, or the step lowered valence by less than .01 (the storm has bottomed out) |
| reappraise | `reappraise` | for each unresolved thread: K = 3 reappraisals from the eligible ones, drawn by weight | done, when every thread has a picked reappraisal (max 4 steps) |

**Reward** comes from the environment, from how the person really feels:
- storm (seed + operate): r = score before − score after;
- reappraise: r = score after − score before.

The agent's belief is its own guess, from its own tags and the words the person names; it
steers the writing and the reappraisal bands but not the reward. Rewards are logged per step and
summed per phase. The policy doesn't learn from them yet; weights still grow by picks.

**Run:**

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# put ANTHROPIC_API_KEY=sk-ant-api03-... in .env

.venv/bin/python app.py             # interactive: you pick the thoughts and name your feelings
.venv/bin/python app.py --debug     # plus the agent's belief, valence and reward each step
```

The simulated person, from the command line:

```bash
pip install -r requirements.txt     # or use week03's .venv
export ANTHROPIC_API_KEY=...
python3.12 run.py "I said something awkward in class today and I can't let it go"
python3.12 run.py --human "..."                 # you play the person
python3.12 run.py --persona "..." "..."         # skip the persona prompt
```

Sessions are saved to `runs/<timestamp>.json`, which holds the psyche, the agent state and the
per-step log.

## Look-back

**What the agent records:**
- every picked thought, with the step's top feeling and valence (`agent.picked`);
- the feeling after every step (`agent.feelings`).

At the end, `agent.summary()` builds four parts, and `lookback.py` shows them in both `app.py`
and `run.py`:
1. **Storms by feeling:** the storm thoughts the person took as theirs, grouped by emotion,
   largest group first.
2. **Patterns:** how often each rumination theory was picked, and which operators followed it.
3. **Threads:** one card per thread:
   - the pattern;
   - the starting thought and its feeling;
   - the storm path (operator and feeling at each step);
   - the reappraisal(s) that landed (strategy, mechanism / change / level);
   - the feeling at the end of the storm → after the reappraisal, with valence.
4. **Step by step:** the top feeling and valence after every step.

The summary is also saved in `runs/<timestamp>.json`.

## 5. Open items

- **Typed thoughts.** Should a typed thought get an action label, using `classify_thought`
  over theories, or only an emotion word?
- **Card fatigue.** The emotion card after *every* pick may be too often. It is skippable;
  watch how often people skip it.
- **Evaluation.** Later: how often the belief's top 4 contains the word the person selects.
