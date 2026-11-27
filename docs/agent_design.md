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
first thought (typed) + who they are
   │  named observation: "How are you feeling right now?"
   ▼
IMAGINE         scenarios of their life, per rumination pattern ──▶ scenario log
   │                                         (every later tool builds on it; keeps and drops update it)
   ▼
belief over 18 emotions ─────────────────────────────────────────────┐
   │                                                                  │
   ▼                                                                  │
STORM, stage 1  each rumination theory is an action → a deck of cards  │
   │  person picks thoughts       → derived: each pick's 1–3 words     │
   │  "What are you feeling?"     → selected: the person's own words  │
   ▼                                                                  │
STORM, stage 2  (off: OPERATE_STEPS = 0) continue the picked spirals with operators ───────────┤ updated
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

Every action is an LLM call that writes thoughts, and every call receives the same five things
(`actions.context`):

1. **Who they are:** the persona sentence the person gave (role, age, relationship status,
   gender, where they study or work), so thoughts fit their life and not just the first thought.
2. **Emotion now:** top 3 states from the belief, plus the expected valence.
3. **Likely next emotions:** `predict(belief)`. Each phase sees only its own direction:
   - spiral tools (seed, operate) get "if it worsens": the top negative states;
   - reappraise gets "if it lifts": the top middle and positive states.
4. **Thought history:** every thought they picked or typed, in order, with its action and
   emotion word.
5. **Scenario log:** what the imagination tool pictured about their life (§3.1), strongest first,
   each with what the person has done with thoughts built on it.

**Example:**

```
1. Who they are: A graduate student, 30 year old, single, male, studying at MIT Media Lab
2. How they likely feel now: embarrassment 36%, fear 7%, disgust 7% (valence 0.21)
3. Where it likely goes next, if it worsens: anxiety 24%, sadness 19%, disgust 13%
   (in reappraisal instead: "..., if it lifts: love 18%, joy 16%, alertness 14%")
4. Their thoughts so far:
   1. [own, embarrassed] I said something awkward in class today
5. What we imagine about their life (scenario log, strongest first):
   - s4 In the seminar room, a classmate had stumbled over a question to the professor,
     paused, laughed at himself, and moved on within four seconds. ... (kept 1, dropped 0)
   - s37 He is angry at a seminar leader who ... (kept 0, dropped 1)
   - ...
```

### 3.1 Imagination and the scenario log

**The imagination tool** (`Agent.imagine`) runs once, before the first deck. It sees who they are,
their first thought and how it feels, and for each of the 16 rumination patterns answers that
pattern's questions (`actions.IMAGINE`; e.g. brooding: who are the "other people", and what do
they do that the person cannot?) with 2 scenarios per question: about 50 in all, in one call
with every pattern's questions numbered across all of them (Q1..Q26), so answers can differ
across patterns as much as within one. One call takes ≈43 s for 52 scenarios (16 parallel calls,
one per pattern, took ≈20 s). A scenario is personal imagery about their self-image and how they
think others see them, concrete enough to picture, people named by role.

**Details almost anyone would recognize** (`agent.SAFE_DETAIL`, given to the imagination tool; the
writers are told to take their details only from the scenarios and add none of their own). A wrong detail makes a thought someone else's, so imagery comes from what people did
(paused, looked away, moved on, went quiet), what was or wasn't said, the silence, and how it felt
in the body. Props (a pen, a laptop), exact times and counts, places they didn't mention, clothing,
weather and invented events or messages are left out: "the professor paused," not "the professor's
pen stopped." On the example, this took prop, time and place words from most scenarios to 1 in 54,
and 0 in 16 seed thoughts. Scenarios are guesses about
their life; the person's swipes test them.

**Every writer builds on the log** (`agent.IMAGERY`). Each thought lists the 1–2 scenario ids it
grows out of (`scenarios`, checked against the log), names the one thing in them the person would
see or hear (`image`), and is that image, spoken, with the pattern's move still on it (the critic
attacks, a verdict turns it into proof, a what-if runs forward). Writers lean on scenarios that
were kept and stay away from ones that keep getting dropped. The writers don't see which pattern a
scenario was imagined for, so any pattern can build on any scenario (the log on disk keeps it).
The log is listed strongest first (kept minus dropped) with ties shuffled, and every parallel call
gets its own shuffle, so the calls don't all reach for the scenarios at the top. Reappraisals come out of the same scenarios, seen more accurately
or more kindly, and one that repeats something they already thought is dropped. The prompt's worked
example comes from a different life (a nurse) so its details don't leak in. Thoughts are at most 30
words.

**The seed deck spreads out over the log; operate stays on what was kept** (`Agent.deal`,
`agent.EXPLORE`, `Agent.kept_scenarios`). The seed deck is for finding which parts of their life
the spiral runs on, so each of its parallel calls is dealt its own fresh scenarios: the least-used
ones, 3 per call, no scenario in two hands. Each seed card builds on at least one of them. On the
example, the seed deck went from 20 distinct scenarios over 16 cards (one scenario on 4 cards) to
25 (none on more than one). Operate then builds only on scenarios the person has kept (at least one
keep): the writers see only those in item 5, and the schema allows only their ids. With nothing kept
yet, operate sees the whole log. On the example, 3 kept cards left 6 of 52 scenarios, and all 9
continuations built on those 6. The clearing sees the whole log and answers its spiral.

**Usage is tracked per card.** Each scenario keeps the cards it was used on (`cards`: card id, step,
phase), and the writers see the count ("on 2 cards"); among equally strong scenarios, the
less-used come first. Each step's log entry has `scenario_use`: cards, distinct scenarios, new
ones, and how many cards used their dealt scenarios. The imagination file has `coverage`: how many
scenarios the storm and the whole session have used.

**Grounded in their moment** (`agent.GROUNDED`, in both spiraling tools). The person has just
shared their thought, so every person and place in a card has to make sense from what they told
us: the situation in their first thought (said in class: the class, a classmate, the professor)
and the thoughts they kept. Anyone new is introduced by who they are to the person, never as a bare
"he", "the two of them" or "his office"; someone from the scenarios outside that situation (an
advisor, a labmate) comes in only as "my advisor", and only when the thought is about them.

**Implicit, in plain words** (`agent.IMPLICIT` in both spiraling tools, `agent.PLAIN_HELP` in
reappraise, and the rewriter). A card is a thought, not a description of one: the pattern shapes
how it moves but is never named, its logic is never spelled out ("which means", "the rule came
back", "so it must"), and nothing reads like therapy ("verdict", "scanning", "bracing", "nervous
system", "I notice"). Each pattern's example is shown to the writer as "its logic, spelled out",
with explicit/implicit pairs ("I still feel sick about it, which means it really was that bad" →
"It was that bad. Everyone heard it."). The writers no longer see theory names, authors or years
(operator citations like "(Beck)" are stripped too); the examples themselves are unchanged, since
the rumination predictor is scored on them. Implicit doesn't mean hidden: a pattern's own form is the thought (a why-pattern asks "Why is it
always me?"), and every card has to read plainly on the first read; a first version of the rule
bent cards out of shape ("I don't know why it's always this that happens"). Reappraisals sound like
a good friend talking, or their own calmer voice: no talk about parts of the self or watching
yourself ("part of you was watching from the outside", "you caught yourself"), no therapy metaphors
("script", "make space", "sit with it", "I'm having the thought that"), with therapy/plain pairs in
the prompt. Each strategy's example is shown as "its idea, in therapy terms (say it plainly)". The
rewriter checks reappraisals for the same thing (`agent.REWRITE_HELP`), and spiral cards for
labels and spelled-out logic (`agent.REWRITE_SPIRAL`). On the example: 0 of 18 reappraisals had
therapy talk; `name_the_thought` still opened with "I'm having the thought that" in 1 of 6. On the example, label or logic words went from several per deck to none in 34 cards (bar
"noticed" in its everyday sense).

**The rewriter** (`Agent.rewrite`, every card, after the tool). Each card is distilled to what the
person told us (who they are, their first thought, the thoughts they kept), one call per card in
parallel: it changes only what doesn't fit (a person they'd have to guess, a place outside their
situation, their own word for the situation) and keeps the image, wording, length and what the card
does (pattern and operator, or reappraisal strategy). The tool's version stays as `draft`. A first
version that was told to make cards "plainer and shorter" flattened them into summaries ("Why can't
I just say the right thing?"); now about 3 in 16 seed cards change. It adds ≈15 s to every step.

**Cards stream** (`Agent.act(on_cards=...)`, `server.Run.act`, the page's `mergeCards`). Each of a
tool's parallel calls rewrites its own cards and hands them over as soon as they're ready, so the
page shows the first cards while the rest are written. The deck's size is known before its cards are written
(`Agent.expected`: one per pattern in the seed deck, K per open spiral after), so the counter
("1/16"), the pills and the card stack are drawn at full size from the start and cards fill their
slots as they arrive; a slot not yet written shows "Next thought is forming…" if the person reaches
it. If a call fails or a reappraisal is dropped as a repeat, the deck shrinks to what arrived once
it's complete. The step is sent (and accepted by
the server) only once every card is in and decided; a skip waits for the rest too. The cards come
in the order they arrive, not shuffled (a pattern that's quick to write isn't a likely one). On the
example: the seed deck's first card came ≈20 s before its last; the operate deck's first spiral was
swipeable at 24 s, the whole deck at 56 s.

**Swipes update the log** (`Agent.log_scenarios`). A swipe right adds a keep to every scenario the
thought cited, a swipe left a drop (edited keeps are counted, and the use is logged in the person's
words). The page sends both lists; cards left undecided by a skip count for neither. A simulated
person decides every card. Each scenario keeps `shown`, `kept`, `dropped`, `edited` and its `uses`.

**The imagination file.** The log is written to `runs/imagination/<session>.json` whenever it
changes (after imagining, after each deck, after each step), and saved with the agent in the run file.


---

## 4. Action space

### 4.1 Storm, stage 1: rumination theories

Each theory is one action. The first deck samples them by weight, using the existing weights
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

Once the person picks spiral thoughts, the next deck **continues those spirals**:

```
action = (spiral, theory of the picked thought, operator)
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

**Eligibility: decommit only** (`actions.eligible`). The clearing offers the 7 decommit strategies
(loosen the hold of the current view) at every valence. It used to open commit strategies by
valence band (reconstrual from .15, repurposing from .4), but in practice the belief sat at .26–.35
at the clearing, so the six commit-repurposing strategies were never offered. The commit strategies
stay in the table (and in the predictors) but aren't offered.

Each open spiral gets K = 3 strategies per deck, drawn by the pick-based weights; with 3 spirals
the first deck has 9 cards, and a spiral closes once one of its reappraisals is kept.

**Keep healing?** After each clearing deck, if the clearing isn't over (an open spiral is left and
fewer than `REAPPRAISE_STEPS` decks were written), the person is asked whether to keep healing.
Yes writes the next deck; no ends the session and goes to the look-back (`POST
/api/sessions/{id}/continue`, `{go}`; in `app.py`, a yes/no prompt). The server writes nothing
until they answer. A simulated person (`run.py`) always goes on. "Aims for" is passed
to the writer so the thought aims at a reachable, better emotion. It is our mapping, not data.

---

## 5. Environment and agent loop

**State logging** (`run.log_state`, `Environment.snapshot`, `Agent.snapshot`). After every step
(and once as `state.start`, before the first deck) the `agent.observe` span in Langfuse gets, as
its output:
- `env`: the person's hidden feeling (top 3 states), valence, arousal and score, the words they
  named this step and all session, how many thoughts they've kept;
- `agent`: its belief and belief valence, open spirals, pick counts for rumination patterns,
  operators and reappraisal strategies, and the scenario log's coverage and per-scenario hits
  (cards, kept, dropped);
- the step's reward and the running reward totals.

The numbers are also span scores (`env.valence`, `env.arousal`, `agent.belief_valence`,
`reward.storm_total`, `reward.reappraise_total`, `scenarios.storm_share`), and the snapshot is kept
in the step's entry in the run file (`agent.log[i].snapshot`).

**Every swipe, as it happens** (`POST /api/sessions/{id}/swipe`, `person.swipe` spans). The page
reports each swipe and undo the moment it happens, not just the deck at the end. Each span has:
the swipe (card id, keep/drop/undo, its place in the deck, how long it was on top in ms, the
person's edit if they rewrote it); the card as the agent sees it (text and draft, pattern,
operator or strategy, emotion tag, scenarios, spiral); the deck so far (decided and kept with
undos applied, how many cards have arrived, the deck's size); and the environment and agent
snapshots. The person's hidden state moves only when the deck is answered, so within a deck the
environment is marked `as_of: "last deck"`. Swipes are also kept in the run file
(`psyche.swipes`). The terminal app and the simulated person answer a deck at once, so they log
per deck only.

**Environment (`env.Environment`)** is the person. It never imports or reads the agent.

```
obs    = env.reset()        → {"thought": initial thought, "emotions": [words named for it]}
obs    = env.step(action)   → {"picked": [thought ids], "edits": {id: text}, "emotions": [emotion words], "reward": r}
action = {"deck": [{"id", "text"}], "card": [emotion words to suggest first] | None, "stage": "storm" | "clearing"}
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
- the storm spirals;
- the pick weights.

**Each step:**
0. Once, before the first step: imagine (§3.1).
1. Retrieve the action space for the phase.
2. Build the context (the five-part template in §3).
3. Act: the tool writes the deck, and each thought carries its emotion tag.
4. The person responds.
5. Observe: update the belief, then the weights and spirals, and take the reward.

| Phase | Tool | What it writes | Next phase |
|---|---|---|---|
| seed | `seed_spirals` | 1 thought from each of the 16 theories (16 parallel calls) | operate, if anything was picked |
| operate | `operate_spirals` | for each spiral (a picked thought and its picked successions): K = 3 continuations, each with a different operator, drawn by operator score × weight | reappraise, after 3 steps, no picks, *hopeless*, valence < .15, or the step lowered valence by less than .01 (the storm has bottomed out) |
| reappraise | `reappraise` | for each unresolved spiral: K = 3 reappraisals from the eligible ones, drawn by weight | done, when every spiral has a picked reappraisal (max 4 steps) |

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

**"Your turn" is off by default** (`YOUR_TURN=1` in `.env` turns it on). The chapter where the
person writes their own way through each group of storm thoughts is skipped: the page hides its
stage label and intro step, the look-back goes straight to the last "And how are you feeling
now?", `/reflect` is refused, and the terminal app skips the chapter. The last feeling question is
asked either way (the feeling-change metrics depend on it). `run.py --reflect` still runs the
chapter for a simulated person.

**Ending mid-deck.** "End session" while a deck is still being written ends the session as soon as
that work is done (the page shows "Wrapping up…"); it used to be refused.

**Surveys, before and after** (web page only; `surveys.py`). Imagining starts at BEGIN (it needs only
the thought and the background, so it runs without the feeling line), while the person names the
feeling (`POST /feeling`) and then does the pre-survey; the first deck follows once the feeling is
in. With Qwen4 Max the first card is ready about 47s after BEGIN. The pre-survey: SES (education,
parents' education, occupation, household income, MacArthur ladder; each with "Prefer not to say")
then the 11 EQ decentering items. The post-survey comes after the last "how do you feel?": the EQ
decentering items again, then R2T2 (9 items, 1–5) and TSRI insight (3 items, 1–7). One item at a
time; ratings sit in a row on a laptop and stack on a phone. `GET /api/sessions/{id}` says which
instrument is due (`survey_due`); `POST /survey` takes one whole instrument. Each is traced as
`survey.<pre|post>.<instrument>`; the survey scores are sent to Langfuse once the post-survey is
complete (`surveys.decentering.*`, `surveys.r2t2.*`, `surveys.tsri_insight`). The questionnaires
have a neutral grey palette of their own, distinct from the storm and clearing skies.

**What the agent records:**
- every picked thought, with the step's top feeling and valence (`agent.picked`);
- the feeling after every step (`agent.feelings`).

At the end, `agent.summary()` builds four parts, and `lookback.py` shows them in both `app.py`
and `run.py`:
1. **Storms by feeling:** the storm thoughts the person took as theirs, grouped by emotion,
   largest group first.
2. **Patterns:** how often each rumination theory was picked, and which operators followed it.
3. **Spirals:** one card per spiral:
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
