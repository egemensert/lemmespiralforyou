# lemmespiralforyou as a POMDP: the user as the environment

Design notes for the next build. The goal is to define the **action**, **state** and
**observation** spaces of the agent, treating the person as the environment, and to ground each
piece in the emotion-regulation and rumination literature.

Sources read: Kitson, Slovák & Antle (CHI '24), the "Supporting Cognitive Reappraisal With
Digital Technology" scoping review in this folder, and the week03 build in
`../agents2026-egemen/weekly_builds/week03` (`patterns.py`, `agent.py`, README).

---

## 0. The short version

- **The problem is a POMDP.** We never see how the person feels. We see what they pick among
  the clouds we offer, what they type, and when they act (picks, EJECT, leaving a storm for
  later). The agent has to keep a *belief* over the person's hidden state and act on that belief.
- **The two phases have different objectives.**
  - *Spiral phase:* an **active-learning** problem. Pick the clouds that tell us the most about
    *how this person spirals*, without pushing their distress past a ceiling.
  - *Clearing phase:* a **control** problem. Move the person's state toward a realistic landing
    (calmer, less belief in the storm, more meta-awareness, one concrete next step). The
    landing is not "happy".
- **Table 4 mixes two taxonomies.** Use it as two layers, not as one flat list:
  - **Gross's ER families** (identification, situation selection and modification, attentional
    deployment, cognitive change, response modulation) answer *which kind of regulation*.
  - **Uusberg's CR tactics** (commit vs. decommit, reconstrual vs. repurposing, object vs. meta)
    are three dimensions *within* cognitive change, so one reappraisal is a point in a
    2 × 2 × 2 space.
- **Affect can't jump.** Model it in layers:
  - a fast **appraisal** layer that thoughts edit directly;
  - a slow **core-affect** layer (valence, arousal, control) that follows the appraisals with
    inertia, gets pulled back toward a home base, and is rate-limited per step, with
    worsening allowed to be faster than recovery;
  - a **process** layer (rumination momentum, capacity, meta-awareness) that changes how fast
    the other two move.
  - High arousal *gates* which actions are even possible.

---

## 1. What the Kitson et al. review gives us

**The CR process has three steps (§2.2):**
1. **Identify** the appraisal and the feeling ("what am I thinking?").
2. **Generate** an alternative ("another way to think about this?").
3. **Apply** it and monitor ("how do I feel now?").

Our phases map onto this: the storm is *identification* (the person recognizes their own
thoughts among the offered ones), the clearing is *generation*, and look-back and transfer are
*application*.

**There are 11 challenges, split into two groups.** Each has an implication for us:

| Challenge | What it means for lemmespiralforyou |
|---|---|
| Interoception (§2.3.1) | We don't sense the body. Add an optional affect-grid or SUDS tap, or a breathing action. |
| Labeling a thought (§2.3.2) | This is what the storm does. Recognition is easier than generation. |
| High emotionality (§2.3.3) | De-escalate *before* reappraising. Gate CR on arousal (§4.3). |
| Point of view (§2.3.4) | Distancing comes in four kinds: spatial, temporal, objective, hypothetical (Powers & LaBar, 2019). We cover two today. |
| Few affordances (§2.3.5) | The clouds are offered affordances. This is the challenge we already address best. |
| Reappraisal failure (§2.3.6) | Reappraisal fails most often when it comes "late in the unfolding". Track uptake failure and fall back to gentler actions. |
| Motivation, tailoring, transfer (§2.4) | Adaptive weights give us tailoring. Transfer needs an "apply" action, i.e. one step to take in the world. |

**Gap called out in §4.1.1:** *"no interventions have used AI to track how people reappraise in
the moment and provide personalized and in-the-moment support."* An explicit user-state model
is exactly that contribution, which is a good framing for the final project.

**Table 3 (mechanisms of change):** self-reflection, perspective taking and positive affective
language were the most common. 40% of the studies didn't specify a mechanism. Naming the
mechanism behind each of our actions is cheap rigor.

---

## 2. Reading Table 4 correctly

Table 4 has two blocks. They come from different frameworks.

**CR tactics, from Uusberg, Ford, Uusberg & Gross (2023), *Reappraising reappraisal: an
expanded view*.** These are three independent dimensions:

| Dimension | Pole A | Pole B |
|---|---|---|
| **Mechanism** | *Decommitment*: loosen your hold on the current construal or goal ("maybe it isn't what I think") | *Commitment*: adopt a specific alternative ("she was probably just tired") |
| **What changes** | *Reconstrual*: change the representation of what *is* (the situation) | *Repurposing*: change the goal the situation is evaluated against (what you *want*) |
| **Level** | *Object-level*: about the world (the class, the comment, the friend) | *Meta-level*: about your own mental states ("this anxiety means I care"; "I can have this thought and still act") |

**ER families, from Gross's process model** (Gross 1998, 2015): identification/labelling,
situation selection, situation modification, attentional deployment, cognitive change (= CR),
and response modulation. Table 4's "CR-only" row counts studies that used nothing outside
cognitive change.

So a **CR action** is
`(mechanism ∈ {decommit, commit}) × (target ∈ {reconstrual, repurposing}) × (level ∈ {object, meta})`
plus a **concrete tactic** that says *how*. Candidate tactics include McRae, Ciesielski & Gross
(2012): reality challenge, change future consequences, agency, distancing, finding a silver
lining, acceptance, and technical-analytic problem solving. The non-CR ER families sit beside
cognitive change as sibling actions.

The review notes (§3.3.3) that commit vs. decommit was easy to code in apps, but reconstrual vs.
repurposing was hard. Making that dimension explicit in our tool metadata is itself a small
contribution.

---

## 3. Action space

```
A = A_spiral ∪ A_regulate ∪ A_probe ∪ A_control
```

Every action is realized as a *batch of offered clouds* (or one prompt). The person is never told
which action produced which cloud. That is the existing "unlabeled sky" principle.

### 3.1 Spiral actions, in depth

The 10 existing spiral tools are **mechanisms of perseveration**: *how* a thought keeps going.
Below is the theory behind them, what is missing, and a second axis that would make spiraling
structured instead of only stylistic.

#### 3.1.1 The theories

| Theory | Core claim | What it means for an action |
|---|---|---|
| **Response Styles Theory** (Nolen-Hoeksema 1991; Treynor, Gonzalez & Nolen-Hoeksema 2003) | Rumination is passively and repetitively focusing on your distress and its causes. *Brooding* (moody comparison) is the toxic part; *reflective pondering* is milder. | `brooding` is in the spiral set and `reflective_pondering` in the healthy set. This matches the evidence. |
| **Processing mode** (Watkins 2008) | Repetitive thought is harmful when it is *abstract-evaluative* and helpful when it is *concrete-experiential*. | Construal level is a dial on every spiral action. |
| **Goal-progress theory** (Martin & Tesser 1996) | Rumination is triggered by an unresolved goal discrepancy and stops when the goal is met or abandoned. | The spiral's *engine* is the unmet goal ("be liked", "be competent"), and repurposing in the clearing attacks that engine directly. |
| **Habit-goal framework** (Watkins & Nolen-Hoeksema 2014) | Rumination becomes a habit triggered by context cues. | Over sessions, *triggers* are part of the state. |
| **Metacognitive model / CAS** (Wells & Matthews 1994; Wells 2009) | The cognitive-attentional syndrome is worry/rumination + threat monitoring + unhelpful coping (suppression, avoidance), all driven by positive and negative metacognitive beliefs. | Already in the set: `threat_monitoring`, `thinking_will_fix_it`, `i_cant_stop`, `suppression`. |
| **Avoidance theory of worry** (Borkovec, Alcaine & Behar 2004) | Worry is verbal and abstract and dampens bodily arousal in the short term. | `what_if_chain`. It also explains why worry raises *arousal* less than imagery replay does. |
| **Contrast-avoidance model** (Newman & Llera 2011) | Worriers stay negative on purpose to avoid a sharp negative *shift* later. | **Missing.** Thoughts like "Don't get your hopes up". This also explains *resistance to reappraisal*, so it matters for the clearing. |
| **Hopelessness / attribution theory** (Abramson, Seligman & Teasdale 1978; Abramson, Metalsky & Alloy 1989) | Explaining a bad event as **internal, stable and global** predicts depression. | Gives three clean operators for escalating a spiral (see 3.1.2). |
| **Beck's cognitive model** (Beck 1979; J. Beck 2020) | Thoughts sit in layers: automatic thoughts → intermediate beliefs (rules, assumptions) → core beliefs (helpless/incompetent, unlovable, worthless). The *downward arrow* moves down the layers. | **Depth** is a structural axis. The storm's "belief underneath" (`group_storms`) is already an informal step down. |
| **Mood-congruent memory** (Bower 1981); **differential activation** (Teasdale 1988) | Low mood primes negative memories and reactivates old thinking patterns. | **Missing.** Recall of past episodes ("Just like in 8th grade…") spreads the spiral across time. |
| **Affect-as-information** (Schwarz & Clore 1983) | We read our feelings as evidence about the world. | **Missing as a mechanism.** Emotional reasoning ("I feel stupid, so I was") exists only as a Burns tag. |
| **Impaired disengagement** (Koster et al. 2011) | Ruminators struggle to *disengage* attention from negative self-relevant material. | Justifies the EJECT button and making disengagement the key observed act. |
| **Post-event processing** (Clark & Wells 1995) | After a social event, socially anxious people replay it from an *observer* view of a negative self-image. | Our flagship scenario ("said something awkward in class") is exactly this. Mind-reading becomes a mechanism, not only a content tag. |
| **Self-criticism** (Gilbert et al. 2004) | Inadequate-self vs. hated-self forms of self-attack. | Partly covered by `brooding` and `overgeneral_self_inference`. A harsh inner-critic voice is missing. |
| **Anger rumination** (Sukhodolsky, Golub & Cromwell 2001; Denson 2013) | Other-focused rumination: revenge, perceived injustice. | **Gap.** All 10 tools are self-focused, so other-blame spirals (anger) can't be expressed. |
| **Co-rumination** (Rose 2002) | Talking a problem over excessively *with someone else* raises internalizing symptoms. | **Ethics note:** an agent that "spirals with you" *is* a co-ruminator. Keep the spiral short, bounded and followed by the clearing (§6). |

#### 3.1.2 Two axes: mechanism × operator

The current tools fix the *voice* (mechanism). The orchestrator's `build_on` picks the spiral.
What's missing is an explicit **operator**: the direction the spiral is pushed.

```
a_spiral = (mechanism m, operator o, spiral τ, step size δ, construal κ, perspective π)
```

**Operators.** Each one escalates along a dimension from the theories above:

| Operator | Moves the thought… | Example from "I said something awkward in class" |
|---|---|---|
| `descend` | down Beck's layers: situation → rule → core belief | "…because I never know how to act around people" |
| `generalize` | specific → global (Abramson) | "I'm like this in every class, every group" |
| `stabilize` | temporary → permanent (Abramson) | "It's always going to be like this" |
| `personalize` | external → internal cause (Abramson) | "It's not the topic, it's me" |
| `socialize` | own view → imagined others' views (Clark & Wells) | "They're all thinking I'm weird" |
| `recall` | now → similar past episodes (Bower) | "Just like the presentation last spring" |
| `project` | now → future threat (Borkovec) | "Next class everyone will remember" |
| `intensify` | raises probability or severity (catastrophizing) | "This might actually cost me the grade" |
| `re-immerse` | abstract → sensory, first-person replay (Ayduk & Kross) | "I can still hear the silence after I said it" |
| `go-meta` | thought → thought about thinking (Wells) | "Why can't I stop replaying this?" |

**Mechanisms.** Keep the 10. Candidates to add, each filling a gap above:

| New mechanism | Sounds like | Source |
|---|---|---|
| `contrast_avoidance` | "Don't feel better yet, it'll just hurt more later." | Newman & Llera 2011 |
| `emotional_reasoning` | "I feel humiliated, so it must have been humiliating." | Schwarz & Clore 1983 (Burns) |
| `post_event_processing` | "I keep picturing how I looked to them." | Clark & Wells 1995 |
| `mood_congruent_recall` | "This is exactly what happened last time." | Bower 1981; Teasdale 1988 |
| `other_blame_rumination` | "He made me look stupid on purpose." | Sukhodolsky et al. 2001 |
| `inner_critic` | "You idiot. You always do this." | Gilbert et al. 2004 |

**Constraints on a spiral action:**
- **Step size δ.** A cloud should sit only *slightly* ahead of the person's current state. If it
  is too far ahead, nobody picks it, which wastes a step. It also over-escalates. An offered
  cloud that is never picked tells us its distance was too large (see §5.3).
- **Distress ceiling.** If estimated distress goes above a cap (e.g., SUDS > 7/10, or valence
  below a floor), stop escalating. Switch to `recall`/`go-meta` at the same level, or end
  the storm.
- **Depth cap.** `descend` should not *state* a core belief ("I'm worthless") as a cloud.
  Show it as the storm's belief only in the clearing, where it is immediately surrounded by
  answers.

**What the spiral phase optimizes.** Information about the person's profile: which mechanisms,
which operators, which core-belief domain (helpless / unlovable / worthless), and which unmet goal.
The current stopping rule (total-variation change < 0.1) approximates "the posterior has
settled". Choosing actions by **expected information gain**, or by **Thompson sampling** from
the posterior, is the principled version (§5.3).

### 3.2 Regulation (clearing) actions

These are organized as Table 4 should be read: Gross families first, then CR as a point in
Uusberg's 2 × 2 × 2 space.

#### 3.2.1 Existing healthy tools, mapped

| Tool | Gross family | Mechanism | What changes | Level | Notes |
|---|---|---|---|---|---|
| `concrete_how` | cognitive change (+ situation modification) | commit | reconstrual | object | McRae's *technical-analytic problem solving*. Watkins concreteness. |
| `distanced_why` | cognitive change | decommit | reconstrual | object | Objective distancing (Powers & LaBar). |
| `temporal_distancing` | cognitive change | decommit | reconstrual | object | Temporal distancing (Bruehlman-Senecal & Ayduk 2015). |
| `next_time_counterfactual` | cognitive change | commit | **repurposing** | object | Goal moves from "undo the past" to "do better next time". |
| `name_the_thought` | identification + cognitive change | decommit | reconstrual | **meta** | Defusion: a thought appraised *as a thought*. Affect labeling (Lieberman et al. 2007). |
| `detached_mindfulness` | attentional deployment | decommit | — | meta | Wells. Not strictly CR. |
| `postponement` | attentional deployment | — | — | — | Schedules the worry. Not CR. |
| `self_compassion` | cognitive change | commit | repurposing (judge → care) | object/meta | Neff. Common humanity is a reconstrual. |
| `reflective_pondering` | cognitive change | commit | repurposing | object | Weakest evidence. |
| `check_evidence` | cognitive change | decommit → commit | reconstrual | object | McRae's *reality challenge*. CBT thought record. |

**What this shows:** most of the set is decommitting, object-level reconstrual. Repurposing and
meta-level reappraisal are thin, and the non-cognitive families (response modulation, situation
modification) are missing.

#### 3.2.2 Actions to add

| Action | Family | Uusberg cell | Sounds like | Source |
|---|---|---|---|---|
| `validate` | (de-escalation, before ER) | — | "Of course this stings. It mattered to you." | DBT validation (Linehan); review §2.3.3 |
| `affect_label` | identification | meta / decommit | "This is embarrassment, maybe a 6." | Lieberman et al. 2007; Torre & Lieberman 2018 |
| `paced_breathing` | response modulation | — | A 60-second slow-exhale prompt in the UI | Slow breathing reviews (Zaccaro et al. 2018); cyclic sighing (Balban et al. 2023) |
| `grounding` | attentional deployment | — | "Feel your feet on the floor." | Review §2.3.3 |
| `spatial_distancing` | cognitive change | decommit / reconstrual / object | "Zoom out: you, one of 30 people, one hour of one day." | Powers & LaBar 2019 |
| `friend_advice` | cognitive change | commit / reconstrual / object | "What would you tell a friend who said this?" | Solomon's paradox (Grossmann & Kross 2014); the most common technique in the manuals (review §2.3.4) |
| `decatastrophize` | cognitive change | commit / reconstrual / object | Worst case, best case, most likely case | Beck; Clark & Beck 2010 |
| `reattribute` | cognitive change | commit / reconstrual / object | Inverts internal/stable/global: "one moment, in one class, on one tired day" | Abramson et al. 1978. The direct antidote to `personalize`, `stabilize` and `generalize`. |
| `arousal_reappraisal` | cognitive change | commit / reconstrual / **meta** | "The racing heart is your body getting ready, not failing." | Jamieson, Nock & Mendes 2012; Brooks 2014 |
| `acceptance` | cognitive change | decommit / **repurposing** / **meta** | "You don't have to stop feeling this to get on with the evening." | ACT (Hayes). Drops the goal of *not feeling*. |
| `standards_shift` | cognitive change | commit / **repurposing** / object | "The goal in class is to learn out loud, not to sound polished." | Perfectionism CBT (Shafran et al.) |
| `values_compass` | cognitive change | commit / repurposing / object | "You spoke up because participation matters to you." | ACT values |
| `coping_potential` | cognitive change | commit / reconstrual (control) / object | "You've recovered from worse moments than this." | Lazarus's secondary appraisal; McRae's *agency* |
| `benefit_finding` | cognitive change | commit / repurposing / object | "Now you know which topic you want to prep." | Positive reappraisal; upward spirals (Garland et al. 2010) |
| `behavioral_experiment` | situation modification | — | "Ask one classmate how it came across." | Bennett-Levy et al. 2004. The *transfer* action (review §2.4.5). |
| `contrast_permission` | cognitive change | decommit / repurposing / meta | "Feeling a bit better now won't make a setback worse." | Answers `contrast_avoidance` |

#### 3.2.3 Preconditions: which actions are allowed when

This is the core clinical rule we turn into a policy constraint. **When intensity is high,
reappraisal loses effectiveness and people prefer disengagement such as distraction.** See
emotion-regulation choice (Sheppes, Scheibe, Suri & Gross 2011; Sheppes et al. 2014) and the
review's high-emotionality and window-of-tolerance findings (§2.3.3).

| Estimated state | Actions allowed |
|---|---|
| **High arousal** (SUDS ≥ 7, or a ≥ a_hi) | `validate`, `paced_breathing`, `grounding`, `affect_label`, `postponement`, `detached_mindfulness` |
| **Moderate** | the above + **decommitment** CR (distancing, `name_the_thought`, doubt-mode `check_evidence`) |
| **Low–moderate** | + **commitment** reconstrual (`reattribute`, `decatastrophize`, `friend_advice`, `coping_potential`) |
| **Low, belief loosened** | + **repurposing** (`standards_shift`, `values_compass`, `acceptance`, `benefit_finding`) and transfer (`behavioral_experiment`, `concrete_how`) |

- **Why decommit before commit:** loosening a belief needs no alternative to be accepted, so it
  is cheaper in the moment. This is a design hypothesis consistent with Uusberg et al. (2023),
  not an established result.
- **Why repurposing comes last:** benefit finding offered while someone is still hurting reads
  as invalidating. This is the classic "silver lining too early" failure, i.e., reappraisal
  failure (review §2.3.6).

**Believability constraint (the existing mini/mid/strong ladder):** Wood, Perunovic & Lee (2009)
found that strong positive self-statements *backfired* for people with low self-esteem. Offer
reappraisals within a believable distance of the person's current belief. The `TEMPS` ladder
(`agent.py:44`) already does this. The state model below lets the agent *choose* the rung
instead of always offering all three.

### 3.3 Probe actions (measurement is an action)

Asking costs attention. Asking also changes the state: labeling affect lowers it (Lieberman et
al. 2007). So probes are actions with a cost.

| Probe | Measures |
|---|---|
| `ask_suds` | 0–10 distress tap (Wolpe's SUDS) |
| `ask_affect_grid` | One tap on a 9×9 valence × arousal grid (Russell, Weiss & Mendelsohn 1989); or the SAM pictograms (Bradley & Lang 1994) |
| `ask_belief` | "How much do you believe this right now?" 0–100%, on the storm's belief. Thought-record convention (J. Beck). |
| `ask_emotion_word` | Pick a word from 6–8 options. Granularity is a skill in its own right. |

Policy: probe at phase boundaries (start, EJECT, end of the clearing) plus only when the belief
is uncertain. These sparse anchors calibrate the model.

### 3.4 Control actions

`continue`, `end_storm`, `present_storm(g)` (choose which cluster to work on), `pause`, `stop_safety`.

---

## 4. Modeling affective state

### 4.1 What the literature says about how feelings move

| Fact | Evidence | How we model it |
|---|---|---|
| Feelings have a **home base** and get pulled back to it | DynAffect (Kuppens, Oravecz & Tuerlinckx 2010): home base, variability, attractor strength; formalized as an Ornstein–Uhlenbeck process (Oravecz, Tuerlinckx & Vandekerckhove 2011) | Mean reversion toward a per-person baseline |
| Feelings have **inertia**, which is higher in depression | Kuppens, Allen & Sheeber 2010 (emotional inertia) | Autoregressive coefficient φ close to 1; slower for vulnerable users |
| Emotions move to **nearby** emotions | Thornton & Tamir 2017 (PNAS): transitions are predictable from similarity, mainly valence; replicated on ~2M reports | Transition prior decays with distance in affect space. No sad → elated in one step. |
| **Sadness lasts longest.** Rumination and event importance prolong emotions. | Verduyn & Lavrijsen 2015; Verduyn et al. 2009 | Rumination momentum slows recovery |
| **Negative affect and rumination feed each other** in daily life | Moberly & Watkins 2008 (ESM) | A coupled loop between r (rumination) and v (valence) |
| **Bad is stronger than good.** Negative shifts are faster and stickier. | Baumeister et al. 2001 | Asymmetric rate limits: δ_down > δ_up |
| **Reappraisal lasts. Distraction relieves now but the feeling returns.** | Thiruchselvam et al. 2011; Kross & Ayduk 2008 | Attentional actions have a decaying effect; CR actions change appraisals, which persist |
| **High intensity blocks reappraisal** | Sheppes et al. 2011, 2014; window of tolerance (Siegel 1999; review §2.3.3) | Arousal gates CR uptake (§3.2.3) |
| **Size of effects:** cognitive change has the largest effects; distraction small positive (d ≈ .27); concentrating on feelings negative (d ≈ −.26); response modulation small | Webb, Miles & Sheeran 2012 (check against the original) | Priors on per-family effect size |
| **Emotions follow from appraisals** | Smith & Ellsworth 1985; Smith & Lazarus 1993 (core relational themes); Scherer's CPM | A layer between thoughts and feelings |
| **Strong positive reappraisals can backfire** | Wood, Perunovic & Lee 2009 | Uptake probability decreases with distance |

### 4.2 Proposed model: three layers on two timescales

```
               thoughts offered / picked / typed
                            │  (fast: one step)
                            ▼
  ┌──────────────── APPRAISAL LAYER  p_t ─────────────────┐
  │ relevance · congruence · accountability (self/other/  │
  │ circumstance) · certainty · coping potential ·        │
  │ future expectancy · self-ideal fit · norm fit         │
  │ + belief strength b_k for each storm (0–100)          │
  └───────────────┬───────────────────────────────────────┘
                  │ emotion templates (Smith & Lazarus)
                  ▼
     discrete emotion mix e_t: shame, embarrassment, anxiety, sadness,
     guilt, anger | relief, calm, hope, self-compassion…
                  │ target affect x*(p_t)
                  ▼  (slow: lag, inertia, rate limits)
  ┌──────────────── CORE AFFECT  x_t = (v, a, d) ─────────┐
  │ valence −1..1 · arousal 0..1 · dominance/control 0..1 │
  └───────────────────────────────────────────────────────┘
                  ▲ modulates speed
  ┌──────────────── PROCESS LAYER ────────────────────────┐
  │ rumination momentum r · capacity/window ω ·           │
  │ meta-awareness m · fatigue · alliance/trust           │
  └───────────────────────────────────────────────────────┘
```

**Appraisal update.** Fast, and edited by thoughts the person takes up:

```
p_{t+1} = p_t + Σ_{i ∈ picked} α · uptake_i · (p_i − p_t)
b_{k,t+1} = b_{k,t} − β · uptake · strength(a)          (clearing; bounded below by a floor)
b_{k,t+1} = b_{k,t} + β' · spiral_uptake                (storm)
```

`p_i` is the appraisal profile of cloud *i*. The LLM tags each cloud with it; for example
"they're all judging me" sets accountability = other, certainty = high, self-ideal fit = low.

**Uptake.** The probability that an offered reappraisal actually lands:

```
uptake = σ( β0
           − β1 · distance(p_i, p_t)         # too far → unbelievable (Wood et al. 2009)
           − β2 · max(0, a_t − a_tol(ω_t))  # too aroused → can't reappraise (Sheppes)
           + β3 · fit(i, active storm)       # answers the pattern that built the storm
           + β4 · m_t                       # meta-awareness helps
           − β5 · contrast_avoidance_t )
```

Being *picked* is evidence of uptake, but not the same thing (§5.3).

**Emotion layer.** A soft-max over appraisal templates. For example:
- *Shame* = self-accountable + low self-ideal fit + global.
- *Embarrassment* = minor norm violation + public + temporary.
- *Anxiety* = uncertain future threat + low coping.
- *Sadness* = loss + low future expectancy.
- *Anger* = other-accountable + goal-incongruent + high control.

Each emotion has a nominal (v, a, d), which gives the target `x*(p_t)`.

**Core affect.** Discretized Ornstein–Uhlenbeck with inputs:

```
x_{t+1} = x_t
        + κ  · (h − x_t)                 # pull back toward home base (small within a session)
        + λ_t · (x*(p_t) − x_t)          # feeling follows appraisal, with lag
        + u_t                            # direct effects of non-cognitive actions
        + ε_t                            # noise

λ_t  = λ0 · (1 − r_t) · (1 − inertia)    # rumination and inertia slow following
Δv  clipped to [−δ_down, +δ_up],  δ_down > δ_up
Δv⁺ additionally × (1 − max(0, a_t − a_tol))   # arousal must come down before valence goes up
```

- `u_t` covers effects that skip appraisal. `paced_breathing` lowers arousal directly.
  `grounding` and `postponement` give relief that decays: `u` keeps a half-life of a few steps
  and then rebounds (Thiruchselvam et al. 2011).
- **"Can't go from sad to super happy"** comes out of three pieces together: the rate limit,
  the lag λ, and the arousal gate. The emotion-transition prior adds a fourth: transitions are
  likely only between neighbors (Thornton & Tamir 2017).
- The **realistic landing** for one session is relief, calm, mild hope or self-compassion,
  roughly v ∈ [0, 0.4] at lowered arousal. This is also clinically right: CBT aims for a
  *balanced* thought, not a positive one.

**Process layer:**

```
r_{t+1} = ρ·r_t + η·(spiral picks) − ζ·(EJECT, detach/defusion uptake) + χ·max(0, −v_t)
           # the last term is the NA → rumination loop (Moberly & Watkins 2008)
ω_{t+1}  = window of tolerance; shrinks with sustained high arousal, recovers when calm
m_{t+1}  = m_t + gains from naming, reveal-patterns, EJECT; decays slowly
```

**Discretization option (easier to debug).** Keep core affect on Russell's **9 × 9 affect grid**.
Allow at most ±1 cell per step toward positive and ±2 toward negative. The same grid is the
self-report probe, so model and measurement share units.

### 4.3 Per-person parameters

| Parameter | Meaning | Prior |
|---|---|---|
| h | home base | From the opening affect-grid tap |
| κ | attractor strength | Small (~0.05 per step within a session) |
| inertia | affective inertia | Moderate. Raise it if the person types many brooding thoughts. |
| δ_up, δ_down | rate limits | ~1 and ~2 grid cells per step |
| a_tol | arousal tolerance | Calibrated from where uptake starts to fail |
| β1 | sensitivity to distance | Higher for self-critical profiles (Wood et al. 2009) |
| mechanism mix | spiral style | Dirichlet. The current `weights` are exactly Dirichlet(1) pseudo-counts. |

Fit these online, with a particle filter or simple Bayesian updates. Cross-session priors come
from the person's history.

---

## 5. State and observation spaces

### 5.1 Hidden state

```
s_t = (
  affect:     x_t = (v, a, d)                     # core affect
              e_t ∈ Δ(emotions)                   # discrete mix
  appraisal:  p_t ∈ [0,1]^8                       # Smith & Ellsworth / Scherer dims
  cognition:  G_t                                 # thought graph: active storms k with
                                                  #   belief b_k, mechanism, operator path,
                                                  #   Beck depth (AT / rule / core), domain
              core_domain ∈ Δ{helpless, unlovable, worthless}
              unmet_goal (text + embedding)       # Martin & Tesser
  process:    r_t (rumination momentum), ω_t (window), m_t (meta-awareness),
              fatigue_t, alliance_t
  profile:    θ_spiral ∈ Δ(mechanisms × operators),  θ_heal ∈ Δ(regulation actions)
              inertia, a_tol, β1, contrast_avoidance       # slow, carried across sessions
  context:    room = {known, assumed, plausible}  # read_the_room already builds this
              phase, step
)
```

The observable context (room, phase, step, the history of offers and picks) is part of the
*information state*. Everything else is latent.

### 5.2 Observation space

The core observation is still the thoughts the person supplies or selects, but it has more
structure than "picked ids":

```
o_t = (
  offered:   A_t   = {c_1..c_K}, each with features φ(c)      # known, it's our action
  selected:  S_t ⊆ A_t        # recognition evidence
  rejected:  A_t \ S_t        # also evidence (currently unused)
  typed:     y_t (optional)   # generation evidence: stronger, and richer
  events:    EJECT | leave-for-later(g) | finish | none
  timing:    latency to first pick, picks per step, hover/dwell on a cloud
  probes:    SUDS | affect-grid cell | belief % | emotion word   (sparse, when asked)
  reflection edits: what the person changed in their journal entry (end of session)
)
```

**Thought features φ(·).** One LLM call tags every cloud and every typed text. This extends
`distill_thoughts` and `classify_thought`:

| Feature | Values |
|---|---|
| mechanism | 10 + new spiral, or healthy tool |
| operator | descend / generalize / stabilize / personalize / socialize / recall / project / intensify / re-immerse / go-meta |
| Burns distortion | Already tagged |
| attribution | internal–external, stable–unstable, global–specific |
| construal | abstract ↔ concrete (Watkins) |
| perspective | immersed ↔ distanced. Pronoun "I"/"you"/name (Kross et al. 2014) |
| temporal focus | past / present / future |
| appraisal profile p_i | 8 dims |
| implied emotion | Plus valence and arousal (`energy` already approximates arousal × negativity) |
| Beck depth | AT / rule / core, and core domain |
| linguistic markers (typed text) | First-person singular rate, absolutist words ("always", "never"; Al-Mosaiwi & Johnstone 2018), negative-emotion words (Pennebaker's LIWC tradition) |

### 5.3 Observation (emission) model

**Picks as a noisy measurement.** Treat each cloud as a Bernoulli choice. Multi-select means
the choices are independent, not one softmax:

```
P(pick c | s) = σ( w_fit · sim(φ(c), s)              # does it match current appraisal/affect
                 + w_style · log θ_spiral[m(c), o(c)] # habitual style
                 − w_dist · overshoot(c, s)           # too extreme for where they are
                 + position/size bias + ε )
```

- A cloud that stays unpicked counts *against* its mechanism and operator, and against the
  current-state hypotheses it implies. Today only picks update `weights` (`agent.py:170`).
- The current count update is a Dirichlet posterior mean. Two ways to make it principled:
  - add fractional evidence from rejections;
  - allocate the sky by **Thompson sampling**, which naturally keeps rare patterns in view
    the way "every tool keeps its starting weight" does now.
- **Typed text** is the strongest evidence. It is generated, not recognized, so it gets a
  higher likelihood weight. This matches what `classify_thought` already does.

**The ambiguity to design around.** "Sounds like me" (trait, style) is not "how I feel right
now" (state). Picks mostly measure *style*. To measure *state*:
- add the sparse probes at boundaries; and/or
- use the instruction itself: the storm prompt asks "which feel true *right now*?", and the
  look-back asks "which sound like you in general?".

Without that split, state and profile get confounded.

**Event likelihoods:**
- EJECT is strong evidence of meta-awareness and/or distress over the ceiling. Treat it as an
  observation of both, then disambiguate with one probe.
- Leaving a storm for later suggests low uptake *or* high belief in that storm.
- Long latency with no picks suggests the offers missed (overshoot) or the person is
  disengaged.

---

## 6. Rewards, constraints and safety

**Storm.** Maximize information gain on (θ_spiral, core_domain, unmet_goal), subject to:
- estimated SUDS ≤ cap;
- valence ≥ floor;
- step count ≤ 10.

Stop when the posterior entropy change < ε (the current TVD rule).

**Clearing.** Per step:

```
r_t = w1·(−Δ b_storm) + w2·Δv + w3·(−Δa when a > a_tol) + w4·Δm
      − w5·(offers not taken up) − w6·(repurposing offered while a > a_tol)
```

At the end, add a bonus for a committed concrete next step (transfer). Every resolved storm is
the existing success signal.

**Hard constraints.** These are not tunable:
- **Crisis screen.** If typed text indicates self-harm or suicidal ideation, stop the spiral
  immediately and show crisis resources. Never generate spiral content in that direction.
  Use a classifier or rules modeled on C-SSRS-style screening language.
- **Co-rumination budget.** Cap the spiral's length and depth. The clearing always follows.
  The session can't end in the storm unless the person leaves, and then we still show a
  minimal grounding screen.
- **No stated core beliefs in the storm** (§3.1.2).
- **Framing.** This is a meta-awareness tool, not treatment. Say so in onboarding.

---

## 7. How this maps onto the existing code

| Today (week03) | Next |
|---|---|
| `weights[phase][tool].count` | `θ_spiral`, `θ_heal` as Dirichlet over (mechanism × operator). Add rejection evidence. |
| `energy` 1–5 from `distill_thoughts` | Split into valence, arousal and appraisal profile p_i |
| `build_on` (which spiral) | `(spiral, operator, step size)` |
| `classify_thought` | Full φ(·) tagging + linguistic markers |
| Storm `belief` from `group_storms` | `b_k` with a probe ("how much do you believe this?") at the start and end of the clearing |
| `TEMPS` mini/mid/strong | Rung chosen from estimated distance and arousal; still show a ladder, centred where uptake is likely |
| `pick_tools` (doubled when they answer the pattern) | Precondition gating (§3.2.3) + fit term |
| `reflect` (storm voice vs. clearing voice) | Conditioned on estimated state, so the journal can't sound much calmer than the model's x_t |

**Simulation.** The model in §4 is also a **simulated user**: an LLM persona for content plus
the numeric affect core for dynamics. Use it to test policies before running studies. It also
addresses the review's call for evaluating mechanisms (§4.1.4).

---

## 8. Open decisions

1. **State granularity:** continuous (v, a, d) with OU dynamics, or the 9 × 9 grid with
   cell-step limits? The grid is easier to explain and matches the probe.
2. **How many probes?** Zero probes keeps the experience pure but leaves state weakly
   identified. Three probes (start, EJECT, end) cost very little.
3. **Which new spiral mechanisms and regulation actions go in?** With 20+ tools, K = 20 clouds
   spreads thin. Possibly make operators a parameter of the existing tools rather than new tools.
4. **Self-focused only, or also anger/other-blame spirals?**
5. **Cross-session profile:** is there a persistent user, so habits and triggers can be learned?

---

## References

The paper in this folder: Kitson, A., Slovák, P., & Antle, A. N. (2024). Supporting Cognitive
Reappraisal With Digital Technology. *CHI '24*. https://doi.org/10.1145/3613904.3642488

**Reappraisal and emotion regulation**
- Uusberg, A., Ford, B. Q., Uusberg, H., & Gross, J. J. (2023). Reappraising reappraisal: an expanded view. *Cognition and Emotion*, 37(3). doi:10.1080/02699931.2023.2208340
- Gross, J. J. (2015). Emotion regulation: Current status and future prospects. *Psychological Inquiry*.
- McRae, K., Ciesielski, B., & Gross, J. J. (2012). Unpacking cognitive reappraisal: goals, tactics, and outcomes. *Emotion*, 12(2).
- Webb, T. L., Miles, E., & Sheeran, P. (2012). Dealing with feeling. *Psychological Bulletin*, 138(4). doi:10.1037/a0027600
- Sheppes, G., Scheibe, S., Suri, G., & Gross, J. J. (2011). Emotion-regulation choice. *Psychological Science*. Also Sheppes et al. (2014), *JEP: General*.
- Thiruchselvam, R., Blechert, J., Sheppes, G., Rydstrom, A., & Gross, J. J. (2011). The temporal dynamics of emotion regulation. *Biological Psychology*.
- Powers, J. P., & LaBar, K. S. (2019). Regulating emotion through distancing. *Neurosci. & Biobehav. Reviews*.
- Kross, E., & Ayduk, O. (2008); Ayduk & Kross (2010); Kross et al. (2014). Self-distancing; self-talk. *JPSP*.
- Bruehlman-Senecal, E., & Ayduk, O. (2015). This too shall pass. *JPSP*.
- Grossmann, I., & Kross, E. (2014). Exploring Solomon's paradox. *Psychological Science*.
- Lieberman, M. D., et al. (2007). Putting feelings into words. *Psychological Science*. Torre & Lieberman (2018), *Emotion Review*.
- Jamieson, J. P., Nock, M. K., & Mendes, W. B. (2012). Mind over matter. *JEP: General*. Brooks, A. W. (2014). Get excited. *JEP: General*.
- Wood, J. V., Perunovic, W. Q. E., & Lee, J. W. (2009). Positive self-statements. *Psychological Science*.
- Garland, E. L., et al. (2010). Upward spirals of positive emotions counter downward spirals of negativity. *Clin. Psych. Review*.

**Rumination and spiraling**
- Nolen-Hoeksema, S. (1991). Responses to depression. *J. Abnormal Psych.* Treynor, Gonzalez & Nolen-Hoeksema (2003). *Cognitive Therapy & Research*.
- Watkins, E. R. (2008). Constructive and unconstructive repetitive thought. *Psych. Bulletin*. Watkins & Nolen-Hoeksema (2014). A habit-goal framework of depressive rumination. *J. Abnormal Psych.*
- Martin, L. L., & Tesser, A. (1996). Some ruminative thoughts. *Advances in Social Cognition*.
- Wells, A., & Matthews, G. (1994); Wells, A. (2009). *Metacognitive Therapy for Anxiety and Depression*.
- Borkovec, T. D., Alcaine, O., & Behar, E. (2004). Avoidance theory of worry and GAD.
- Newman, M. G., & Llera, S. J. (2011). A novel theory of experiential avoidance in GAD (contrast avoidance). *Clin. Psych. Review*.
- Abramson, L. Y., Seligman, M. E. P., & Teasdale, J. D. (1978). Learned helplessness reformulated. Abramson, Metalsky & Alloy (1989). Hopelessness depression. *Psych. Review*.
- Beck, A. T. (1979). *Cognitive Therapy of Depression*. Beck, J. S. (2020). *Cognitive Behavior Therapy: Basics and Beyond*.
- Bower, G. H. (1981). Mood and memory. *American Psychologist*. Teasdale, J. D. (1988). *Cognition & Emotion*.
- Schwarz, N., & Clore, G. L. (1983). Mood, misattribution, and judgments of well-being. *JPSP*.
- Koster, E. H. W., De Lissnyder, E., Derakshan, N., & De Raedt, R. (2011). Impaired disengagement hypothesis. *Clin. Psych. Review*.
- Clark, D. M., & Wells, A. (1995). A cognitive model of social phobia.
- Gilbert, P., et al. (2004). Criticizing and reassuring oneself. *Brit. J. Clin. Psych*.
- Sukhodolsky, D. G., Golub, A., & Cromwell, E. N. (2001). Anger rumination scale. Denson, T. F. (2013). *PSPR*.
- Rose, A. J. (2002). Co-rumination. *Child Development*.
- Moberly, N. J., & Watkins, E. R. (2008). Ruminative self-focus and negative affect: an ESM study. *J. Abnormal Psych.*
- Al-Mosaiwi, M., & Johnstone, T. (2018). Absolutist words. *Clinical Psychological Science*.

**Affect structure and dynamics**
- Russell, J. A. (1980). A circumplex model of affect; (2003) Core affect. *Psych. Review*. Russell, Weiss & Mendelsohn (1989). Affect grid.
- Mehrabian, A. (1996). Pleasure-arousal-dominance. Bradley, M. M., & Lang, P. J. (1994). Self-Assessment Manikin.
- Smith, C. A., & Ellsworth, P. C. (1985). Patterns of cognitive appraisal in emotion. *JPSP*. Smith, C. A., & Lazarus, R. S. (1993). Appraisal components, core relational themes. *Cognition & Emotion*. Scherer, K. R. (2009). Component process model.
- Kuppens, P., Oravecz, Z., & Tuerlinckx, F. (2010). Feelings change (DynAffect). *JPSP*, 99(6). doi:10.1037/a0020962. Oravecz, Tuerlinckx & Vandekerckhove (2011). *Psych. Methods*.
- Kuppens, P., Allen, N. B., & Sheeber, L. B. (2010). Emotional inertia. *Psychological Science*. Kuppens & Verduyn (2017). Emotion dynamics. *Current Opinion in Psychology*.
- Thornton, M. A., & Tamir, D. I. (2017). Mental models accurately predict emotion transitions. *PNAS*, 114(23). doi:10.1073/pnas.1616056114
- Verduyn, P., & Lavrijsen, S. (2015). Which emotions last longest and why. *Motivation and Emotion*.
- Baumeister, R. F., et al. (2001). Bad is stronger than good. *Review of General Psychology*.
- Siegel, D. J. (1999). *The Developing Mind* (window of tolerance).

*Checked online during this write-up:* Uusberg et al. (2023) abstract, Thornton & Tamir
(2017), DynAffect (2010), and the Webb et al. (2012) distraction and concentration effect sizes
(from a secondary source). Everything else is cited from memory and should be checked before it
goes into a paper.
