# A simple affect model for lemmespiralforyou

The model is built in four parts, each feeding the next:

1. **Emotions**: what the state is.
2. **Data matrix**: where emotions go next in everyday life (real data).
3. **Valence**: how pleasant each emotion is, grouped into three tiers.
4. **Transitions**: one app step is one step of the data matrix, as is.

Code: `emotions.py`, with the same four sections. Run `python3.12 emotions.py` for a demo.

---

## 1. Emotions

**The 18 states** are exactly the emotions measured in Thornton & Tamir (2017, *PNAS*) study 3.
That study re-analyzes Trampe et al. (2015): the "58 seconds" app, 11,000+ people.
- Negative: fear, disgust, anger, guilt, embarrassment, offense, contempt, sadness, anxiety
- Other: awe, alertness
- Positive: pride, amusement, hope, love, gratitude, satisfaction, joy

**Words map to states.** The person (and the cloud tagger) uses everyday words, and each word
belongs to one state:

| State | Words |
|---|---|
| fear | afraid, scared |
| disgust | disgusted |
| anger | angry, frustrated, irritated |
| guilt | guilty, regretful |
| embarrassment | embarrassed, ashamed, humiliated |
| offense | offended, hurt, resentful |
| contempt | contemptuous, bitter |
| sadness | sad, disappointed, lonely, hopeless |
| anxiety | anxious, nervous, overwhelmed, insecure |
| awe | awed, moved |
| alertness | alert, clear-headed |
| pride | proud |
| amusement | amused |
| hope | hopeful |
| love | loving, connected |
| gratitude | grateful |
| satisfaction | satisfied, calm, relieved, content |
| joy | joyful, happy |

**The belief** is a probability over the 18 states. Words are only labels for showing and asking.

---

## 2. Data matrix

**Source.** https://osf.io/zrdpa (CC-BY), file `study3/ground_transition_odds.csv`. A copy is in
`data/thornton_tamir_2017/`.

**What the file contains.** For each pair (a → b), it gives the **odds**: how many times
emotion b followed emotion a in consecutive reports, divided by how many times you'd expect
from how common each emotion is. In probability terms:

```
odds(a → b) = P(b next | a now) / P(b)
```

A value of 1 means "no more than chance". The paper's methods describe exactly this: counts
normalized by frequency-based expectations.

**Turning it into a transition matrix takes two steps:**

```
P(b next | a now) = odds(a → b) × P(b)                    # P(b) = base rate, study3_frequencies.csv
T_data[a][b]      = P(b | a) / Σ_b' P(b' | a)             # normalize each row to 1
```

- **Why multiply by the base rate:** odds alone over-weight rare emotions. Contempt appears in
  1% of reports, so its odds look huge.
- **Why normalize rows:** people could report several emotions at once, so the rows sum to
  2.4–3.7. Normalizing turns each row into "which single emotion comes next".

The result is saved as `data/thornton_tamir_2017/transition_matrix.csv`.

**What it says** (top next emotions):

| From | Stay | → negative | → middle | → positive | Most likely next |
|---|---|---|---|---|---|
| embarrassment | .07 | .52 | .09 | .40 | anxiety .12, sadness .09, love .08 |
| sadness | .16 | .56 | .07 | .36 | sadness .16, anxiety .14, love .09 |
| anxiety | .18 | .50 | .08 | .42 | anxiety .18, love .10, sadness .09 |
| anger | .09 | .56 | .07 | .37 | anxiety .13, sadness .12, anger .09 |
| alertness | .13 | .24 | .16 | .60 | joy .13, alertness .13, satisfaction .11 |
| joy | .17 | .20 | .12 | .68 | joy .17, satisfaction .13, love .11 |

**What we take from it:**
- Negative emotions mostly lead to other negatives, especially anxiety and sadness.
- Positive emotions mostly lead to positives.

**Time scale.** Consecutive reports are hours apart, so even from a negative emotion, 35–40% of
next reports are already positive. We use the matrix as is for now. Slowing it down to the app's
pace is a later refinement.

---

## 3. Valence

**Source.** Each state gets the valence (0 = very unpleasant, 1 = very pleasant) of its
adjective from the **NRC VAD Lexicon** (Mohammad 2018). That lexicon has human ratings for
~20k English words. We use the adjective because people say "I feel sad".

| Tier | States (valence) |
|---|---|
| **0 · negative** (< .4) | fear .01 · disgust .05 · anger .12 · guilt .14 · embarrassment .18 · offense .19 · contempt .20 · sadness .23 · anxiety .28 |
| **1 · middle** | awe .47 · alertness .48 |
| **2 · positive** (> .6) | pride .91 · amusement .94 · hope .95 · love .95 · gratitude .96 · satisfaction .96 · joy .99 |

**Two uses:**
- **Tiers** give the direction of a move in part 4.
  - Inside a tier, valence differences are small (embarrassment .18 vs. anxiety .28) and don't
    mean "better".
  - The data has no "calm" or "okay" state. Alertness ("clear-headed") and awe are the only
    middle states, so they are the bridge.
- **Expected valence** `v = Σ belief(s) · valence(s)` chooses actions:

| v | Clearing offers | Storm |
|---|---|---|
| < .15 | Calm first: validate, breathe, name the feeling | End the storm |
| .15–.4 | Loosen: name the thought, distancing, check the evidence | Keep going |
| ≥ .4 | Reframe and plan: self-compassion, next-time intention, a concrete step | — |

---

## 4. Transitions

**One app step is a fraction ε of a data step.** The data's reports are hours apart and our steps
are seconds, so the belief is tracked with:

```
T_step = (1 − ε) · I + ε · T_data          ε = 0.2 (EPS in emotions.py)
belief_next[b] = Σ_a belief[a] · T_step[a][b]
```

With probability 1 − ε the emotion stays where it is. With probability ε it makes one
everyday-life move, as the data says.

**Why it matters.** The person names their emotions only once, and that answer anchors the
belief. With the full data step the anchor halved in one step. With ε = 0.2 it fades gradually.
With no picks, the negative share goes from 99% to 89%, 81%, 74%, …

**Direction still uses the full data step.** "Where it likely goes next" in the context, and the
operator scores, use `predict` (one full data step). The slowed `advance` is only for tracking.

## Observing

How observations update the belief is described in `agent_design.md` §2:
- **derived** emotion words tagged on thoughts are weak evidence;
- **selected** emotion words the person picks are real evidence.

The code is in `emotions.py`.
