"""The person's emotional state, built in four parts (see affect_simple.md):

1. Emotions: the 18 states of Thornton & Tamir (2017), plus the words people use for them.
2. Data matrix: where each emotion goes next in everyday life, from their experience-sampling data.
3. Valence and arousal: how pleasant and how activated each state is (NRC VAD Lexicon). Valence
   gives three tiers; together they give the score, the signed distance from neutral.
4. Transitions: one app step mostly stays put, T'(a → s) = 0.8 I + 0.2 T_data(a → s).
"""

import csv
from pathlib import Path

from vocab import CARD

DATA = Path(__file__).parent / "data" / "thornton_tamir_2017"

# ---------------------------------------------------------------- 1. emotions

STATES = list(CARD)    # the 18 states, in the card's order

# word → the state it belongs to; the words themselves are the card's (vocab.py)
WORDS = {w: state for state, words in CARD.items() for w in words}
WORDS_BY_STATE = CARD

# ---------------------------------------------------------------- 2. data matrix


def data_matrix():
    """P(b at the next report | a now), normalized so each row sums to 1.

    The published file has odds = observed transitions / transitions expected from base rates,
    i.e. P(b | a) / P(b). Multiplying by the base rate P(b) gives P(b | a). People report several
    emotions at once, so those rows sum to 2.4–3.7; dividing by the row sum gives "which one
    emotion comes next"."""
    rows = list(csv.reader((DATA / "study3_transition_odds.csv").open()))
    names = [n.lower() for n in rows[0][1:]]
    base = {r[0].lower(): float(r[1]) for r in list(csv.reader((DATA / "study3_frequencies.csv").open()))[1:]}
    joint = {a: {b: float(x) * base[b] for b, x in zip(names, r[1:])} for a, r in zip(names, rows[1:])}
    return {a: {b: p / sum(joint[a].values()) for b, p in joint[a].items()} for a in names}


T_DATA = data_matrix()

# ---------------------------------------------------------------- 3. valence

# NRC VAD valence (0–1) of the adjective people would use ("I feel sad")
VALENCE = {
    "fear": 0.010, "disgust": 0.051, "anger": 0.122, "guilt": 0.135, "embarrassment": 0.184,
    "offense": 0.188, "contempt": 0.204, "sadness": 0.225, "anxiety": 0.281,
    "awe": 0.469, "alertness": 0.479,
    "pride": 0.906, "amusement": 0.942, "hope": 0.947, "love": 0.948, "gratitude": 0.958,
    "satisfaction": 0.959, "joy": 0.990,
}


# NRC VAD arousal (0–1) of the same words: how activated the feeling is (anxious high, sad low)
AROUSAL = {
    "fear": 0.775, "disgust": 0.773, "anger": 0.830, "guilt": 0.770, "embarrassment": 0.560,
    "offense": 0.690, "contempt": 0.500, "sadness": 0.333, "anxiety": 0.875,
    "awe": 0.740, "alertness": 0.820,
    "pride": 0.700, "amusement": 0.847, "hope": 0.357, "love": 0.612, "gratitude": 0.353,
    "satisfaction": 0.510, "joy": 0.740,
}


def distance(state):
    """How far a state sits from neutral (valence .5, arousal .5). A spiral can get worse in
    either direction: wound up (anxious) or flat (hopeless)."""
    return ((VALENCE[state] - 0.5) ** 2 + (AROUSAL[state] - 0.5) ** 2) ** 0.5


def signed(state):
    """Distance from neutral, signed by tier: + for positive states, − for negative, 0 for the
    middle (awe, alertness). Anxiety (−.43) counts as a stronger bad feeling than contempt (−.30)."""
    return {0: -1, 1: 0, 2: 1}[tier(state)] * distance(state)


def score(belief):
    """How the person feels, as one number: Σ b(s) · signed(s). Below 0 is unpleasant, and the
    further from 0, the stronger. The storm pushes it down; the clearing lifts it."""
    return sum(p * signed(s) for s, p in belief.items())


def tier(state):
    v = VALENCE[state]
    return 0 if v < 0.4 else 1 if v < 0.6 else 2      # negative, middle, positive


def valence(belief):
    return sum(p * VALENCE[s] for s, p in belief.items())


def arousal(belief):
    return sum(p * AROUSAL[s] for s, p in belief.items())


# ---------------------------------------------------------------- reward
#
# The target is a pleasant, calm, low-energy state. Valence leads; arousal should come down in
# both stages (a spiral should deepen, not wind the person up into anger or panic):
#     storm:     r = −Δvalence − λ · Δarousal
#     clearing:  r = +Δvalence − λ · Δarousal
# λ < 1 keeps the order: pleasant > unpleasant before calm > activated.

LOW_AROUSAL = 0.5   # λ


def reward(before, after, stage):
    dv, da = valence(after) - valence(before), arousal(after) - arousal(before)
    return (dv if stage == "clearing" else -dv) - LOW_AROUSAL * da


# ---------------------------------------------------------------- the person's own words
#
# Self-reports are scored per word, not per state: calm (v .88, a .10) and satisfied (.96, .51)
# share a state but not an arousal. Words come from data/nrc_vad/words.csv (python fetch_vad.py);
# a word the lexicon lacks (moved, clear-headed) takes its state's values.

VAD_FILE = Path(__file__).parent / "data" / "nrc_vad" / "words.csv"


def _word_vad():
    if not VAD_FILE.exists():
        return {}
    return {r["word"]: (float(r["valence"]), float(r["arousal"])) for r in csv.DictReader(VAD_FILE.open())}


WORD_VAD = _word_vad()


def felt(words):
    """The mean (valence, arousal) of the words a person named, or None if they named none."""
    if not words:
        return None
    vad = [WORD_VAD.get(w, (VALENCE[WORDS[w]], AROUSAL[WORDS[w]])) for w in words]
    return sum(v for v, _ in vad) / len(vad), sum(a for _, a in vad) / len(vad)


def band(belief):
    """Which clearing moves are allowed, from expected valence."""
    v = valence(belief)
    return "calm" if v < 0.15 else "loosen" if v < 0.4 else "reframe"   # 0.4 = middle tier starts

# ---------------------------------------------------------------- observing the person
#
# Two kinds of observation, both mixed into the belief (no likelihoods):
# - named: the emotion words the person picks. Real evidence: it sets most of the belief.
# - thoughts: the 1–3 emotion words the agent tagged on each thought the person kept. It sets
#   half of the belief; the other half is where the old belief has drifted.


def normalize(d):
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}


def predict(belief):
    """One full step of the data matrix: where the emotion is likely to go next. Used for the
    direction (the context's 'likely next', operator scores), not for tracking."""
    new = {s: 0.0 for s in STATES}
    for a, p in belief.items():
        for b, q in T_DATA[a].items():
            new[b] += p * q
    return new


STAY = 0.8   # chance the emotion stays the same over one app step (seconds, not the data's hours)


def advance(belief):
    """One app step: T'(a → s) = STAY · I + (1 - STAY) · T_data(a → s)."""
    moved = predict(belief)
    return {s: STAY * belief[s] + (1 - STAY) * moved[s] for s in STATES}


def named(words):
    """The person's own words, split evenly (two sadness words = twice the sadness)."""
    d = {s: 0.0 for s in STATES}
    for w in words:
        d[WORDS[w]] += 1 / len(words)
    return d


def tags(words):
    """One thought's feeling as a probability over states: the agent's 1–3 tagged words (most
    fitting first, weighted 3:2:1), or the environment's reading, already a probability."""
    if isinstance(words, dict):
        return {s: words.get(s, 0.0) for s in STATES}
    weights = [3, 2, 1][:len(words)]
    d = {s: 0.0 for s in STATES}
    for k, w in zip(weights, words):
        d[WORDS[w]] += k / sum(weights)
    return d


NAMED_WEIGHT = 0.8     # how much of the belief the person's answer sets
THOUGHT_WEIGHT = 0.5   # how much of the belief the kept thoughts set
PRIOR_WEIGHT = 0.5     # how much of the starting belief stays uniform


def start(words, guessed=()):
    """The starting belief: b₀ = 0.5 · what they named + 0.5 · uniform. If they named nothing,
    a reading of the first thought stands in for their answer (tags(): words 3:2:1, or a probability)."""
    told = named(words) if words else tags(guessed)
    return {s: (1 - PRIOR_WEIGHT) * told[s] + PRIOR_WEIGHT / len(STATES) for s in STATES}


def step(belief, thoughts=(), words=()):
    """One step:
    b' = T'·b                                   drift
    b' = 0.5 · avg(kept thoughts' tags) + 0.5 · b'   if anything was kept
    b' = 0.8 · named + 0.2 · b'                      if the person named their emotions"""
    belief = advance(belief)
    if thoughts:
        u = {s: sum(tags(t)[s] for t in thoughts) / len(thoughts) for s in STATES}
        belief = {s: THOUGHT_WEIGHT * u[s] + (1 - THOUGHT_WEIGHT) * belief[s] for s in STATES}
    if words:
        told = named(words)
        belief = {s: NAMED_WEIGHT * told[s] + (1 - NAMED_WEIGHT) * belief[s] for s in STATES}
    return belief


def top(belief, n=3, tiers=(0, 1, 2)):
    """The n most likely states among the given tiers, renormalized."""
    d = {s: p for s, p in belief.items() if tier(s) in tiers}
    total = sum(d.values()) or 1
    return [(s, p / total) for s, p in sorted(d.items(), key=lambda x: -x[1])[:n]]


def suggestions(belief, n=4):
    """Emotion states to offer first on the 'what are you feeling?' card."""
    return [s for s, _ in top(belief, n)]


if __name__ == "__main__":
    print("== data matrix (top 4 next emotions)")
    for a in ("embarrassment", "sadness", "anxiety", "alertness", "joy"):
        row = sorted(T_DATA[a].items(), key=lambda x: -x[1])[:4]
        print(f"{a:13s} " + "  ".join(f"{b} {p:.2f}" for b, p in row))

    print("\n== a session")
    b = start(["embarrassed"])
    for phase, thoughts, emotions in [("storm", [["ashamed", "anxious"]], []), ("storm", [["anxious"], ["lonely", "sad"]], []),
                                      ("storm", [], []), ("clearing", [["clear-headed"]], ["anxious"]),
                                      ("clearing", [["relieved", "hopeful"]], [])]:
        b = step(b, thoughts, emotions)
        now = ", ".join(f"{s} {p:.2f}" for s, p in top(b))
        print(f"{phase:9s} thoughts {str(thoughts):34s} named {str(emotions):11s} → {now:45s} v {valence(b):.2f}")
