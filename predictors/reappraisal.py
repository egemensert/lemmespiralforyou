"""Which reappraisal strategy a reappraisal uses: for the cards a person edits, and for the
reflections they write in the last chapter (where more than one can show up)."""

import actions as ac
import jev

INSTRUCTIONS = ("This is a reappraisal: a new way for a person to look at a distressing thought. "
                "Which reappraisal strategy does it use?")

# What sets each strategy apart from its neighbours (tuned on the train split's confusions).
DEFINITIONS = {
    "distanced_why": "explains WHY I reacted this way, seen from an observer's view of myself (he/she, "
                     "watching myself from outside); it explains, it doesn't advise",
    "temporal_distancing": "how this will look later: next week, in a year, years from now",
    "spatial_distancing": "zooms out in scale: one of many people, one hour of one day, small in the bigger picture",
    "check_evidence": "weighs the facts for and against the thought: what actually happened vs what I fear",
    "name_the_thought": "notices the thought as a thought or a story my mind tells ('I'm having the "
                        "thought that...'), without arguing with its content",
    "acceptance": "lets the feeling stay while I go on with what matters; no need to fix or stop it",
    "contrast_permission": "permission to feel better now: easing up won't make a later setback worse",
    "friend_advice": "what I'd tell a friend in my place: advice or kindness addressed to a friend",
    "decatastrophize": "worst, best and most likely outcome: the realistic consequence is smaller",
    "reattribute": "re-explains the cause as passing and specific (one moment, one tired day, the "
                   "circumstances) instead of me, always, everywhere",
    "coping_potential": "my ability to handle it: I've coped before, I have what it takes",
    "concrete_how": "what exactly happened, concretely, and one specific step I can take about this situation",
    "arousal_reappraisal": "a body sensation (racing heart, warm face, nerves) reread as readiness, energy or caring",
    "next_time": "turns regret into an intention for future situations like this one",
    "self_compassion": "kindness toward myself: anyone would feel this; I'm not alone in it "
                       "(even when it says this hurts because I cared)",
    "reflective_pondering": "asks what this feeling tells me I need or want, with curiosity: "
                            "discovering it, not yet committing to act on it",
    "standards_shift": "loosens the standard: the goal isn't perfection, good enough is enough",
    "values_compass": "names a value I live by (honesty, showing up, loyalty...) and chooses to act on "
                      "it; the main move is committing to who I want to be. Merely saying I cared, "
                      "as part of another move, is not this",
    "benefit_finding": "something good that came of it: a lesson, a strength, an opening",
}
CRITERIA = {n: f"{DEFINITIONS[n]}. e.g. \"{r['sounds_like']}\"" for n, r in ac.REGULATION.items()}

MULTI = 0.3     # in a reflection, every strategy at least this likely counts as used


def predict(text, storm_thoughts=None):
    """{strategy: probability}."""
    state = {"reappraisal": text}
    if storm_thoughts:
        state = {"storm_thoughts": storm_thoughts, "reappraisal": text}
    return jev.choice(state, INSTRUCTIONS, CRITERIA)


def used(probabilities):
    """The strategies a reflection uses: the top one, plus any others at least MULTI likely."""
    top = max(probabilities, key=probabilities.get)
    return [top] + [s for s, p in probabilities.items() if s != top and p >= MULTI]
