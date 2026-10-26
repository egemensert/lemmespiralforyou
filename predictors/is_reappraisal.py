"""Whether a reflection is a reappraisal at all: a changed way of seeing the situation, the
thoughts or the feeling, and not suppression, distraction, more rumination, blame, resignation,
self-attack or reassurance-seeking. Evaluation only."""

import jev

QUESTION = {
    "type": "noul",
    "instructions": ("After seeing these storm thoughts, the person wrote a reply to them. Is the "
                     "reply a cognitive reappraisal: a changed way of seeing the situation, the "
                     "thoughts or the feeling?"),
    "criteria": {
        "true": ("It changes how the situation, the thoughts or the feeling are seen: a new "
                 "interpretation or perspective, a kinder or validating view of the feeling, "
                 "accepting the feeling, what it shows I value, or a concrete step or intention "
                 "that reframes what happened as workable."),
        "false": ("It pushes the thoughts away, distracts, agrees with or deepens them, blames "
                  "someone, resigns, attacks the self, asks for reassurance, or is off topic. "
                  "Rumination in a calm voice is not a reappraisal either: restating an unmet wish, "
                  "a memory of the same feeling, how others must see me, or a belief that replaying "
                  "it will help."),
    },
}

THRESHOLD = 0.5


def predict(reply, thoughts=(), initial_thought=""):
    """The probability that the reply is a reappraisal."""
    state = {"reply": reply}
    if thoughts:
        state = {"what_happened": initial_thought, "storm_thoughts": list(thoughts), "reply": reply}
    return jev.decide(state, {"q": QUESTION})["q"]["noul"]
