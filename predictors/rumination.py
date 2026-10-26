"""Which rumination pattern a storm thought follows, for the cards a person edits."""

import actions as ac
import jev

INSTRUCTIONS = "This is a ruminative thought. Which rumination pattern does it follow?"

CRITERIA = {n: f"{t['does']} e.g. \"{t['sounds_like']}\"" for n, t in ac.THEORIES.items()}


def predict(text):
    """{theory: probability}."""
    return jev.choice({"thought": text}, INSTRUCTIONS, CRITERIA)
