"""How closely a reflection answers its group of storm thoughts. Evaluation only.

Two yes/no questions in one call; together they give three levels:
    0  not relevant: generic comfort, or about a different event
    1  situational:  about what happened, but not what these thoughts say or fear
    2  answers:      engages what these thoughts say or fear
A 0–3 score (unrelated / generic / misses / answers) couldn't tell unrelated from generic, and
both mean "not relevant", so they are one level here.
"""

import jev

SPECIFIC = {
    "type": "noul",
    "instructions": ("Is the reply written for this person: about what_happened or about these storm "
                     "thoughts? It need not name the event; taking up the thoughts' words, worries or "
                     "feelings is enough. Generic comfort anyone could hear, or a reply about a "
                     "different event (another class, meeting or person), is not."),
    "criteria": {
        "true": "It is clearly about this situation or these thoughts.",
        "false": "It is generic, or about a different situation, even if the pattern is similar.",
    },
}

ANSWERS = {
    "type": "noul",
    "instructions": ("Does the reply engage what these storm thoughts actually say or fear: their "
                     "specific claim, worry, verdict or image, rather than the situation in general?"),
    "criteria": {
        "true": "It takes up at least one of these thoughts' specific claims or fears and offers another view of it.",
        "false": ("It talks about the situation without touching what these thoughts say or fear, "
                  "or it is a general affirmation ('you are enough', 'trust the process')."),
    },
}

def answers_one(reply, thought, initial_thought):
    """Whether the reply takes up this one storm thought (the answers question, per thought)."""
    a = jev.decide({"what_happened": initial_thought, "storm_thoughts": [thought], "reply": reply},
                   {"answers": ANSWERS})
    return a["answers"]["noul"]


LEVELS = ["not relevant", "situational", "answers"]
SPECIFIC_AT = 0.3   # from the train split: situational generalities ("class discussions move fast") score .3–.5


def predict(reply, thoughts, initial_thought):
    """{"specific": p, "answers": p, "level": 0–2, "relevant": bool}."""
    a = jev.decide({"what_happened": initial_thought, "storm_thoughts": thoughts, "reply": reply},
                   {"specific": SPECIFIC, "answers": ANSWERS})
    specific, answers = a["specific"]["noul"], a["answers"]["noul"]
    level = 0 if specific < SPECIFIC_AT else 2 if answers >= 0.5 else 1
    return {"specific": specific, "answers": answers, "level": level, "relevant": level > 0}
