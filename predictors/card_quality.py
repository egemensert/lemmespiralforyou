"""Card-level quality scores, each a probability from Jev (noul):

- legible:    would the person understand the card on first read, given their initial thought,
              their background and the cards they kept so far (their context)?
- colloquial: does it sound like everyday talk, rather than therapy talk or convoluted writing?
              Judged on the card alone, so the context can't sway it.
- novel:      1 − the probability that it repeats a card the person has already seen in this section
              (spiral or heal), kept or not: the same moment, image or worry in other words. Once
              they've seen a card about the professor's glance, another one about it adds nothing.

`kept` is what the person had kept before this card's deck (the agent's context when it writes the
card), for legibility; `seen` is every card shown before it in the same section, for novelty.
predictors/card_quality_logs.py scores past runs to pick thresholds.
"""

import jev

LEGIBLE = {
    "type": "noul",
    "instructions": ("A card was written for this person: a thought they might have next, or another way to see "
                     "their thoughts. Reading it with only their background, their initial thought and the cards "
                     "they kept so far, would they understand it on first read: who and what it refers to, and "
                     "what it is saying?"),
    "criteria": {
        "true": ("Clear on first read. Anyone or anything it mentions is in their background, their thought or "
                 "the kept cards, or is self-explanatory (\"the room\", \"my friends\"); the sentence is easy to "
                 "follow and its point is plain."),
        "false": ("Hard to follow: it talks about people, events or details they never mentioned as if they were "
                  "known (\"the two of them\", \"after the meeting\"), its logic is garbled or needs rereading, "
                  "or it is unclear what it is saying."),
    },
}

COLLOQUIAL = {
    "type": "noul",
    "instructions": ("How is this card worded? Does it sound like something a person would actually think, or say "
                     "to a friend, in everyday words?"),
    "criteria": {
        "true": "Everyday spoken language: plain words, natural rhythm, the way people talk in their own head.",
        "false": ("Therapy talk (naming thoughts, feelings, patterns or techniques: \"I notice I'm having the "
                  "thought that\", \"my inner critic\", \"reframe\", \"hold space\", \"self-compassion\"), clinical "
                  "or academic wording, or convoluted, overwritten sentences nobody would say."),
    },
}

REPEATS = {
    "type": "noul",
    "instructions": ("Earlier in this session the person already saw the earlier cards. Does the new card mostly "
                     "repeat one of them: the same moment, image, detail or worry, even in different words?"),
    "criteria": {
        "true": ("It covers ground they have already seen: the same scene or detail (the same glance, the same "
                 "silence, the same remark) making the same point, or the same worry restated."),
        "false": ("It brings something they haven't seen yet: a different moment, detail, person, consequence or "
                  "way of seeing it, even if it is about the same situation."),
    },
}


def context_state(card, initial_thought, background="", kept=()):
    return {"background": background, "initial_thought": initial_thought, "kept_cards": list(kept), "card": card}


def legible(card, initial_thought, background="", kept=()):
    """P(the person would understand it on first read, given their context)."""
    return jev.decide(context_state(card, initial_thought, background, kept), {"legible": LEGIBLE})["legible"]["noul"]


def colloquial(card):
    """P(it sounds like everyday talk), judged on the card alone."""
    return jev.decide({"card": card}, {"colloquial": COLLOQUIAL})["colloquial"]["noul"]


def novelty(card, seen):
    """1 − P(the card repeats one of `seen`); 1 when nothing has been seen yet."""
    if not seen:
        return 1.0
    return 1 - jev.decide({"earlier_cards": list(seen), "new_card": card}, {"repeats": REPEATS})["repeats"]["noul"]


def score(card, initial_thought, background="", kept=(), seen=()):
    """{legible, colloquial, novel}: legible and colloquial are probabilities of true; novel is
    1 − P(it repeats a card in `seen`), and 1 when nothing has been seen yet."""
    out = {"legible": legible(card, initial_thought, background, kept), "colloquial": colloquial(card), "novel": 1.0}
    out["novel"] = novelty(card, seen)
    return out
