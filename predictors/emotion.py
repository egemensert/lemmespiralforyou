"""Which of the 18 states holding a thought leaves the person feeling.

The environment's reader: it passes who the person is and what they kept before, and the answer,
a probability over the 18 states, replaces week 4's 1–3 words (3:2:1). The agent never calls it;
it keeps tagging its own cards with Claude. Validated on the thought alone and in context.
"""

import jev

INSTRUCTIONS = ("A person has just taken this thought as their own. Which emotion does holding it "
                "leave them feeling right now? Judge by what the thought means to them (the appraisal), "
                "not by which emotion words it happens to contain.")

# The core relational theme of each state (Smith & Lazarus 1993), then the words people use for it.
THEMES = {
    "fear": "immediate, concrete danger or harm happening now",
    "disgust": "revulsion at something physically or morally rotten",
    "anger": "being blocked or wronged, with heat and an urge to push back",
    "guilt": "I did something wrong that hurt someone or broke my own standard",
    "embarrassment": "being exposed or judged by others; wanting to hide",
    "offense": "someone slighted, dismissed or hurt me",
    "contempt": "looking down on someone as beneath me",
    "sadness": "loss, emptiness, loneliness or hopelessness; low energy",
    "anxiety": "uncertain threat ahead; worry about what might happen",
    "awe": "vastness or wonder; being deeply moved",
    "alertness": "clear-headed and focused; seeing things plainly",
    "pride": "credit for my own effort, achievement or worth",
    "amusement": "something funny; laughing at it",
    "hope": "a better future now seems possible",
    "love": "warmth and connection toward someone",
    "gratitude": "thankful for what someone or something gave me",
    "satisfaction": "settled, calm, relieved, content; this is enough",
    "joy": "happiness, delight, exuberance",
}
# The card's words as they were when this prompt was validated (week 4's 40). Frozen here, so new
# card words (vocab.py) don't silently change a validated prompt.
WORDS = {
    "fear": ["afraid", "scared"], "disgust": ["disgusted"], "anger": ["angry", "frustrated", "irritated"],
    "guilt": ["guilty", "regretful"], "embarrassment": ["embarrassed", "ashamed", "humiliated"],
    "offense": ["offended", "hurt", "resentful"], "contempt": ["contemptuous", "bitter"],
    "sadness": ["sad", "disappointed", "lonely", "hopeless"],
    "anxiety": ["anxious", "nervous", "overwhelmed", "insecure"], "awe": ["awed", "moved"],
    "alertness": ["alert", "clear-headed"], "pride": ["proud"], "amusement": ["amused"], "hope": ["hopeful"],
    "love": ["loving", "connected"], "gratitude": ["grateful"],
    "satisfaction": ["satisfied", "calm", "relieved", "content"], "joy": ["joyful", "happy"],
}
CRITERIA = {s: f"{THEMES[s]} ({', '.join(WORDS[s])})" for s in WORDS}


def predict(text, persona=None, before=None):
    """{state: probability}. persona and before (earlier kept thoughts) are for the env's reader."""
    state = {"thought": text}
    if persona:
        state = {"who_they_are": persona, "thoughts_they_kept_before": before or [], "thought": text}
    return jev.choice(state, INSTRUCTIONS, CRITERIA)
