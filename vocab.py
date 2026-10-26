"""The emotion card's vocabulary: the words the person can pick, grouped as the card shows them.

This is the interface both sides share, like an observation space. The environment shows these
words; the agent's model (emotions.py) maps each word onto one of its states.

Week 5 adds six words so both low-energy ends can be named (calm and pleasant, flat and
unpleasant) along with two high-energy pleasant ones. Thornton & Tamir have no calm, tired or
curious state, so each new word sits under the state nearest to it in NRC VAD valence–arousal
space: relaxed (.87, .09) and peaceful (.87, .11) → gratitude (.96, .35); tired (.13, .32) and
bored (.15, .17) → sadness (.23, .33); excited (.91, .93) → amusement (.94, .85); curious
(.64, .60) → awe (.47, .74). The first word of each state stays its display word.
"""

CARD = {
    "fear": ["afraid", "scared"],
    "disgust": ["disgusted"],
    "anger": ["angry", "frustrated", "irritated"],
    "guilt": ["guilty", "regretful"],
    "embarrassment": ["embarrassed", "ashamed", "humiliated"],
    "offense": ["offended", "hurt", "resentful"],
    "contempt": ["contemptuous", "bitter"],
    "sadness": ["sad", "disappointed", "lonely", "hopeless", "tired", "bored"],
    "anxiety": ["anxious", "nervous", "overwhelmed", "insecure"],
    "awe": ["awed", "moved", "curious"],
    "alertness": ["alert", "clear-headed"],
    "pride": ["proud"],
    "amusement": ["amused", "excited"],
    "hope": ["hopeful"],
    "love": ["loving", "connected"],
    "gratitude": ["grateful", "relaxed", "peaceful"],
    "satisfaction": ["satisfied", "calm", "relieved", "content"],
    "joy": ["joyful", "happy"],
}
EMOTION_WORDS = [w for words in CARD.values() for w in words]
