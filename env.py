"""The environment: the person. It knows nothing about the agent.

The interface:
    obs    = env.reset()          → {"thought": the initial thought, "emotions": [words they named for it]}
    obs    = env.step(action)     → {"picked": [thought ids], "edits": {id: text}, "emotions": [words],
                                     "reward": float}
    obs    = env.record(action, response)   # the same, when the response comes from elsewhere (a web page)
    action = {"deck":   [{"id", "text"}],    # thoughts to show
              "card":  [emotion words] | None,   # the emotion card's suggested words; None = no card
              "stage": "storm" | "clearing"}     # what the session is trying to do (the page shows it)

The psyche holds what the person has given so far: who they are, the initial thought, the
thoughts they selected (and what they rewrote), and the emotion words they picked. It also holds
how they feel: a probability over the 18 emotion states. The agent never sees that state, the
predictors or the reward's workings; it gets only the reward.

The predictors (Jev, docs/predictors.md) belong to the environment alone:
    emotion         what holding each kept thought leaves this person feeling (moves the state)
    rumination      the pattern of a storm card before and after the person rewrote it
    reappraisal     the reappraisal strategy of a reappraisal card before and after a rewrite,
                    and the reappraisal strategies in a reflection
    is_reappraisal  whether a reflection is a reappraisal at all
    relevance       how closely a reflection answers its group of storm thoughts
The last three only score the reflection chapter; they never move the state or the reward.

How the feeling moves:
    start:  state = 0.5 · named + 0.5 · uniform     (the reader's reading if they named nothing)
    step:   state = T' · state                      drift, T' = 0.8 I + 0.2 T_data
            state = 0.5 · u + 0.5 · state           u = the reader's P(state), averaged over kept thoughts
            state = 0.8 · named + 0.2 · state       if they named their emotions
    reward: storm −Δvalence − 0.5·Δarousal, clearing +Δvalence − 0.5·Δarousal (emotions.reward):
            the target is pleasant and calm, and arousal should come down in both stages.

After the look-back, the reflection chapter (reflection_groups, reflect) and a last ask for how
they feel (close) are recorded too; neither moves the reward.

The person who responds is either simulated (an LLM playing the persona) or a human at the
terminal. Either way, they are the environment's dynamics.
"""

import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import questionary

import emotions as em
from tracing import carry
from llm import STRS, llm_json, obj
from predictors import emotion, is_reappraisal, reappraisal, relevance, rumination
from vocab import CARD, EMOTION_WORDS


@dataclass
class Psyche:
    persona: str           # one sentence: role, age, relationship status, gender, where they study or work
    initial_thought: str
    selected: list = field(default_factory=list)   # [{step, stage, text, state, edited, ...}] thoughts they took as theirs
    emotions: list = field(default_factory=list)   # [{step, words}] emotion words they picked
    state: dict = field(default_factory=dict)      # how they feel: probability over the 18 states
    felt: list = field(default_factory=list)       # [{step, read, top, score, valence, arousal}] after each step
    reflections: list = field(default_factory=list)  # [{feeling, thoughts, reply, judged}] the last chapter
    surveys: list = field(default_factory=list)    # [{when, instrument, answers, score}] the questionnaires (surveys.py)
    swipes: list = field(default_factory=list)     # [{step, card, keep, undo, edited, index, ms}] every swipe, as it happened
    control: dict = field(default_factory=dict)    # arm B: what they opened on the content page, and how long they stayed


class Environment:
    def __init__(self, persona, initial_thought, human=False, emotions=None):
        self.psyche = Psyche(persona, initial_thought)
        self.person = HumanUser() if human else SimUser()
        self.initial_emotions = emotions      # already asked elsewhere (a web page); None = ask now
        self.t = 0

    def reset(self):
        """Who the person is, the thought, and how they feel about it (they may name nothing)."""
        words = self.initial_emotions
        if words is None:
            words = self.person.feel(self.psyche)
        words = [w for w in dict.fromkeys(words) if w in EMOTION_WORDS]
        if words:
            self.psyche.emotions.append({"step": "start", "words": words})
        read = [] if words else read_thoughts(self.psyche, [self.psyche.initial_thought])
        self.psyche.state = em.start(words, read[0] if read else ())
        self.note("start", read)
        return {"persona": self.psyche.persona, "thought": self.psyche.initial_thought, "emotions": words}

    def step(self, action):
        return self.record(action, self.person.respond(self.psyche, action["deck"], action["card"]))

    def snapshot(self):
        """How the person is right now, for the logs: the hidden state the reward comes from, and
        what they have reported (never shown to the agent)."""
        state, named = self.psyche.state, self.psyche.emotions
        return {"feeling": [(s, round(p, 3)) for s, p in em.top(state)], "valence": round(em.valence(state), 3),
                "arousal": round(em.arousal(state), 3), "score": round(em.score(state), 3),
                "named_now": named[-1]["words"] if named and named[-1]["step"] == self.t - 1 else [],
                "named": named, "kept": len(self.psyche.selected)}

    def note(self, step, read):
        state = self.psyche.state
        self.psyche.felt.append({"step": step, "read": [top(r) for r in read], "top": em.top(state),
                                 "score": em.score(state), "valence": em.valence(state), "arousal": em.arousal(state)})

    def record(self, action, response):
        """Keep what the person gave: the thoughts they adopted (in their words, if they edited
        them) and the emotions they named. Then move how they feel, and score the move. A rewrite
        is kept with the card's text and both versions' pattern (or reappraisal strategy).
        Returns the observation and the reward."""
        deck = {t["id"]: t["text"] for t in action["deck"]}
        picked = [i for i in response["picked"] if i in deck]
        # Cards swiped left. A simulated person decides every card; at the page, a skip can leave
        # some undecided, and those are neither kept nor dropped.
        dropped = ([i for i in response["dropped"] if i in deck and i not in picked] if "dropped" in response
                   else [i for i in deck if i not in picked])
        edits = {i: text.strip() for i, text in response.get("edits", {}).items()
                 if i in picked and text.strip() and text.strip() != deck[i]}
        words = [w for w in response.get("emotions", []) if w in EMOTION_WORDS]
        kept = [edits.get(i, deck[i]) for i in picked]
        read = read_thoughts(self.psyche, kept) if kept else []   # before they join the history
        rewrites = classify_edits(action["stage"], {i: (deck[i], edits[i]) for i in edits})
        self.psyche.selected += [{"step": self.t, "stage": action["stage"], "text": edits.get(i, deck[i]),
                                  "state": top(r), "edited": i in edits, **rewrites.get(i, {})}
                                 for i, r in zip(picked, read)]
        if words:
            self.psyche.emotions.append({"step": self.t, "stage": action["stage"], "words": words})
        before = self.psyche.state
        self.psyche.state = em.step(before, read, words)
        self.note(self.t, read)
        self.t += 1
        return {"picked": picked, "dropped": dropped, "edits": edits, "emotions": words,
                "reward": em.reward(before, self.psyche.state, action["stage"])}

    # ------------------------------------------------------------ after the session (no reward)

    def groups(self):
        return reflection_groups(self.psyche)

    def reflect(self, index, reply):
        """One reflection on one group; an empty reply is a skip. Evaluation only."""
        group = self.groups()[index]
        if not reply.strip():
            self.psyche.reflections.append({"feeling": group["feeling"], "thoughts": group["thoughts"],
                                            "reply": "", "judged": None})
            return None
        return judge_reflection(self.psyche, group, reply.strip())

    def close(self, words):
        """How they feel at the very end. It moves the state like any named feeling, but no reward."""
        words = [w for w in dict.fromkeys(words) if w in EMOTION_WORDS]
        if words:
            self.psyche.emotions.append({"step": "end", "words": words})
            self.psyche.state = em.step(self.psyche.state, words=words)
        self.note("end", [])


# ---------------------------------------------------------------- the environment's predictors


def read_thoughts(psyche, thoughts):
    """The environment's private reader: P(state) per thought, for this person, given what they
    kept before (the emotion predictor)."""
    before = [psyche.initial_thought] + [s["text"] for s in psyche.selected]
    with ThreadPoolExecutor(max(1, len(thoughts))) as pool:
        return list(pool.map(carry(lambda t: emotion.predict(t, psyche.persona, before)), thoughts))


def top(read):
    return max(read, key=read.get)


def classify_edits(stage, edits):
    """{id: {original, pattern_before, pattern_after}} for the cards the person rewrote: rumination
    pattern in the storm, reappraisal strategy in the clearing. A rewrite that keeps the pattern
    fixed the wording; one that changes it fixed what the thought was doing."""
    predict = rumination.predict if stage == "storm" else reappraisal.predict

    def one(item):
        i, (before, after) = item
        return i, {"original": before, "pattern_before": top(predict(before)), "pattern_after": top(predict(after))}
    if not edits:
        return {}
    with ThreadPoolExecutor(len(edits)) as pool:
        return dict(pool.map(carry(one), edits.items()))


def reflection_groups(psyche):
    """The last chapter's groups: the storm thoughts they kept, by the feeling the reader gave
    each (the environment's own grouping; the agent's tags never enter), loudest first."""
    groups = {}
    for s in psyche.selected:
        if s["stage"] == "storm":
            groups.setdefault(s["state"], []).append(s["text"])
    return [{"feeling": state, "word": CARD[state][0], "thoughts": thoughts}
            for state, thoughts in sorted(groups.items(), key=lambda g: -len(g[1]))]


MIN_WORDS = 5   # a shorter sentence ("Yes. I should have.") is joined to the next one


def segments(reply):
    """A reflection split into the pieces a reappraisal strategy can be read from: its lines (bullet
    marks stripped), each split into sentences, with fragments under MIN_WORDS joined to the next.
    The reappraisal predictors were validated on single reappraisals, so a piece is closer to what
    they know than a whole multi-strategy reply."""
    pieces = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        held = ""
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            held = f"{held} {sentence}".strip()
            if len(held.split()) >= MIN_WORDS:
                pieces.append(held)
                held = ""
        if held:
            if pieces and len(held.split()) < MIN_WORDS:
                pieces[-1] = f"{pieces[-1]} {held}"
            else:
                pieces.append(held)
    return pieces or [reply.strip()]


def judge_pieces(reply, thoughts, initial_thought):
    """Per piece: is it a reappraisal, and its top reappraisal strategy. Per storm thought: does the
    reply answer it (coverage = the share it answers)."""
    pieces = segments(reply)
    with ThreadPoolExecutor(8) as pool:
        p_reapp = list(pool.map(carry(is_reappraisal.predict), pieces))
        p_strat = list(pool.map(carry(reappraisal.predict), pieces))
        p_ans = list(pool.map(carry(lambda t: relevance.answers_one(reply, t, initial_thought)), thoughts))
    pieces = [{"text": t, "is_reappraisal": r, "strategy": max(s, key=s.get), "p": max(s.values())}
              for t, r, s in zip(pieces, p_reapp, p_strat)]
    strategies = list(dict.fromkeys(x["strategy"] for x in pieces if x["is_reappraisal"] >= is_reappraisal.THRESHOLD))
    answered = [p >= 0.5 for p in p_ans]
    return {"pieces": pieces, "strategies": strategies,
            "answers_each": p_ans, "coverage": sum(answered) / len(answered) if answered else None}


def judge_reflection(psyche, group, reply):
    """Score one reflection: is it a reappraisal, which reappraisal strategies it uses, and how
    relevant it is to the group. Evaluation only. Each predictor gets what it was validated on:
    the reply alone, except relevance, which needs the group and what happened."""
    with ThreadPoolExecutor(3) as pool:
        p_reapp = pool.submit(carry(is_reappraisal.predict), reply)
        p_strat = pool.submit(carry(reappraisal.predict), reply)
        p_rel = pool.submit(carry(relevance.predict), reply, group["thoughts"], psyche.initial_thought)
        probs = p_strat.result()
        judged = {"is_reappraisal": p_reapp.result(), "strategies_whole": reappraisal.used(probs),
                  "strategy_probabilities": probs, **p_rel.result()}
    # The reappraisal strategies come from the pieces (union of their top ones); the whole-reply
    # reading is kept for comparison.
    judged |= judge_pieces(reply, group["thoughts"], psyche.initial_thought)
    judged["counts"] = judged["is_reappraisal"] >= is_reappraisal.THRESHOLD
    psyche.reflections.append({"feeling": group["feeling"], "thoughts": group["thoughts"], "reply": reply,
                               "judged": judged})
    return judged


ALL_WORDS = "; ".join(", ".join(words) for words in CARD.values())


def card_text(suggested):
    return f"Suggested: {', '.join(suggested)}. All words: {ALL_WORDS}"


# ---------------------------------------------------------------- simulated person

SIM = """You play a real person inside their own head, during one sitting with an app that shows
thoughts as clouds. Stay in character: you are this person, not an assistant.

How you respond each step:
- picked: the ids of the thoughts that sound like your own thinking right now (0–3). Only pick
  what genuinely fits how you'd think. While you're upset, gentle reframes may not land yet.
  Pick nothing if nothing fits.
- emotions (only when the emotion card is shown): 1–2 words for how you feel right now, from
  the card.

Who you are: {persona}"""


REFLECT = """You are back at the end of the session. The app shows a group of the storm thoughts
you kept, all with the same feeling, and asks you to write another way to see them, in your own
words. Write what this person would actually type: 1–3 casual sentences, first person. You are
not a therapist and you don't know reappraisal techniques by name. If you can't see it differently
yet, write what you'd honestly type (it may not be a reframe at all), or leave it empty.

Who you are: {persona}"""


class SimUser:
    """Not yet calibrated on real sessions: its reflections and last feelings are placeholders."""

    def reflect(self, psyche, group):
        kept = "\n".join(f"- {s['text']}" for s in psyche.selected) or "(none)"
        return llm_json(
            REFLECT.format(persona=psyche.persona),
            f"Your first thought today: {psyche.initial_thought}\n\nEverything you kept today:\n{kept}\n\n"
            f"The group ({group['word']}):\n" + "\n".join(f"- {t}" for t in group["thoughts"]),
            obj({"reply": {"type": "string"}}))["reply"]

    def feel_now(self, psyche):
        kept = "\n".join(f"- {s['text']}" for s in psyche.selected) or "(none)"
        said = "\n".join(f"- {r['reply']}" for r in psyche.reflections if r["reply"]) or "(nothing)"
        return llm_json(
            SIM.format(persona=psyche.persona),
            f"Your first thought today: {psyche.initial_thought}\n\nThoughts you kept:\n{kept}\n\n"
            f"What you wrote at the end:\n{said}\n\nThe session is over. Emotion card. All words: {ALL_WORDS}\n"
            "Pick 1–2 words for how you feel right now.",
            obj({"emotions": {"type": "array", "items": {"type": "string", "enum": EMOTION_WORDS}}}),
        )["emotions"]

    def feel(self, psyche):
        return llm_json(
            SIM.format(persona=psyche.persona),
            f"Your first thought today: {psyche.initial_thought}\n\n"
            f"Emotion card. All words: {ALL_WORDS}\n"
            "Pick 1–2 words for how you feel right now.",
            obj({"emotions": {"type": "array", "items": {"type": "string", "enum": EMOTION_WORDS}}}),
        )["emotions"]

    def respond(self, psyche, deck, suggested):
        card = suggested is not None
        taken = "\n".join(f"- (step {s['step']}) {s['text']}" for s in psyche.selected) or "(none)"
        felt = "\n".join(f"- (step {e['step']}) {', '.join(e['words'])}" for e in psyche.emotions) or "(none)"
        clouds = "\n".join(f"{t['id']}: {t['text']}" for t in deck)
        return llm_json(
            SIM.format(persona=psyche.persona),
            f"Your first thought today: {psyche.initial_thought}\n\n"
            f"Thoughts you've taken as yours so far:\n{taken}\n\n"
            f"What you've said you felt:\n{felt}\n\n"
            f"The clouds now:\n{clouds}"
            + (f"\n\nEmotion card. {card_text(suggested)}" if card else "\n\nNo emotion card this time."),
            obj({"picked": STRS, **({"emotions": {"type": "array", "items": {"type": "string", "enum": EMOTION_WORDS}}}
                                    if card else {})}),
        ) | ({} if card else {"emotions": []})


# ---------------------------------------------------------------- a human at the terminal

class HumanUser:
    """You, at the terminal: space to select, enter when done. Ctrl-C ends the session."""

    def reflect(self, psyche, group):
        print(f"\n[{group['word']}]\n" + "\n".join(f"  · {t}" for t in group["thoughts"]))
        return ask(questionary.text("Another way to see it (enter to skip):"))

    def feel_now(self, psyche):
        return self.feel(psyche)

    def feel(self, psyche):
        choices = []
        for group in CARD.values():
            choices += [questionary.Separator()] + group
        return ask(questionary.checkbox("How are you feeling right now?", choices=choices,
                                        instruction="(pick 1–2; scroll for more; none is fine)"))

    def respond(self, psyche, deck, suggested):
        order = random.sample(deck, len(deck))      # shuffled, so the order gives nothing away
        picked = ask(questionary.checkbox(
            "Which of these sound like your own thinking right now?",
            choices=[questionary.Choice(t["text"], value=t["id"]) for t in order],
            instruction="(space to select, enter when done; none is fine)"))
        if suggested is None:                     # no emotion card this step
            return {"picked": picked, "emotions": []}
        choices = list(suggested)                 # the agent's guesses first, then every other word
        for group in CARD.values():
            choices += [questionary.Separator()] + [w for w in group if w not in suggested]
        words = ask(questionary.checkbox("What are you feeling?", choices=choices,
                                         instruction="(pick 1–2; scroll for more)"))
        return {"picked": picked, "emotions": words}


def ask(question):
    answer = question.ask()
    if answer is None:                            # Ctrl-C
        raise KeyboardInterrupt
    return answer
