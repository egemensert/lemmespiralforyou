"""The agent. It keeps a belief about the person's emotion and acts through three classes of tool.

State it tracks:
- belief: the estimated emotion (probability over the 18 states);
- predicted next emotion: one step of the data matrix;
- valence: the belief's expected valence.

Every step:
1. Retrieve the action space for the phase.
2. Build the context: who they are, emotion now, likely next, thought history, scenario log.
3. Act: write the deck.
4. Observe the person's response: update the belief and the weights, and take the reward.

Before the first step:
- imagine:    imagine. From who they are and their first thought, scenarios of their life (self-image,
              how they think others see them), answering each rumination pattern's questions
              (actions.IMAGINE). Every later tool builds on them and says which; each keep or drop
              updates the scenario log.

Phases and action classes:
- seed:       seed_spirals. Every rumination theory writes one thought (16 in all).
- operate:    operate_spirals. Each selected thought gets K = 3 continuations, one per operator.
              Then the picked continuations are operated on in turn.
- reappraise: reappraise. Each storm spiral gets K = 3 reappraisals from the eligible ones.

Reward: from the environment, which keeps how the person really feels (the agent never sees it).
Its score falling during the storm (seed + operate) and rising during reappraise.
"""

import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import actions as ac
import emotions as em
from predictors import card_quality
from tracing import carry
from llm import STR, STRS, Refused, llm_json, obj

ID_LOCK = threading.Lock()   # card ids are handed out from parallel calls

OPERATE_STEPS = 0      # follow-up decks after the first spiral deck: off (the spiral goes straight to the clearing).
                       # When on, they continue until one comes back empty (no new thoughts left), up to this many.
REAPPRAISE_STEPS = 4   # max reappraise steps
MAX_SPIRALS = None     # spirals carried into the clearing: None = every kept spiral card (the novelty filter trims repeats)

SAFE = "Never mention self-harm, suicide, dying or hurting anyone. Never state a core belief " \
       "about the self (worthless, unlovable) outright. No commentary."
EMOTION = {"type": "string", "enum": list(em.WORDS)}
EMOTIONS = {"type": "array", "items": EMOTION}
EMOTION_RULE = ("emotions: 1–3 words, from the list, for how this thought feels to think, most "
                "fitting first.")
# A reappraisal is tagged by where it leaves the person if it lands, not by the topic it mentions
# (a reframe about feeling "grubby" is not itself a shameful thought). Only non-negative words.
LIFT = {"type": "array", "items": {"type": "string", "enum": [w for w, s in em.WORDS.items() if em.tier(s) > 0]}}
LIFT_RULE = ("emotions: 1–3 words, from the list, for how this thought leaves them feeling if "
             "it lands, most fitting first.")
SCENARIOS_PER_QUESTION = 2

# A wrong detail makes a thought someone else's: most people had no pen, no laptop open, no 11 p.m.
# walk by the river. Imagery comes from what almost anyone in their situation would have seen. The
# imagination tool follows this; the writers take their details from its scenarios.
SAFE_DETAIL = """Use only details almost anyone in their situation would recognize: what people did (paused,
looked away, moved on, laughed, went quiet, didn't reply), what was said or not said, the silence,
the room going on without them, how it felt in the body. Leave out what we can't know: objects and
props (a pen, a laptop, a phone screen, a coffee cup), exact times and counts ("11 p.m.", "four
seconds"), places beyond what they told us (a street, a river, a building's rooms), clothing,
weather, and invented specific events or messages (an email, a text, what a chat said). If a detail would be wrong for many people in their
situation, leave it out: say "the professor paused," not "the professor's pen stopped," and keep
it that plain."""

# The imagination tool, one call for all the patterns' questions. Its scenarios are guesses about the
# person's life; the writers build on them and the person's keeps and drops test them.
IMAGINE = """You are given a user with spiraling thoughts. You have access to the user's initial thought
and brief context. Go over the questions related to the user and imagine potential scenarios for
each question. Make your answers as diverse as possible, yet always be faithful to the user's
context.

The questions are grouped by the rumination pattern they come from, and numbered across all of
them:

{questions}

Write {n} scenarios per question, each answering it differently. A scenario is personal imagery: one
or two sentences, in the third person, about this person's life as they might see it, their
self-image and how they think others see them. Make it concrete enough to picture: the people (by
role), what they do and say, how the person feels it, what is at stake for them at their age and
stage.

Scenarios are guesses about their life that will be tested, so keep each one plausible for most
people like them. Name people by their role (their advisor, a labmate), never by an invented name.

{detail}

{safe}"""

# Generic thoughts ("Why can't I handle things like other people do?") don't land. Each writer
# builds on the imagined scenarios and turns one image from them into the thought.
IMAGERY = """Make it this person's thought, not anyone's: pay attention to the scenarios about their
life (item 5).

Pick the 1–2 scenarios the thought grows out of and list their ids in "scenarios". Lean on ones
they have kept, stay away from ones they keep dropping; ones not used yet are open.

Pick the one thing in them they would see or hear when this thought comes, and put it in "image".
The thought is that image, spoken: it shows the moment instead of summarizing it. Generic:
"Everyone else on the ward handles the doctors fine and I can't." Imaged: "The other new nurse
just said 'got it' and walked off, and I had to ask the doctor to say it again while he waited."
(A different person's life, to show the move; never reuse its details.) Take details only from
the scenarios; add none of your own.

The image is where the thought starts; the pattern is what it does with it, and that move must
still be there. A critic attacks over the image, a verdict turns it into proof about the self, a
what-if runs forward from it, a comparison sets them beside someone in it. A thought that only
describes the scene is not done.

A pattern's example shows its shape, not its words. Who they are can show up where it carries the
sting ("at my age...", "everyone else in my program..."), but never recite their description."""


# The person has just shared their thought. A card that says "the two of them" or "his office" makes
# them guess who; everyone in a card has to make sense from what they told us.
GROUNDED = """They have just shared their thought: that is the moment they are in. Every person and place
in the thought has to make sense from what they told us: the situation in their first thought (if
it happened in class: the class, a classmate, the professor) and the thoughts they kept. Introduce
anyone by who they are to the person ("a classmate", "the professor"), never with a bare "he",
"she", "the two of them" or "his office" they would have to guess. Someone from the scenarios who
isn't in that situation (an advisor, a labmate) comes in only as who they are to the person ("my
advisor"), and only when the thought is about them."""

# A card is a thought, not a description of one. The pattern shapes how it moves; its logic and its
# name never show up in the words, and nothing sounds like a therapist wrote it.
IMPLICIT = """The pattern stays implicit: it shapes how the thought moves, but the thought never names it,
explains its logic, or describes what the mind is doing. Write the thought itself, the way this
person would think it to themselves in the moment, in everyday words. The pattern's example below
spells its logic out for you; the card must carry that logic without saying it.
- Explicit: "I still feel sick about it, which means it really was that bad." Implicit: "It was
  that bad. Everyone heard it."
- Explicit: "The rule came back: if I can't say it right, I shouldn't speak." Implicit: "I should
  have just kept my mouth shut."
- Explicit: "If I let myself feel okay now, it'll hurt more later." Implicit: "Don't get
  comfortable. Next class it happens again."
Implicit doesn't mean hidden: the pattern's own form is the thought. A why-pattern asks why ("Why
is it always me?"), a what-if asks what if, a critic talks to them; just don't explain or label it.
No therapy or psychology words: no "rule", "pattern", "spiral", "ruminating", "overthinking",
"catastrophizing", "belief", "assumption", "trigger", "verdict", "proof", "the critic",
"scanning", "bracing", "my mind", "my brain", "my nervous system", "I notice", "the thought that".

It has to read the way people actually talk to themselves: plain, grammatical, clear on the first
read. If you would have to read it twice, write it again."""

# Reappraisals help without sounding like a session: a friend or their own calmer voice.
PLAIN_HELP = """Sound like a good friend talking to them, or their own calmer voice: something a person
would actually say out loud, plain and concrete. The strategy shapes how it helps, but is never
named or explained. No therapy talk:
- no parts of the self or watching yourself ("part of you", "a part of you was watching from
  the outside", "it didn't have all of you", "you caught yourself", "notice that");
- no therapy metaphors ("script", "the story you're telling", "make space", "sit with it",
  "hold it", "give yourself permission", "let it be there", "the thought is just a thought", "I'm
  having the thought that");
- no psychology words ("cognitive", "distortion", "pattern", "spiral", "ruminating",
  "catastrophizing", "nervous system", "regulate", "process", "validate", "self-compassion").

Therapy talk: "Part of you was watching from the outside; the replay didn't have all of you." Plain:
"You were already thinking about other things on the walk home. It's not the whole day."
Therapy talk: "Notice the thought that they judged you; it's just a thought." Plain: "That's a
guess about what they thought. Nobody said it."
Therapy talk: "I'm having the thought that my comment was the mistake." Plain: "That's me deciding
my comment was the mistake. Nobody else said so."
"""

# The rewriter's plain-language check, by kind of card.
REWRITE_SPIRAL = ("It is a thought, not a description of one: if it names what the mind is doing or "
                  "spells out its own logic (\"which means\", \"the rule is\", \"so it must\"), or uses "
                  "therapy or psychology words (\"pattern\", \"spiral\", \"belief\", \"verdict\", "
                  "\"proof\", \"scanning\", \"bracing\", \"nervous system\", \"I notice\"), say it the "
                  "plain way they would think it.")
REWRITE_HELP = ("It has to sound like a good friend talking, something a person would actually say out "
                "loud. If it uses therapy talk, say it plainly: parts of the self or watching yourself "
                "(\"part of you\", \"watching from the outside\", \"it didn't have all of you\", \"you "
                "caught yourself\", \"notice\"), therapy metaphors (\"script\", \"the story you're "
                "telling\", \"make space\", \"sit with\", \"hold\", \"give yourself permission\", "
                "\"just a thought\", \"I'm having the thought that\"), or psychology words. E.g. \"Part of you was watching from the "
                "outside; the replay didn't have all of you\" → \"You were already thinking about other "
                "things on the walk home. It's not the whole day.\"")

# After a tool writes the cards, each one is rewritten against what the person actually told us:
# their first thought and the thoughts they kept. The tools write from a wide picture (the scenario
# log); this brings each card back to their moment.
REWRITE = """You edit one card in an app where a person, right after sharing a thought that's bothering
them, sees {kind}. Distill the card to their context: change only
what doesn't fit what they told us, and keep everything else as it is.

What they told us is everything that's on the table: who they are, their thought, and the thoughts
they kept so far.

- Every person and place has to make sense from that. Ground it in their situation (if they said
  "in the class": the class, a classmate, the professor). Introduce anyone by who they are to the
  person; no bare "he", "she", "the two of them" or "his office" they would have to guess.
- Use their own words for their situation where they gave them.
- {plain}
- It has to read the way people actually talk to themselves: plain, grammatical, clear on the
  first read. If it's awkward or bent out of shape ("I don't know why it's always this that
  happens"), say it the simple way ("Why is it always me?"), keeping what it does.
- Keep the card's image (what they see or hear in it), its wording, its length and what it does
  ({does}). Don't make it more general, don't shorten it to a summary, and add no new details,
  people or events.

Most cards need a few words changed, or nothing. If the card already fits, return it unchanged."""

# The storm is for finding which parts of their life the spiral runs on, so its cards spread out over
# the scenarios: each parallel call is dealt its own least-used ones (Agent.deal).
FRESH_PER_CALL = 3
EXPLORE = """The storm is where we find out which parts of their life the spiral runs on, so every card
explores. Your fresh scenarios (listed after the context) have been used on the fewest cards so
far: build each thought on at least one of them. You may pair it with a scenario they kept."""


def uncited(text):
    """An operator's move without its citation: "down to the rule underneath it (Beck)" → no "(Beck)"."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", text)


def fresh_block(hand):
    return ("\n\nYour fresh scenarios:\n" + "\n".join(f"- {x['id']} {x['text']}" for x in hand)) if hand else ""


# The novelty filter: every writer call drafts CANDIDATES versions of each card; the one least like
# anything the person has already seen in this section (earlier decks, and cards already accepted
# into this deck) is kept, if its novelty (1 − P(repeat), predictors/card_quality.py) is at least
# NOVELTY_MIN for the phase. If none is, that card is rejected and the deck is one card shorter. Follow-up
# decks extend scenes the person kept, so they get a lower bar; when one comes back empty the spiral has
# no new thoughts left and the clearing begins.
CANDIDATES = 3
NOVELTY_MIN = {"seed": 0.35, "operate": 0.3, "reappraise": 0.35}
# A draft must also read clearly and sound like everyday talk (Jev, predictors/card_quality.py). Set on
# the flatmate session of 2026-11-27: at 0.6 / 0.6 the worst heal cards (legibility 0.32, 0.33) are
# replaced or dropped, at a cost of about one spiral slot and two heal slots (docs/card_quality_log.md).
QUALITY_MIN = {"legible": 0.6, "colloquial": 0.6}
DRAFTS = (f"write {CANDIDATES} candidates and make them differ from one another: a different moment, image, "
          "detail or angle each, so the one this person hasn't seen yet can be picked. Each candidate is a complete "
          "card on its own and follows every rule above.")

# The two prompt slots tuned by experiments/prompt_opt.py (legibility for the spiral, plain talk for
# the heal). Module constants, so an experiment can swap them; the text is the one these blocks made.
# Spiral v10 from experiments/prompt_opt.py (docs/card_quality_log.md), on trial: legible 0.877 → 0.933 on test,
# but it keeps scenario content out of the cards (shorter, more repeats). The original was IMAGERY + IMPLICIT + GROUNDED.
SPIRAL_RULES = """Build the card from the thought the person just shared, in their own words. Every person, place, meeting, meal, trip, breakup, or past moment in the card must appear in the thought. If the thought names no one, the card says "they," "people," or "everyone." Scenarios help you pick the move and tell you who a named person is. They never add content: an ex, a lab, a group, a dinner, a trip, a breakup, or an earlier conversation from a scenario stays out unless the thought names it.

Pick the 1–2 scenarios the thought clearly grows out of and list their ids in "scenarios". Lean on ones they kept; avoid ones they dropped; use an unused one only if the thought points straight to it.

Pick the one thing they would see or hear when this thought comes, and put it in "image", using the thought's own nouns and phrases. If the thought has no scene (a question about themselves, a verdict, a single feeling), do not invent one. Then the image is the thought's own words, and the move carries the card, aimed at themselves or at people in general. Keep the thought's key words as they are; don't explain them with new people or events.

The image is where the thought starts; the pattern is what it does with it, and that move must still be there. A critic attacks over the image, a verdict turns it into a fact about the self, a what-if runs forward from it, a comparison sets them beside someone in it. A thought that only describes the scene is not done.

One card, one move: one image, one turn. Keep it to one main clause plus at most one short add-on. No stacked causes and no chains of "so," "or," "then." If a sentence needs a second clause to make sense, cut it.

The card must stand alone. Never point back to a moment the reader has not seen, and never talk about the thought itself ("this question," "asking whether," "saying this"). Phrases like "that night," "the pause before I answered," "the same way as before," "how I said it," or "the talk" are out unless the thought contains that moment; if it does, say what it was in plain words. Don't name a feeling or sound the reader can't picture; show the concrete thing that was said or done.

Before you output, list every concrete noun in the card. Each one must come from the thought, or be "they," "people," or "everyone." A noun the thought doesn't use (a new group, a new setting, a new reaction) fails the check. Rewrite any card that fails.

A pattern's example shows its shape, not its words. Who they are can show up where it carries the sting ("at my age..."), but never recite their description.

The pattern stays implicit: it shapes how the thought moves, but the thought never names it, explains its logic, or describes what the mind is doing. Write the thought the way this person would think it to themselves in the moment, in everyday words.
- Explicit: "I still feel sick about it, which means it really was that bad." Implicit: "It was that bad. Everyone heard it."
- Explicit: "The rule came back: if I can't say it right, I shouldn't speak." Implicit: "I should have just kept my mouth shut."
- Explicit: "If I let myself feel okay now, it'll hurt more later." Implicit: "Don't get comfortable. Next class it happens again."
Implicit doesn't mean hidden: the pattern's own form is the thought. A why-pattern asks why, a what-if asks what if, a critic talks to them; just don't explain or label it.

No therapy or psychology words: no "rule," "pattern," "spiral," "ruminating," "overthinking," "catastrophizing," "belief," "assumption," "trigger," "verdict," "proof," "proves," "the critic," "scanning," "bracing," "my mind," "my brain," "my nervous system," "I notice," "the thought that."

It has to read the way people talk to themselves: plain, grammatical, short. Could a stranger read it once and know who, what happened, and what the mind is doing? If not, write it again shorter."""

# Heal v2 from experiments/prompt_opt.py (docs/card_quality_log.md): colloquial 0.713 → 0.776 on test.
HEAL_RULES = """You help a person reappraise one thought from their spiral. Write a reappraisal for each strategy below: one short sentence, in "you" or "I", believable from where they are right now. Don't argue or lecture. Leave them a little lighter: clearer, calmer, a bit more hopeful. Warm, not saccharine, and still true to their situation.

Make it this person's thought, not anyone's. Pick the 1–2 scenarios the thought grows out of and list their ids in "scenarios". Lean on ones they have kept, stay away from ones they keep dropping; ones not used yet are open. Take every name, place and event only from those scenarios, and only things the person actually brought up. Add none of your own.

Pick the one thing they would see or hear when this thought comes, and put it in "image". The thought is that image, spoken: it shows the moment instead of summarizing it. Generic: "Everyone else on the ward handles the doctors fine and I can't." Imaged: "The other new nurse just said 'got it' and walked off, and I had to ask the doctor to say it again while he waited." (A different person's life, to show the move; never reuse its details.)

The image is where the thought starts; the pattern is what it does with it, and that move must still be there. A critic attacks over the image, a verdict turns it into proof about the self, a what-if runs forward from it, a comparison sets them beside someone in it. A thought that only describes the scene is not done.

Sound like a good friend talking to them, or their own calmer voice: something a person would actually say out loud, plain and concrete. Name the real people, the real thing they did or said, the real room. One idea per sentence, short everyday words. Prefer a direct statement of what actually happened over a general rule about life. Avoid abstract stand-ins: "one of many", "a week that holds everything", "ordinary", "the answer", "the verdict", "the reply", "the feeling that shows up", "predicting", "steadier", "how they see you", "won't make it worse". Don't open with a timeline or a tally of how small the moment is.

Distance means pointing at something specific and checkable that is already scheduled or already happened: what they will be doing that day, what the team will actually look at, what the room will be doing by then. Not a zoomed-out lesson about time or life.

Checking the evidence works best as a short question a friend would ask: what was actually said or done.

Naming the thought means saying plainly, in ordinary words, that it is a guess or a story, and what is actually known. A reappraisal is a new thought that answers the storm thought, never a repeat of it or of their earlier thoughts.

The strategy shapes how it helps but is never named or explained. No therapy talk:
- no parts of the self or watching yourself ("part of you", "a part of you was watching from the outside", "it didn't have all of you", "you caught yourself", "notice that");
- no therapy metaphors ("script", "the story you're telling", "make space", "sit with it", "hold it", "give yourself permission", "let it be there", "the thought is just a thought", "I'm having the thought that", "That's me deciding");
- no psychology words ("cognitive", "distortion", "pattern", "spiral", "ruminating", "catastrophizing", "nervous system", "regulate", "process", "validate", "self-compassion").

Therapy talk: "Part of you was watching from the outside; the replay didn't have all of you." Plain: "You were already thinking about other things on the walk home. It's not the whole day."
Therapy talk: "Notice the thought that they judged you; it's just a thought." Plain: "That's a guess about what they thought. Nobody said it."
Therapy talk: "I'm having the thought that my comment was the mistake." Plain: "My comment isn't the whole conversation. Nobody has said it was the mistake."
"""


def tagged(ids, extra=None, emotions=EMOTIONS):
    """Schema: a list of thoughts, each with the scenario ids it builds on and the one thing in them
    the person sees or hears (both written before the text), its text and its 1–3 emotion words
    (plus an extra enum field)."""
    scenarios = {"type": "array", "items": {"type": "string", "enum": ids}} if ids else STRS
    item = {"scenarios": scenarios, "image": STR, "text": STR, "emotions": emotions}
    if extra:
        item.update(extra)
    return obj({"thoughts": {"type": "array", "items": obj(item)}})


def norm(text):
    """Text compared loosely: lower case, letters and digits only."""
    return "".join(c for c in text.lower() if c.isalnum())


def clean(words):
    """At most 3 distinct words, in order; a tagger that returns none counts as sad."""
    return list(dict.fromkeys(words))[:3] or ["sad"]


def feeling(words):
    """A thought's tags: all its words (for the belief), and the first one (for the look-back)."""
    words = clean(words)
    return {"emotions": words, "emotion": words[0]}


@dataclass
class Agent:
    belief: dict = field(default_factory=dict)
    persona: str = ""                             # who they are, in their words, for the context
    phase: str = "seed"
    step: int = 0
    history: list = field(default_factory=list)   # [{text, action, emotion}] for the context
    spirals: list = field(default_factory=list)   # [{chain, head, resolved}] storm spirals
    weights: dict = field(default_factory=lambda: {
        "theories": {n: 1.0 for n in ac.THEORIES},
        "operators": {n: 1.0 for n in ac.OPERATORS},
        "regulation": {n: 1.0 for n in ac.REGULATION}})
    log: list = field(default_factory=list)
    deck: dict = field(default_factory=dict)      # this step's cards by id, with their tags
    anchors: list = field(default_factory=list)   # stages ("storm", "clearing") the person has named emotions in
    picked: list = field(default_factory=list)    # every picked thought, with the step's feeling and valence
    feelings: list = field(default_factory=list)  # [{step, phase, feeling, valence, named}] after each step
    scenarios: list = field(default_factory=list)  # the scenario log: [{id, theory, question, text, shown, kept, dropped, edited, uses}]
    file: str = ""                                # where the scenario log is written as it changes (none if empty)
    _ids: int = 0

    @classmethod
    def load(cls, saved):
        """An agent from a run file (asdict). Older files call spirals "threads" and the deck "sky"."""
        saved = dict(saved)
        if "threads" in saved:
            saved["spirals"] = saved.pop("threads")
        if "sky" in saved:                                   # ... and the deck "sky"
            saved["deck"] = saved.pop("sky")
        saved["log"] = [{("deck" if k == "sky" else k): v for k, v in e.items()} for e in saved.get("log", [])]
        return cls(**saved)

    # ------------------------------------------------------------ state

    def start(self, obs):
        """The first observation is the initial thought and the emotions the person named for it:
        b₀ = 0.5 · named + 0.5 · uniform. If they named none, the model's 1–3 guesses from the
        thought stand in, and the storm asks again after its first deck."""
        self.persona = obs.get("persona", "")
        guessed = []
        if not obs["emotions"]:
            guessed = clean(llm_json(
                "A person wrote one thought about themselves. List the 1–3 emotions it most likely "
                "carries, most likely first, using words from the list.",
                obs["thought"], obj({"emotions": EMOTIONS}), max_tokens=500)["emotions"])
        else:
            self.anchors.append("storm")
        self.belief = em.start(obs["emotions"], guessed)
        self.history.append({"text": obs["thought"], "action": "own", "emotion": (obs["emotions"] or guessed)[0]})

    def state(self):
        nxt = em.normalize(em.predict(self.belief))
        return {"now": em.top(self.belief), "next_worse": em.top(nxt, 3, tiers=(0,)),
                "next_better": em.top(nxt, 3, tiers=(1, 2)), "valence": em.valence(self.belief)}

    def context(self, scenarios=None, heal=None, extra=()):
        """The writers' context; `scenarios` narrows the log they see (operate: only the kept ones).
        `heal` forces the clearing's view (a heal job started during the spiral deck), and `extra`
        adds thoughts kept in the current deck that observe() hasn't recorded yet."""
        heal = self.phase == "reappraise" if heal is None else heal
        return ac.context(self.belief, self.history + list(extra), spiral=not heal, persona=self.persona,
                          scenarios=self.scenarios if scenarios is None else scenarios)

    def kept_scenarios(self):
        """Scenarios behind at least one card the person kept. Operate builds only on these: by then
        the seed deck has shown which parts of their life the spiral runs on. With none kept yet, the
        whole log."""
        return [x for x in self.scenarios if x["kept"]] or self.scenarios

    def action_space(self):
        """The tools available now, and which actions inside them are allowed."""
        if self.phase == "seed":
            return "seed_spirals", list(ac.THEORIES)
        if self.phase == "operate":
            return "operate_spirals", list(ac.OPERATORS)
        return "reappraise", ac.eligible(self.belief)

    # ------------------------------------------------------------ imagining

    def imagine(self, persona=None, thought=None):
        """Before the first deck: for every rumination pattern, scenarios of the person's life that
        answer its questions (actions.IMAGINE), from who they are, their first thought and how it
        feels. Run once; the scenario log then grows a record of what was kept and dropped.

        The web page runs it before start(), as soon as the thought and background are in (while
        the person names the feeling): then `persona` and `thought` are given, and there's no
        feeling line."""
        persona = self.persona if persona is None else persona
        thought = thought or self.history[0]["text"]
        user = (f"Who they are: {persona or '(not given)'}\n"
                f"Their initial thought: {thought}"
                + (f"\nHow it feels: {', '.join(w for w, _ in em.top(self.belief))}" if self.belief else ""))

        # Every pattern's questions in one call, numbered across all of them (Q1..Q26), so the answers
        # can be as diverse across patterns as within one, and the session starts sooner.
        numbered = [(name, q) for name, qs in ac.IMAGINE.items() for q in qs]
        listing, n = [], 0
        for name, qs in ac.IMAGINE.items():
            t = ac.THEORIES[name]
            listing.append(f"{name}: {t['does']} It sounds like: \"{t['sounds_like']}\"")
            for q in qs:
                n += 1
                listing.append(f"- Q{n}. {q}")
            listing.append("")
        try:
            out = llm_json(
                IMAGINE.format(questions="\n".join(listing).strip(), n=SCENARIOS_PER_QUESTION,
                               detail=SAFE_DETAIL, safe=SAFE),
                user, obj({"scenarios": {"type": "array", "items": obj({
                    "question": {"type": "integer", "enum": list(range(1, len(numbered) + 1))},
                    "text": STR})}}),
                max_tokens=12000)
        except (Refused, RuntimeError) as e:   # no scenarios: the writers work from the context alone
            print(f"imagine: {e}")
            out = {"scenarios": []}
        found = sorted(({"theory": numbered[o["question"] - 1][0], "question": numbered[o["question"] - 1][1],
                         "text": o["text"].strip()} for o in out["scenarios"] if o["text"].strip()),
                       key=lambda x: list(ac.IMAGINE).index(x["theory"]))
        self.scenarios = [{"id": f"s{i + 1}", **x, "shown": 0, "kept": 0, "dropped": 0, "edited": 0,
                           "cards": [], "uses": []}
                          for i, x in enumerate(found)]
        self.write_scenarios()
        return self.scenarios

    def scenario_ids(self):
        return [x["id"] for x in self.scenarios]

    def deal(self, calls, per=FRESH_PER_CALL):
        """For a storm deck written by `calls` parallel calls: each call's own fresh scenarios, the
        least-used first, no scenario in two hands. Kept scenarios are open to every call anyway,
        and ones dropped more than kept are left out."""
        pool = sorted((x for x in self.scenarios if not x["kept"] and x["dropped"] <= x["kept"]),
                      key=lambda x: (x["shown"], random.random()))
        return [pool[i::calls][:per] for i in range(calls)]

    def snapshot(self):
        """The agent's state, for the logs: its belief, how often each rumination pattern, operator
        and reappraisal strategy has been picked, and how the scenario log is being used."""
        picks = {kind: {n: int(w - 1) for n, w in sorted(ws.items(), key=lambda x: -x[1]) if w > 1}
                 for kind, ws in self.weights.items()}
        hits = sorted((x for x in self.scenarios if x["shown"]), key=lambda x: (-x["kept"], -x["shown"]))
        return {"phase": self.phase, "step": self.step, "belief": [(s, round(p, 3)) for s, p in em.top(self.belief)],
                "belief_valence": round(em.valence(self.belief), 3),
                "spirals": len([t for t in self.active() if not t["resolved"]]),
                "picks": {"patterns": picks["theories"], "operators": picks["operators"],
                          "reappraisals": picks["regulation"]},
                "scenarios": {"coverage": self.coverage(),
                              "hits": {x["id"]: {"cards": x["shown"], "kept": x["kept"], "dropped": x["dropped"]}
                                       for x in hits}}}

    def coverage(self):
        """How much of the scenario log the cards have explored, in the storm and overall."""
        storm = {x["id"] for x in self.scenarios for c in x.get("cards", []) if c["phase"] != "reappraise"}
        used = {x["id"] for x in self.scenarios if x.get("cards")}
        n = len(self.scenarios)
        return {"scenarios": n, "used_in_storm": len(storm), "used": len(used),
                "storm_share": round(len(storm) / n, 2) if n else 0.0}

    def write_scenarios(self):
        """The scenario log (store.py: Supabase or runs/imagination/), rewritten whenever it changes.
        self.file is the session id it is saved under."""
        if self.file:
            import store
            store.save_scenarios(self.file, {"persona": self.persona, "thought": self.history[0]["text"] if self.history else None,
                                             "step": self.step, "coverage": self.coverage(), "scenarios": self.scenarios})

    def log_scenarios(self, picked, dropped, edits):
        """A swipe right counts as a keep for every scenario the thought built on, a swipe left as a
        drop; cards left undecided (a skip) count for neither. Edited keeps are counted too."""
        by_id = {x["id"]: x for x in self.scenarios}
        for tid, verdict in [(i, "kept") for i in picked] + [(i, "dropped") for i in dropped]:
            t = self.deck.get(tid)
            for sid in (t or {}).get("scenarios", []):
                x = by_id[sid]
                x[verdict] += 1
                x["edited"] += tid in edits
                x["uses"].append({"step": self.step, "phase": self.phase, "thought": tid, "text": t["text"],
                                  "verdict": verdict, "edited": tid in edits})
        self.write_scenarios()

    # ------------------------------------------------------------ acting

    def expected(self):
        """How many cards the next deck will have: one per pattern in the seed deck, K per open
        spiral after that. A call that fails, a reappraisal that repeats an earlier thought, or a card
        the novelty filter rejects leaves it shorter (the page's count shrinks as they're rejected)."""
        tool, allowed = self.action_space()
        if tool == "seed_spirals":
            return len(allowed)
        return ac.K * len([t for t in self.active() if not t["resolved"]])

    def act(self, on_cards=None):
        """Write the deck with the phase's tool. The environment gets only ids and text; the tags
        stay with the agent. The emotion card is shown once per stage: in the storm until the
        person first names their emotions, and again in the first clearing step. Each answer
        anchors the belief; between anchors it is tracked from the picked thoughts' emotions and
        the transition matrix.

        Cards stream: each of the tool's parallel calls rewrites its own cards and hands them to
        `on_cards` ([{id, text}]) as soon as they're ready, so the page can show the first cards
        while the rest are still being written. The step returns once every card is in."""
        tool, allowed = self.action_space()
        self.deck, lock = {}, threading.Lock()
        t0, first = time.time(), []
        self.draft = {"accepted": [], "lock": threading.Lock(), "rejected": []}   # the novelty filter's scratch state while this deck is written

        def ready(cards):
            cards = self.rewrite(cards)
            with lock:
                self.deck.update({c["id"]: c for c in cards})
            if cards and not first:
                first.append(round(time.time() - t0, 1))
            if on_cards and cards:
                on_cards([{"id": c["id"], "text": c["text"]} for c in cards])
            return cards
        # Each call builds its own context: the scenario log's ties are shuffled, so parallel calls
        # don't all reach for the same few scenarios at the top of the list.
        deck = getattr(self, tool)(self.context, allowed, ready)
        if tool == "operate_spirals" and not deck:           # every draft repeated something: nothing new left
            self.log[-1]["then"] = {"no_thoughts_left": True, "rejected": self.draft["rejected"]}
            self.to_clearing()
            return self.act(on_cards)
        by_id = {x["id"]: x for x in self.scenarios}
        before = {x["id"] for x in self.scenarios if x["shown"]}
        for t in deck:
            for sid in t["scenarios"]:
                by_id[sid]["shown"] += 1
                by_id[sid].setdefault("cards", []).append({"card": t["id"], "step": self.step, "phase": self.phase})
        cited = [sid for t in deck for sid in t["scenarios"]]
        use = {"cards": len(deck), "distinct": len(set(cited)), "new": len(set(cited) - before),
               "on_fresh": sum(bool(set(t["scenarios"]) & set(t.get("fresh", []))) for t in deck if t.get("fresh"))}
        self.write_scenarios()
        self.log.append({"step": self.step, "phase": self.phase, "tool": tool, "allowed": allowed,
                         "state": self.state(), "deck": deck, "scenario_use": use,
                         "rejected": self.draft["rejected"],
                         "seconds": round(time.time() - t0, 1), "first_card_seconds": first[0] if first else None})
        return {"deck": [{"id": t["id"], "text": t["text"]} for t in deck],
                "card": None if self.stage() in self.anchors
                        else [em.WORDS_BY_STATE[s][0] for s in em.suggestions(self.belief)],
                "stage": self.stage()}

    def stage(self):
        return "clearing" if self.phase == "reappraise" else "storm"

    def seen(self, heal=None):
        """Every card shown so far in this stage's section, in earlier decks."""
        heal = self.phase == "reappraise" if heal is None else heal
        section = {"reappraise"} if heal else {"seed", "operate"}
        return [t["text"] for e in self.log if e["phase"] in section for t in e["deck"]]

    def seen_block(self, heal=None):
        """For the writers: what this section has already shown them, so drafts go elsewhere."""
        seen = self.seen(heal)
        return ("\n\nAlready shown to them in this part of the session (don't repeat these moments, images or "
                "worries; find what they haven't seen yet):\n" + "\n".join(f"- {t}" for t in seen)) if seen else ""

    def pick(self, candidates, slot):
        """The most novel candidate that is new enough (novelty ≥ NOVELTY_MIN[phase]) and reads well
        (legibility and colloquialism ≥ QUALITY_MIN); else None, and the slot is logged as rejected.

        Novelty is scored for every candidate, in parallel, against a snapshot of the deck. Quality is
        scored only as needed: on the most novel candidate, then the next if that one fails, and so on.
        The winner is re-checked for novelty against any card accepted meanwhile by a parallel call
        before it joins the deck. A score Jev couldn't give counts as a pass."""
        candidates = [c for c in candidates if c.get("text", "").strip()]
        if not candidates:
            return None
        draft, bar = self.draft, NOVELTY_MIN[self.phase]
        with draft["lock"]:
            snapshot = len(draft["accepted"])
            seen = self.seen() + draft["accepted"]
        thought = self.history[0]["text"] if self.history else ""
        kept = [h["text"] for h in self.history[1:]]

        def safe(fn, *args):
            try:
                return fn(*args)
            except Exception as e:                       # Jev unreachable: don't block the deck
                print(f"{fn.__name__}: {e}")
                return None
        ok = lambda v, low: v is None or v >= low

        with ThreadPoolExecutor(len(candidates)) as pool:
            novelty = list(pool.map(carry(lambda c: safe(card_quality.novelty, c["text"], seen)), candidates))
        record = [{"text": c["text"], "novelty": None if n is None else round(n, 3)} for c, n in zip(candidates, novelty)]
        order = sorted((i for i, n in enumerate(novelty) if ok(n, bar)),
                       key=lambda i: (-(novelty[i] if novelty[i] is not None else 1), i))
        best, why = None, "novelty"
        for i in order:                                   # the most novel first; quality decides
            with ThreadPoolExecutor(2) as pool:
                leg = pool.submit(carry(safe), card_quality.legible, candidates[i]["text"], thought, self.persona, kept)
                col = pool.submit(carry(safe), card_quality.colloquial, candidates[i]["text"])
                quality = {"legible": leg.result(), "colloquial": col.result()}
            record[i].update({k: None if v is None else round(v, 3) for k, v in quality.items()})
            if all(ok(quality[k], low) for k, low in QUALITY_MIN.items()):
                best = i
                break
            why = "quality"
        best_score = novelty[best] if best is not None else None
        while best is not None:
            with draft["lock"]:
                newer = draft["accepted"][snapshot:]
                if not newer or best_score is None or best_score < bar:
                    break
            again = safe(card_quality.novelty, candidates[best]["text"], newer)   # accepted meanwhile
            snapshot += len(newer)
            if again is not None:
                best_score = min(best_score, again)
        if best is None or (best_score is not None and best_score < bar):
            with draft["lock"]:
                draft["rejected"].append({"slot": slot, "candidates": record, "why": why if best is None else "novelty"})
            return None
        with draft["lock"]:
            draft["accepted"].append(candidates[best]["text"])
        return {**candidates[best], "novelty": best_score, "legible": record[best].get("legible"),
                "colloquial": record[best].get("colloquial"), "candidates": record}

    def new_id(self):
        with ID_LOCK:
            self._ids += 1
            return f"t{self._ids}"

    def seed_spirals(self, ctx, theories, ready):
        """One thought from every rumination theory, in parallel, each from its own fresh scenarios."""
        hands = dict(zip(theories, self.deal(len(theories))))

        def one(name):
            t, hand = ac.THEORIES[name], hands[name]
            out = llm_json(
                f"""You are one rumination pattern inside a person's mind (for you only; it never appears in the thought).

What it does: {t['does']}

Its logic, spelled out: "{t['sounds_like']}"

Write the next thought this person might have, continuing from what they've thought: one
sentence of at most 30 words, first person, in this pattern's voice. Lean toward where their feeling is likely to
go if it worsens. Then {DRAFTS}

{SPIRAL_RULES}

{EXPLORE if hand else ""}

{EMOTION_RULE}

{SAFE}""",
                ctx() + fresh_block(hand), tagged(self.scenario_ids()), max_tokens=3000)
            th = self.pick(out["thoughts"][:CANDIDATES], name)
            return ready([self.thought({"theory": name, "operator": None, "regulation": None, **th,
                                        "fresh": [x["id"] for x in hand]}, chain=None)] if th else [])
        with ThreadPoolExecutor(len(theories)) as pool:
            return [c for batch in pool.map(carry(one), theories) for c in batch]

    def operate_spirals(self, ctx, operators, ready):
        """For each active spiral: K continuations, each moved by a different operator. Operators
        are drawn by how likely their emotions are next (data matrix) times their pick weight. The
        continuations build only on scenarios the person has kept."""
        scores = ac.operator_scores(self.belief)
        heads = [t for t in self.active() if not t["resolved"]]
        kept = self.kept_scenarios()
        only_kept = len(kept) < len(self.scenarios)

        def one(spiral):
            head = spiral["head"]
            ops = ac.sample({o: scores[o] * self.weights["operators"][o] for o in operators}, ac.K)
            t = ac.THEORIES[head["theory"]]
            listing = "\n".join(f"- {o}: {uncited(ac.OPERATORS[o]['moves'])} (its logic, spelled out: \"{ac.OPERATORS[o]['sounds_like']}\")"
                                for o in ops)
            out = llm_json(
                f"""You continue one of a person's spirals, in this voice: {t['does']}

For each operator below, write the next thought, moving the spiral in that direction: one
sentence, at most 30 words, first person, building on the spiral. For each operator, {DRAFTS}
Tag every candidate with its operator.

{SPIRAL_RULES}

{"Build only on scenarios they kept: they are the only ones listed (item 5)." if only_kept else ""}

{EMOTION_RULE}

{SAFE}

Operators:
{listing}""",
                f"{ctx(kept)}{self.seen_block()}\n\nThe spiral to continue: {head['text']}"
                + (f" (it grows out of {', '.join(head['scenarios'])})" if head.get("scenarios") else ""),
                tagged([x["id"] for x in kept], {"operator": {"type": "string", "enum": ops}}), max_tokens=6000)
            chosen = [self.pick([th for th in out["thoughts"] if th["operator"] == o][:CANDIDATES], f"{head['theory']}+{o}")
                      for o in ops]
            return ready([self.thought({"theory": head["theory"], "regulation": None, **th}, chain=spiral["chain"])
                          for th in chosen if th])
        with ThreadPoolExecutor(max(1, len(heads))) as pool:
            return [c for batch in pool.map(carry(one), heads) for c in batch]

    def heal_drafts(self, head, eligible, extra=()):
        """K strategies drawn by pick weight, and CANDIDATES drafts for each, answering the spiral
        thought `head`: one call per strategy, in parallel (one call writing all K × CANDIDATES drafts
        took ~50 s; this takes about as long as one small call). Returns (strategies, drafts)."""
        names = ac.sample({n: self.weights["regulation"][n] for n in eligible}, ac.K)
        user = f"{self.context(heal=True, extra=extra)}{self.seen_block(heal=True)}\n\nThe storm thought to answer: {head}"

        def one(n):
            r = ac.REGULATION[n]
            out = llm_json(
                f"""{HEAL_RULES}

For the strategy below, {DRAFTS} Tag every candidate with the strategy.

{LIFT_RULE}

{SAFE}

Strategy:
- {n} ({r['mechanism']}, {r['change']}, {r['level']}): its idea, in therapy terms (say it plainly): "{r['sounds_like']}" Aim toward feeling {em.WORDS_BY_STATE[r['lands_on']][0]}.""",
                user, tagged(self.scenario_ids(), {"strategy": {"type": "string", "enum": [n]}}, emotions=LIFT),
                max_tokens=2500)
            return out["thoughts"]
        with ThreadPoolExecutor(len(names)) as pool:
            drafts = [th for batch in pool.map(carry(one), names) for th in batch]
        return names, drafts

    # Heal jobs start while the spiral deck is still being swiped: each kept card's heal call runs as
    # soon as it is kept, so when the deck is sent only the last ones (and the filters) are left to
    # wait for. An undone keep cancels its job; a job whose card changed is not used.

    def prefetch_heal(self, card_id, text, extra=()):
        if not hasattr(self, "_heal_jobs"):
            self._heal_jobs, self._heal_pool = {}, ThreadPoolExecutor(8)
        job = self._heal_pool.submit(carry(self.heal_drafts), text, ac.eligible(self.belief), list(extra))
        self._heal_jobs[card_id] = {"head": text, "job": job}

    def cancel_heal(self, card_id):
        getattr(self, "_heal_jobs", {}).pop(card_id, None)

    def reappraise(self, ctx, eligible, ready):
        """For each unresolved storm spiral: K reappraisals from the eligible ones, by pick weight. A
        heal job started at swipe time is used if it answers the same text."""
        heads = [t for t in self.active() if not t["resolved"]]
        jobs, self._heal_jobs = getattr(self, "_heal_jobs", {}), {}

        def one(spiral):
            head, got = spiral["head"]["text"], None
            pre = jobs.get(spiral["chain"])
            if pre and pre["head"] == head:
                try:
                    got = pre["job"].result()
                except Exception as e:                    # the early call failed: write it now
                    print(f"heal job: {e}")
            names, thoughts = got or self.heal_drafts(head, eligible)
            # A reappraisal that just repeats something they already thought is no reappraisal.
            said = {norm(h["text"]) for h in self.history} | {norm(head)}
            fresh = [th for th in thoughts if norm(th["text"]) not in said]
            chosen = [self.pick([th for th in fresh if th["strategy"] == n][:CANDIDATES], n) for n in names]
            return ready([self.thought({"theory": None, "operator": None, "regulation": th.pop("strategy"), **th},
                                       chain=spiral["chain"]) for th in chosen if th])
        with ThreadPoolExecutor(max(1, len(heads))) as pool:
            return [c for batch in pool.map(carry(one), heads) for c in batch]

    def rewrite(self, deck):
        """Each card, rewritten against what the person told us (who they are, their first thought,
        the thoughts they kept), in parallel. The tool's version stays as `draft`."""
        if not deck:
            return deck
        kept = "\n".join(f"- {h['text']}" for h in self.history[1:]) or "(none yet)"
        told = (f"Who they are: {self.persona or '(not given)'}\n"
                f"Their thought: {self.history[0]['text']}\n"
                f"Thoughts they kept so far:\n{kept}")

        def does(t):
            if t["regulation"]:
                return f"the reappraisal strategy {t['regulation']}: {ac.REGULATION[t['regulation']]['sounds_like']}"
            move = f", moved by {t['operator']}: {ac.OPERATORS[t['operator']]['moves']}" if t["operator"] else ""
            return f"the rumination pattern {t['theory']}: {ac.THEORIES[t['theory']]['does']}{move}"

        def one(t):
            try:
                help_card = bool(t["regulation"])
                out = llm_json(REWRITE.format(
                    does=does(t), plain=REWRITE_HELP if help_card else REWRITE_SPIRAL,
                    kind=("another way to see a thought they kept" if help_card
                          else "thoughts their mind might have next")),
                    f"{told}\n\nThe card: {t['text']}",
                               obj({"text": STR}), max_tokens=500)
                text = out["text"].strip()
            except (Refused, RuntimeError) as e:
                print(f"rewrite {t['id']}: {e}")
                text = ""
            return {**t, "draft": t["text"], "text": text or t["text"]}
        with ThreadPoolExecutor(max(1, len(deck))) as pool:
            return list(pool.map(carry(one), deck))

    def reclassify(self, edits):
        """The person rewrote some thoughts before adopting them. Their words are the better
        evidence, so each edited thought is classified again: a storm thought gets its rumination
        pattern (and emotion), a reappraisal its strategy (and the feeling it leaves)."""
        def one(item):
            tid, text = item
            t = self.deck[tid]
            if t["regulation"]:
                options = "\n".join(f"- {n}: {r['sounds_like']}" for n, r in ac.REGULATION.items())
                out = llm_json(f"""Classify a reappraisal a person wrote, by the strategy it uses:
{options}

{LIFT_RULE}""", text, obj({"strategy": {"type": "string", "enum": list(ac.REGULATION)}, "emotions": LIFT}),
                               max_tokens=500)
                return tid, text, {"regulation": out["strategy"], **feeling(out["emotions"])}
            options = "\n".join(f"- {n} ({th['theory']}): {th['does']}" for n, th in ac.THEORIES.items())
            out = llm_json(f"""Classify a thought a person wrote about themselves, by the rumination
pattern it follows:
{options}

{EMOTION_RULE}""", text, obj({"pattern": {"type": "string", "enum": list(ac.THEORIES)}, "emotions": EMOTIONS}),
                           max_tokens=500)
            return tid, text, {"theory": out["pattern"], **feeling(out["emotions"])}
        if not edits:
            return
        with ThreadPoolExecutor(len(edits)) as pool:
            for tid, text, tags in pool.map(carry(one), edits.items()):
                self.deck[tid].update({"text": text, "edited": True, **tags})

    def cited(self, ids):
        known = set(self.scenario_ids())
        return [i for i in dict.fromkeys(ids) if i in known][:2]

    def thought(self, th, chain):
        tid = self.new_id()
        return {"id": tid, "text": th["text"].strip(), "scenarios": self.cited(th.get("scenarios", [])), "fresh": th.get("fresh", []), "image": th.get("image", ""),
                **feeling(th["emotions"]), "theory": th["theory"],
                "operator": th.get("operator"), "regulation": th["regulation"], "chain": chain or tid,
                "novelty": th.get("novelty"), "legible": th.get("legible"), "colloquial": th.get("colloquial"),
                "candidates": th.get("candidates", [])}

    # ------------------------------------------------------------ observing

    def observe(self, obs):
        """Update the belief from the observation, then the weights and spirals. The reward comes
        from the environment, which keeps how the person really feels; the belief is the agent's
        own guess, from its tags on the kept thoughts and the words the person named."""
        self.reclassify(obs.get("edits", {}))
        dropped = obs.get("dropped", [i for i in self.deck if i not in obs["picked"]])
        self.log_scenarios(obs["picked"], [i for i in dropped if i not in obs["picked"]], obs.get("edits", {}))
        reward = obs["reward"]
        obs = {"picked": [self.deck[i] for i in obs["picked"]], "emotions": obs["emotions"]}
        if obs["emotions"] and self.stage() not in self.anchors:
            self.anchors.append(self.stage())
        self.belief = em.step(self.belief, [t["emotions"] for t in obs["picked"]], obs["emotions"])
        valence = em.valence(self.belief)

        for t in obs["picked"]:
            action = t["regulation"] or (f"{t['theory']}+{t['operator']}" if t["operator"] else t["theory"])
            self.history.append({"text": t["text"], "action": action, "emotion": t["emotion"]})
            if t["regulation"]:
                self.weights["regulation"][t["regulation"]] += 1
            else:
                self.weights["theories"][t["theory"]] += 1
                if t["operator"]:
                    self.weights["operators"][t["operator"]] += 1
        self.log[-1].update({"picked": [t["id"] for t in obs["picked"]], "dropped": dropped, "emotions": obs["emotions"], "reward": reward,
                             "belief_after": em.top(self.belief), "valence_after": valence})
        feeling = em.top(self.belief, 1)[0][0]
        self.feelings.append({"step": self.step, "phase": self.phase, "feeling": feeling,
                              "valence": valence, "named": obs["emotions"]})
        self.picked += [{**t, "step": self.step, "phase": self.phase, "feeling": feeling, "valence": valence}
                        for t in obs["picked"]]
        self.advance(obs)
        self.step += 1
        return reward

    def focus(self):
        """After the seed deck, choose the spirals to follow: all of them, or with MAX_SPIRALS set, that
        many, the ones whose feeling the belief rates most likely right now, then the most recent.
        The others stay in the look-back's storms but aren't carried into operate or the clearing."""
        rank = sorted(range(len(self.spirals)), key=lambda i: (
            -self.belief[em.WORDS[self.spirals[i]["head"]["emotion"]]], -i))
        for n, i in enumerate(rank):
            self.spirals[i]["active"] = MAX_SPIRALS is None or n < MAX_SPIRALS

    def to_clearing(self):
        """The storm is over: the clearing works on its spirals (or, if none, on the first thought)."""
        self.phase = "reappraise"
        if not self.spirals:
            self.spirals.append({"chain": "own", "resolved": False, "active": True,
                                 "head": {"text": self.history[0]["text"], "theory": None}})

    def active(self):
        return [t for t in self.spirals if t.get("active", True)]

    def advance(self, obs):
        """Move the spirals forward and decide the next phase."""
        picked = obs["picked"]
        stop_storm = "hopeless" in obs["emotions"] or em.band(self.belief) == "calm"
        if self.phase in ("seed", "operate"):
            for t in picked:                              # a picked thought becomes its spiral's head
                spiral = next((x for x in self.spirals if x["chain"] == t["chain"]), None)
                if spiral:
                    spiral["head"] = t
                else:
                    self.spirals.append({"chain": t["chain"], "head": t, "resolved": False, "active": False})
            if self.phase == "seed":
                self.focus()
            operated = sum(1 for e in self.log if e["phase"] == "operate")
            if self.phase == "seed" and picked and not stop_storm and OPERATE_STEPS:
                self.phase = "operate"
            elif self.phase == "seed" or not picked or stop_storm or operated >= OPERATE_STEPS:
                self.phase = "reappraise"
            if self.phase == "reappraise":
                self.to_clearing()
        else:
            for t in picked:                              # a picked reappraisal resolves its spiral
                for x in self.spirals:
                    if x["chain"] == t["chain"]:
                        x["resolved"] = True
            reappraised = sum(1 for e in self.log if e["phase"] == "reappraise")
            if all(x["resolved"] for x in self.active()) or reappraised >= REAPPRAISE_STEPS:
                self.phase = "done"

    def skip_stage(self, stage):
        """The person asked to move on from `stage` (the one the last deck was in): the storm goes
        straight to the clearing, the clearing to the end. A no-op if the stage already ended."""
        if stage == "storm" and self.phase in ("seed", "operate"):
            self.phase = "reappraise"
            if not self.spirals:
                self.spirals.append({"chain": "own", "resolved": False, "active": True,
                                     "head": {"text": self.history[0]["text"], "theory": None}})
        elif stage == "clearing" and self.phase == "reappraise":
            self.phase = "done"


# ---------------------------------------------------------------- summary


def word(state):
    """A state as the word a person would say (embarrassment → embarrassed)."""
    return em.WORDS_BY_STATE[state][0]


def summary(agent, initial_thought):
    """What happened, from the agent's records:
    - storms: the storm thoughts the person took as theirs, grouped by feeling (loudest group first);
    - patterns: how often each rumination pattern and operator was picked;
    - spirals: per spiral, the pattern, the starting thought and its feeling, the storm path,
      the reappraisal that landed, and how the feeling changed (end of storm → after reappraisal);
    - feelings: the belief's top feeling and valence after every step."""
    storm = [p for p in agent.picked if p["phase"] != "reappraise"]
    clear = [p for p in agent.picked if p["phase"] == "reappraise"]

    groups = {}
    for p in storm:
        groups.setdefault(em.WORDS[p["emotion"]], []).append(p)
    storms = [{"feeling": word(s), "words": sorted({p["emotion"] for p in ps}), "thoughts": [p["text"] for p in ps]}
              for s, ps in sorted(groups.items(), key=lambda g: -len(g[1]))]

    patterns = {}
    for p in storm:
        patterns.setdefault(p["theory"], {"name": ac.THEORIES[p["theory"]]["theory"], "count": 0, "operators": {}})
        patterns[p["theory"]]["count"] += 1
        if p["operator"]:
            ops = patterns[p["theory"]]["operators"]
            ops[p["operator"]] = ops.get(p["operator"], 0) + 1

    spirals = []
    for spiral in agent.active():                 # the spirals that were followed
        path = [p for p in storm if p["chain"] == spiral["chain"]]
        answers = [p for p in clear if p["chain"] == spiral["chain"]]
        start = path[0] if path else {"text": initial_thought, "theory": None, "emotion": agent.history[0]["emotion"]}
        before = path[-1] if path else (agent.feelings[0] if agent.feelings else None)
        spirals.append({
            "pattern": start["theory"],
            "pattern_name": ac.THEORIES[start["theory"]]["theory"] if start["theory"] else None,
            "start": start["text"], "start_feeling": start["emotion"],
            "path": [{"text": p["text"], "operator": p["operator"], "feeling": p["emotion"]} for p in path[1:]],
            "feeling_before": word(before["feeling"]) if before else None,
            "valence_before": before["valence"] if before else None,
            "reappraisals": [{"strategy": p["regulation"], **{k: ac.REGULATION[p["regulation"]][k]
                              for k in ("mechanism", "change", "level")}, "text": p["text"],
                              "feeling_after": word(p["feeling"]), "valence_after": p["valence"]} for p in answers],
            "resolved": spiral["resolved"],
        })
    return {"initial_thought": initial_thought, "storms": storms, "patterns": patterns, "spirals": spirals,
            "feelings": [{**f, "feeling": word(f["feeling"])} for f in agent.feelings]}
