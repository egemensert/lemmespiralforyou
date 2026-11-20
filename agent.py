"""The agent. It keeps a belief about the person's emotion and acts through three classes of tool.

State it tracks:
- belief: the estimated emotion (probability over the 18 states);
- predicted next emotion: one step of the data matrix;
- valence: the belief's expected valence.

Every step:
1. Retrieve the action space for the phase.
2. Build the context: emotion now, likely next, thought history.
3. Act: write the sky.
4. Observe the person's response: update the belief and the weights, and take the reward.

Phases and action classes:
- seed:       seed_spirals. Every rumination theory writes one thought (16 in all).
- operate:    operate_spirals. Each selected thought gets K = 3 continuations, one per operator.
              Then the picked continuations are operated on in turn.
- reappraise: reappraise. Each storm thread gets K = 3 reappraisals from the eligible ones.

Reward: from the environment, which keeps how the person really feels (the agent never sees it).
Its score falling during the storm (seed + operate) and rising during reappraise.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import actions as ac
import emotions as em
from tracing import carry
from llm import STR, llm_json, obj

OPERATE_STEPS = 3      # max operate steps before the clearing
REAPPRAISE_STEPS = 4   # max reappraise steps
MAX_THREADS = 3        # threads worked on at once
PLATEAU = 0.01         # an operate step whose reward is below this ends the storm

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


def tagged(extra=None, emotions=EMOTIONS):
    """Schema: a list of thoughts, each with its 1–3 emotion words (plus an extra enum field)."""
    item = {"text": STR, "emotions": emotions}
    if extra:
        item.update(extra)
    return obj({"thoughts": {"type": "array", "items": obj(item)}})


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
    phase: str = "seed"
    step: int = 0
    history: list = field(default_factory=list)   # [{text, action, emotion}] for the context
    threads: list = field(default_factory=list)   # [{chain, head, resolved}] storm threads
    weights: dict = field(default_factory=lambda: {
        "theories": {n: 1.0 for n in ac.THEORIES},
        "operators": {n: 1.0 for n in ac.OPERATORS},
        "regulation": {n: 1.0 for n in ac.REGULATION}})
    log: list = field(default_factory=list)
    sky: dict = field(default_factory=dict)       # this step's thoughts by id, with their tags
    anchors: list = field(default_factory=list)   # stages ("storm", "clearing") the person has named emotions in
    picked: list = field(default_factory=list)    # every picked thought, with the step's feeling and valence
    feelings: list = field(default_factory=list)  # [{step, phase, feeling, valence, named}] after each step
    _ids: int = 0

    # ------------------------------------------------------------ state

    def start(self, obs):
        """The first observation is the initial thought and the emotions the person named for it:
        b₀ = 0.5 · named + 0.5 · uniform. If they named none, the model's 1–3 guesses from the
        thought stand in, and the storm asks again after its first deck."""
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

    def context(self):
        return ac.context(self.belief, self.history, spiral=self.phase != "reappraise")

    def action_space(self):
        """The tools available now, and which actions inside them are allowed."""
        if self.phase == "seed":
            return "seed_spirals", list(ac.THEORIES)
        if self.phase == "operate":
            return "operate_spirals", list(ac.OPERATORS)
        return "reappraise", ac.eligible(self.belief)

    # ------------------------------------------------------------ acting

    def act(self):
        """Write the sky with the phase's tool. The environment gets only ids and text; the tags
        stay with the agent. The emotion card is shown once per stage: in the storm until the
        person first names their emotions, and again in the first clearing step. Each answer
        anchors the belief; between anchors it is tracked from the picked thoughts' emotions and
        the transition matrix."""
        tool, allowed = self.action_space()
        sky = getattr(self, tool)(self.context(), allowed)
        self.sky = {t["id"]: t for t in sky}
        self.log.append({"step": self.step, "phase": self.phase, "tool": tool, "allowed": allowed,
                         "state": self.state(), "sky": sky})
        return {"sky": [{"id": t["id"], "text": t["text"]} for t in sky],
                "card": None if self.stage() in self.anchors
                        else [em.WORDS_BY_STATE[s][0] for s in em.suggestions(self.belief)],
                "stage": self.stage()}

    def stage(self):
        return "clearing" if self.phase == "reappraise" else "storm"

    def new_id(self):
        self._ids += 1
        return f"t{self._ids}"

    def seed_spirals(self, ctx, theories):
        """One thought from every rumination theory, in parallel."""
        def one(name):
            t = ac.THEORIES[name]
            out = llm_json(
                f"""You are one rumination pattern inside a person's mind: {name} ({t['theory']}, {t['source']}).
What it does: {t['does']}
It sounds like: "{t['sounds_like']}"
Write ONE next thought this person might have, continuing from what they've thought: one short
sentence, first person, in this pattern's voice. Lean toward where their feeling is likely to
go if it worsens. {EMOTION_RULE} {SAFE}""",
                ctx, tagged(), max_tokens=1000)
            return [{"theory": name, "operator": None, "regulation": None, **th} for th in out["thoughts"][:1]]
        with ThreadPoolExecutor(len(theories)) as pool:
            thoughts = [th for batch in pool.map(carry(one), theories) for th in batch]
        return [self.thought(th, chain=None) for th in thoughts]

    def operate_spirals(self, ctx, operators):
        """For each active thread: K continuations, each moved by a different operator. Operators
        are drawn by how likely their emotions are next (data matrix) times their pick weight."""
        scores = ac.operator_scores(self.belief)
        heads = [t for t in self.active() if not t["resolved"]]

        def one(thread):
            head = thread["head"]
            ops = ac.sample({o: scores[o] * self.weights["operators"][o] for o in operators}, ac.K)
            t = ac.THEORIES[head["theory"]]
            listing = "\n".join(f"- {o}: {ac.OPERATORS[o]['moves']} (e.g. \"{ac.OPERATORS[o]['sounds_like']}\")"
                                for o in ops)
            out = llm_json(
                f"""You continue one thread of a person's spiral, in the voice of {head['theory']}: {t['does']}
Write one next thought per operator below, each moving the thread in that direction. One short
sentence each, first person, building on the thread. {EMOTION_RULE} {SAFE}
Operators:
{listing}""",
                f"{ctx}\n\nThe thread to continue: {head['text']}",
                tagged({"operator": {"type": "string", "enum": ops}}), max_tokens=2000)
            return [{"theory": head["theory"], "regulation": None, **th, "chain": thread["chain"]}
                    for th in out["thoughts"][:ac.K]]
        with ThreadPoolExecutor(max(1, len(heads))) as pool:
            thoughts = [th for batch in pool.map(carry(one), heads) for th in batch]
        return [self.thought(th, chain=th.pop("chain")) for th in thoughts]

    def reappraise(self, ctx, eligible):
        """For each unresolved storm thread: K reappraisals from the eligible ones, by pick weight."""
        heads = [t for t in self.active() if not t["resolved"]]

        def one(thread):
            names = ac.sample({n: self.weights["regulation"][n] for n in eligible}, ac.K)
            listing = "\n".join(
                f"- {n} ({r['mechanism']}, {r['change']}, {r['level']}): \"{r['sounds_like']}\" "
                f"Aim toward feeling {em.WORDS_BY_STATE[r['lands_on']][0]}."
                for n, r in ((n, ac.REGULATION[n]) for n in names))
            out = llm_json(
                f"""You help a person reappraise one thought from their spiral. Write one reappraisal
per strategy below: one short sentence each, in "you" or "I", believable from where they are
right now. Don't argue or lecture. Each one should leave them a little lighter than they are
now: more content, hopeful, calm or clear-headed. Warm, not saccharine, and still true to their
situation. {LIFT_RULE} {SAFE}
Strategies:
{listing}""",
                f"{ctx}\n\nThe storm thought to answer: {thread['head']['text']}",
                tagged({"strategy": {"type": "string", "enum": names}}, emotions=LIFT), max_tokens=2000)
            return [{"theory": None, "operator": None, "regulation": th.pop("strategy"), **th,
                     "chain": thread["chain"]} for th in out["thoughts"][:ac.K]]
        with ThreadPoolExecutor(max(1, len(heads))) as pool:
            thoughts = [th for batch in pool.map(carry(one), heads) for th in batch]
        return [self.thought(th, chain=th.pop("chain")) for th in thoughts]

    def reclassify(self, edits):
        """The person rewrote some thoughts before adopting them. Their words are the better
        evidence, so each edited thought is classified again: a storm thought gets its rumination
        pattern (and emotion), a reappraisal its strategy (and the feeling it leaves)."""
        def one(item):
            tid, text = item
            t = self.sky[tid]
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
                self.sky[tid].update({"text": text, "edited": True, **tags})

    def thought(self, th, chain):
        tid = self.new_id()
        return {"id": tid, "text": th["text"].strip(), **feeling(th["emotions"]), "theory": th["theory"],
                "operator": th.get("operator"), "regulation": th["regulation"], "chain": chain or tid}

    # ------------------------------------------------------------ observing

    def observe(self, obs):
        """Update the belief from the observation, then the weights and threads. The reward comes
        from the environment, which keeps how the person really feels; the belief is the agent's
        own guess, from its tags on the kept thoughts and the words the person named."""
        self.reclassify(obs.get("edits", {}))
        reward = obs["reward"]
        obs = {"picked": [self.sky[i] for i in obs["picked"]], "emotions": obs["emotions"]}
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
        self.log[-1].update({"picked": [t["id"] for t in obs["picked"]], "emotions": obs["emotions"], "reward": reward,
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
        """After the seed deck, choose the threads to follow (at most MAX_THREADS): the ones whose
        feeling the belief rates most likely right now, then the most recent. The others stay in
        the look-back's storms but aren't carried into operate or the clearing."""
        rank = sorted(range(len(self.threads)), key=lambda i: (
            -self.belief[em.WORDS[self.threads[i]["head"]["emotion"]]], -i))
        for n, i in enumerate(rank):
            self.threads[i]["active"] = n < MAX_THREADS

    def active(self):
        return [t for t in self.threads if t.get("active", True)]

    def advance(self, obs):
        """Move the threads forward and decide the next phase."""
        picked = obs["picked"]
        bottomed_out = self.phase == "operate" and self.log[-1]["reward"] <= PLATEAU
        stop_storm = "hopeless" in obs["emotions"] or em.band(self.belief) == "calm" or bottomed_out
        if self.phase in ("seed", "operate"):
            for t in picked:                              # a picked thought becomes its thread's head
                thread = next((x for x in self.threads if x["chain"] == t["chain"]), None)
                if thread:
                    thread["head"] = t
                else:
                    self.threads.append({"chain": t["chain"], "head": t, "resolved": False, "active": False})
            if self.phase == "seed":
                self.focus()
            operated = sum(1 for e in self.log if e["phase"] == "operate")
            if self.phase == "seed" and picked and not stop_storm:
                self.phase = "operate"
            elif self.phase == "seed" or not picked or stop_storm or operated >= OPERATE_STEPS:
                self.phase = "reappraise"
            if self.phase == "reappraise" and not self.threads:
                self.threads.append({"chain": "own", "resolved": False, "active": True,
                                     "head": {"text": self.history[0]["text"], "theory": None}})
        else:
            for t in picked:                              # a picked reappraisal resolves its thread
                for x in self.threads:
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
            if not self.threads:
                self.threads.append({"chain": "own", "resolved": False, "active": True,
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
    - threads: per thread, the pattern, the starting thought and its feeling, the storm path,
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

    threads = []
    for thread in agent.active():                 # the threads that were followed
        path = [p for p in storm if p["chain"] == thread["chain"]]
        answers = [p for p in clear if p["chain"] == thread["chain"]]
        start = path[0] if path else {"text": initial_thought, "theory": None, "emotion": agent.history[0]["emotion"]}
        before = path[-1] if path else (agent.feelings[0] if agent.feelings else None)
        threads.append({
            "pattern": start["theory"],
            "pattern_name": ac.THEORIES[start["theory"]]["theory"] if start["theory"] else None,
            "start": start["text"], "start_feeling": start["emotion"],
            "path": [{"text": p["text"], "operator": p["operator"], "feeling": p["emotion"]} for p in path[1:]],
            "feeling_before": word(before["feeling"]) if before else None,
            "valence_before": before["valence"] if before else None,
            "reappraisals": [{"strategy": p["regulation"], **{k: ac.REGULATION[p["regulation"]][k]
                              for k in ("mechanism", "change", "level")}, "text": p["text"],
                              "feeling_after": word(p["feeling"]), "valence_after": p["valence"]} for p in answers],
            "resolved": thread["resolved"],
        })
    return {"initial_thought": initial_thought, "storms": storms, "patterns": patterns, "threads": threads,
            "feelings": [{**f, "feeling": word(f["feeling"])} for f in agent.feelings]}
