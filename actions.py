"""The agent's actions. Each action writes thoughts; every writer gets the same context (context()).

Storm, stage 1: THEORIES. Each rumination theory is one action. The first sky samples them by weight.
Storm, stage 2: once the person picks spiral thoughts, continue those threads with OPERATORS.
Clearing:       REGULATION. Only reappraisals with a mechanism, a change and a level
                (Uusberg et al., 2023); the step's valence band decides which are eligible.

Theory, operator and regulation definitions are from agent_spaces.md (sections 3.1–3.2).
"""

import random

import emotions as em

K = 3   # alternatives per selected thought, for operate_spirals and reappraise


def sample(scores, k):
    """k distinct names, drawn in proportion to their scores."""
    pool, out = dict(scores), []
    while pool and len(out) < k:
        name = random.choices(list(pool), weights=[max(v, 1e-6) for v in pool.values()])[0]
        out.append(name)
        del pool[name]
    return out

# ---------------------------------------------------------------- storm, stage 1: theories

THEORIES = {
    "brooding": {
        "theory": "Response styles theory", "source": "Nolen-Hoeksema 1991; Treynor et al. 2003",
        "does": "Passively compares where you are with a standard you haven't met.",
        "sounds_like": "Why can't I handle things like other people do?"},
    "abstract_why": {
        "theory": "Processing mode", "source": "Watkins 2008",
        "does": "Asks why at a general, evaluative level that no answer can reach.",
        "sounds_like": "Why does this always happen to me?"},
    "unmet_goal": {
        "theory": "Goal-progress theory", "source": "Martin & Tesser 1996",
        "does": "Circles the goal the moment failed: what you needed and didn't get.",
        "sounds_like": "I just needed them to see I belong there."},
    "metacognitive": {
        "theory": "Metacognitive model (cognitive-attentional syndrome)", "source": "Wells & Matthews 1994; Wells 2009",
        "does": "Thoughts about the thinking: checking for threat, believing worry helps, "
                "or fearing it can't be stopped.",
        "sounds_like": "I need to figure out why before I can let it go."},
    "what_if": {
        "theory": "Avoidance theory of worry", "source": "Borkovec, Alcaine & Behar 2004",
        "does": "Verbal chains about future threat, one leading to the next.",
        "sounds_like": "What if she never replies? What if everyone saw?"},
    "contrast_avoidance": {
        "theory": "Contrast-avoidance model", "source": "Newman & Llera 2011",
        "does": "Stays braced for the worst so a later drop won't hurt as much.",
        "sounds_like": "Don't feel better yet, it'll just hurt more later."},
    "hopeless_attribution": {
        "theory": "Hopelessness theory", "source": "Abramson, Seligman & Teasdale 1978; Abramson et al. 1989",
        "does": "Explains the event as internal, stable and global: a verdict about the self.",
        "sounds_like": "This proves I'm too much for people."},
    "rules_and_assumptions": {
        "theory": "Cognitive model (intermediate beliefs)", "source": "Beck 1979; J. Beck 2020",
        "does": "States the rule the event broke: if-then assumptions and shoulds. Never a core "
                "belief stated outright.",
        "sounds_like": "If I say something wrong, people decide I'm not worth listening to."},
    "mood_congruent_recall": {
        "theory": "Mood-congruent memory", "source": "Bower 1981; Teasdale 1988",
        "does": "The low mood pulls up past episodes that felt the same.",
        "sounds_like": "This is exactly what happened at the presentation last spring."},
    "emotional_reasoning": {
        "theory": "Affect-as-information", "source": "Schwarz & Clore 1983",
        "does": "Treats the feeling as proof of the facts.",
        "sounds_like": "I feel humiliated, so it must have been humiliating."},
    "post_event_processing": {
        "theory": "Cognitive model of social anxiety", "source": "Clark & Wells 1995",
        "does": "Replays the social moment from the outside, as an imagined image of how you looked.",
        "sounds_like": "I keep picturing how I looked to them."},
    "inner_critic": {
        "theory": "Self-criticism", "source": "Gilbert et al. 2004",
        "does": "A harsh voice that attacks the self.",
        "sounds_like": "You idiot. You always do this."},
    "anger_rumination": {
        "theory": "Anger rumination", "source": "Sukhodolsky, Golub & Cromwell 2001; Denson 2013",
        "does": "Dwells on what someone else did: injustice, their fault, revenge.",
        "sounds_like": "He made me look stupid on purpose."},
    "self_immersed_replay": {
        "theory": "Self-immersion vs. self-distancing", "source": "Ayduk & Kross 2010",
        "does": "Re-runs the scene from inside and feels it again.",
        "sounds_like": "I keep hearing how I said it."},
    "if_only": {
        "theory": "Counterfactual thinking", "source": "Epstude & Roese 2008",
        "does": "Rewrites the past with no lesson attached.",
        "sounds_like": "If only I hadn't said anything."},
    "suppression": {
        "theory": "Ironic process theory", "source": "Wegner et al. 1987",
        "does": "Tries not to think it, so it comes back louder.",
        "sounds_like": "Just stop thinking about it."},
}

# ---------------------------------------------------------------- storm, stage 2: operators

# evokes: the emotion states an operator tends to produce. This is our mapping, based on
# appraisal themes (Smith & Lazarus 1993): uncertain future threat → anxiety, permanent loss →
# sadness, self-blame → guilt, being judged → embarrassment. None = deepens the current emotion.
OPERATORS = {
    "descend":    {"moves": "down from the situation to the rule underneath it (Beck)",
                   "sounds_like": "...because I never know how to act around people",
                   "evokes": ["embarrassment", "sadness"]},
    "generalize": {"moves": "from this one event to everywhere (global; Abramson)",
                   "sounds_like": "I'm like this in every class, every group",
                   "evokes": ["sadness", "embarrassment"]},
    "stabilize":  {"moves": "from this time to always (stable; Abramson)",
                   "sounds_like": "It's always going to be like this",
                   "evokes": ["sadness"]},
    "personalize": {"moves": "from the situation to me as the cause (internal; Abramson)",
                    "sounds_like": "It's not the topic, it's me",
                    "evokes": ["guilt", "embarrassment"]},
    "socialize":  {"moves": "from my view to what others must be thinking (Clark & Wells)",
                   "sounds_like": "They're all thinking I'm weird",
                   "evokes": ["embarrassment", "anxiety"]},
    "recall":     {"moves": "from now to similar times before (Bower)",
                   "sounds_like": "Just like the presentation last spring",
                   "evokes": ["sadness", "guilt"]},
    "project":    {"moves": "from now to what will happen next (Borkovec)",
                   "sounds_like": "Next class everyone will remember",
                   "evokes": ["anxiety", "fear"]},
    "intensify":  {"moves": "raises how likely or how bad it is (catastrophizing)",
                   "sounds_like": "This might actually cost me the grade",
                   "evokes": ["anxiety", "fear"]},
    "re_immerse": {"moves": "from the idea back into the sensory scene (Ayduk & Kross)",
                   "sounds_like": "I can still hear the silence after I said it",
                   "evokes": None},
    "go_meta":    {"moves": "from the thought to worrying about the thinking (Wells)",
                   "sounds_like": "Why can't I stop replaying this?",
                   "evokes": ["anxiety"]},
}


def operator_scores(belief):
    """How likely each operator's emotions are to come next, from the data matrix. Use these to
    weight which operators continue a thread: the spiral goes where this person's emotion is
    already likely to go."""
    nxt = em.normalize(em.predict(belief))
    now = em.top(belief, 1)[0][0]
    return {name: sum(nxt[s] for s in (op["evokes"] or [now])) for name, op in OPERATORS.items()}

# ---------------------------------------------------------------- clearing: regulation

# mechanism: decommit (loosen the current view) | commit (adopt an alternative)
# change:    reconstrual (what is) | repurposing (what you want)
# level:     object (the world) | meta (your own mind)
# lands_on:  the emotion state it aims for (our mapping)
REGULATION = {
    "distanced_why":       ("decommit", "reconstrual", "object", "alertness",
                            "Keeps the question, moves to an observer's view.", "Ayduk & Kross 2010"),
    "temporal_distancing": ("decommit", "reconstrual", "object", "hope",
                            "How will this look in a year?", "Bruehlman-Senecal & Ayduk 2015"),
    "spatial_distancing":  ("decommit", "reconstrual", "object", "alertness",
                            "Zoom out: one of 30 people, one hour of one day.", "Powers & LaBar 2019"),
    "check_evidence":      ("decommit", "reconstrual", "object", "alertness",
                            "The facts for and against.", "Beck; McRae et al. 2012 (reality challenge)"),
    "name_the_thought":    ("decommit", "reconstrual", "meta", "alertness",
                            "I'm having the thought that...", "Masuda et al. 2004 (defusion)"),
    "acceptance":          ("decommit", "repurposing", "meta", "satisfaction",
                            "You don't have to stop feeling this to get on with the evening.", "Hayes (ACT)"),
    "contrast_permission": ("decommit", "repurposing", "meta", "hope",
                            "Feeling a bit better now won't make a setback worse.", "answers Newman & Llera 2011"),
    "friend_advice":       ("commit", "reconstrual", "object", "love",
                            "What would you tell a friend who said this?", "Grossmann & Kross 2014"),
    "decatastrophize":     ("commit", "reconstrual", "object", "satisfaction",
                            "Worst case, best case, most likely case.", "Clark & Beck 2010"),
    "reattribute":         ("commit", "reconstrual", "object", "satisfaction",
                            "One moment, in one class, on one tired day.", "Abramson et al. 1978"),
    "coping_potential":    ("commit", "reconstrual", "object", "pride",
                            "You've recovered from worse moments than this.", "Lazarus; McRae et al. 2012 (agency)"),
    "concrete_how":        ("commit", "reconstrual", "object", "hope",
                            "What exactly happened, and what's one step?", "Watkins et al. 2009"),
    "arousal_reappraisal": ("commit", "reconstrual", "meta", "alertness",
                            "The racing heart is your body getting ready, not failing.", "Jamieson et al. 2012"),
    "next_time":           ("commit", "repurposing", "object", "hope",
                            "Turns 'if only' into an intention for next time.", "Epstude & Roese 2008"),
    "self_compassion":     ("commit", "repurposing", "object", "love",
                            "Anyone would feel shaken by this.", "Neff; Raes 2010"),
    "reflective_pondering": ("commit", "repurposing", "object", "alertness",
                             "What is this telling me I need?", "Treynor et al. 2003"),
    "standards_shift":     ("commit", "repurposing", "object", "satisfaction",
                            "The goal is to learn out loud, not to sound polished.", "Shafran et al. 2002"),
    "values_compass":      ("commit", "repurposing", "object", "pride",
                            "You spoke up because participation matters to you.", "Hayes (ACT values)"),
    "benefit_finding":     ("commit", "repurposing", "object", "gratitude",
                            "Now you know which topic you want to prep.", "Garland et al. 2010"),
}
FIELDS = ("mechanism", "change", "level", "lands_on", "sounds_like", "source")
REGULATION = {name: dict(zip(FIELDS, row)) for name, row in REGULATION.items()}


def eligible(belief):
    """The valence band decides which reappraisals can be offered this step:
    v < .15  → loosen only (decommit)
    v < .4   → + adopt alternatives about what is (commit, reconstrual)
    else     → everything, including changing the goal (repurposing)"""
    band = em.band(belief)
    ok = {"calm": lambda r: r["mechanism"] == "decommit",
          "loosen": lambda r: r["mechanism"] == "decommit" or r["change"] == "reconstrual",
          "reframe": lambda r: True}[band]
    return [name for name, r in REGULATION.items() if ok(r)]

# ---------------------------------------------------------------- the context every writer gets


def context(belief, history, spiral):
    """The three things every thought-writer sees.
    history: [{"text", "action", "emotion"}] of the thoughts they picked or typed, in order.
    spiral:  True in the storm (shows where it goes if it worsens), False in reappraisal (if it lifts)."""
    now = ", ".join(f"{s} {p:.0%}" for s, p in em.top(belief))
    nxt = em.normalize(em.predict(belief))
    tiers, direction = ((0,), "if it worsens") if spiral else ((1, 2), "if it lifts")
    likely = ", ".join(f"{s} {p:.0%}" for s, p in em.top(nxt, 3, tiers=tiers))
    path = "\n".join(f"{i + 1}. [{h['action']}, {h['emotion']}] {h['text']}"
                     for i, h in enumerate(history)) or "(nothing yet)"
    return (f"1. How they likely feel now: {now} (valence {em.valence(belief):.2f})\n"
            f"2. Where it likely goes next, {direction}: {likely}\n"
            f"3. Their thoughts so far:\n{path}")


if __name__ == "__main__":
    b = em.start(["embarrassed"])
    first = [{"text": "I said something awkward in class today", "action": "own", "emotion": "embarrassed"}]
    print("-- storm\n" + context(b, first, spiral=True))
    print("-- reappraise\n" + context(b, first, spiral=False))
    print("\noperators, best first:",
          ", ".join(f"{k} {v:.2f}" for k, v in sorted(operator_scores(b).items(), key=lambda x: -x[1])))
    for words in (["afraid"], ["sad"], ["clear-headed"]):
        b2 = em.step(b, words=words)
        print(f"\neligible at {words} (band {em.band(b2)}):", ", ".join(eligible(b2)))
