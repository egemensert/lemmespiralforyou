"""The agent's actions. Each action writes thoughts; every writer gets the same context (context()).

Storm, stage 1: THEORIES. Each rumination theory is one action. The first deck samples them by weight.
Storm, stage 2: once the person picks spiral thoughts, continue those spirals with OPERATORS.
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

# ---------------------------------------------------------------- imagination: questions per theory

# The imagination tool answers these about the person, from who they are and their first thought,
# before any spiral is written. Each answer is a scenario: a guess about their life, tested by
# what they keep and drop.
IMAGINE = {
    "brooding": [
        "How does the person define themselves, given that they could be feeling defeated, flawed, "
        "abandoned or deprived?",
        "Who are the \"other people\"? How are they defeated, flawed, abandoned or deprived with respect "
        "to those other people?",
        "What do the other people do that the person cannot do?"],
    "abstract_why": [
        "What is the thing that always keeps happening to the person?"],
    "unmet_goal": [
        "What could have been the person's desired outcomes for the moment?"],
    "metacognitive": [
        "What could the person perceive as a threat?",
        "Which worries and fears could the person be fixated on?"],
    "what_if": [
        "What could be threatening in the future for the person: people, relationships, ambitions?"],
    "contrast_avoidance": [
        "What could the person's worst worries be like?",
        "Which worst-case scenario could the person be preparing for, so that they stay "
        "\"prepared\" or \"alert\"?"],
    "hopeless_attribution": [
        "What does this event prove to be fixed about the person?",
        "How might the person be perceiving the situation as a fundamental flaw about themselves?"],
    "rules_and_assumptions": [
        "What could be the person's core beliefs, and what outcomes might they be avoiding?",
        "Which rigid rules or demands could the person be placing on themselves or others?",
        "Which logic could the person assume connects to those outcomes?"],
    "mood_congruent_recall": [
        "What similar experiences could have happened before that remind the person of the feelings "
        "they have now?"],
    "emotional_reasoning": [
        "Which negative emotions could the person have?",
        "How might the person be assuming the situation reflects the objective truth because of how "
        "they feel? (\"I feel nervous about getting on this flight, so the plane must be unsafe.\" "
        "\"I feel lonely and sad, which means nobody cares about me or ever will.\" \"I feel jealous "
        "and neglected, so my partner is pulling away or doing something wrong.\")"],
    "post_event_processing": [
        "How could the person be seeing themselves when looking back on the event? Think through an "
        "anxious lens: exaggerated mistakes, awkward pauses, negative facial expressions."],
    "anger_rumination": [
        "What could the person be angry about, or angry toward?",
        "What could make the person feel injustice?",
        "What could the person see as someone else's fault?"],
    "inner_critic": [
        "When the person sees themselves at their worst, how could they talk to themselves?"],
    "self_immersed_replay": [
        "How could the person be seeing the scene through their own eyes, reliving the exact "
        "sensory details, thoughts and physical feelings they had at the time?"],
    "suppression": [
        "How could the person be pushing unwanted thoughts, memories or emotional responses out of "
        "their awareness?"],
    "if_only": [
        "Which conditions outside their control might the person be tying their well-being to?"],
}
assert set(IMAGINE) == set(THEORIES)


def scenario_line(s):
    """One scenario as the writers see it: id, the text, and what the person has done with thoughts
    built on it. Not the pattern it was imagined for: any writer can build on any scenario, and a
    tag would pull each pattern back to its own few."""
    cards = f"on {s['shown']} card{'s' * (s['shown'] != 1)}"
    if s["kept"] or s["dropped"]:
        record = f"kept {s['kept']}, dropped {s['dropped']}, {cards}"
    else:
        record = "not used yet" if not s["shown"] else f"{cards}, not decided"
    return f"- {s['id']} {s['text']} ({record})"


def scenario_block(scenarios):
    """The scenario log, strongest first (kept minus dropped), then the ones used on fewer cards;
    remaining ties in random order, so no scenario leads every list just because it was imagined first."""
    order = sorted(scenarios, key=lambda s: (-(s["kept"] - s["dropped"]), s["shown"], random.random()))
    return "\n".join(scenario_line(s) for s in order) or "(none)"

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
    weight which operators continue a spiral: the spiral goes where this person's emotion is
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
    """The reappraisals the clearing offers: decommit only (loosening the hold of the thought, 7
    strategies), at every valence. The clearing used to open commit strategies by valence band (em.band:
    reconstrual at .15, repurposing at .4), but the belief sat at .26–.35 in practice, so the commit
    repurposing six were never offered; now the person decides after each deck whether to go on."""
    return [name for name, r in REGULATION.items() if r["mechanism"] == "decommit"]

# ---------------------------------------------------------------- the context every writer gets


def context(belief, history, spiral, persona="", scenarios=()):
    """The five things every thought-writer sees.
    persona:   who they are, in their own words (role, age, relationship status, gender, where they study or work).
    scenarios: the imagination tool's scenario log, with what the person kept and dropped.
    history: [{"text", "action", "emotion"}] of the thoughts they picked or typed, in order.
    spiral:  True in the storm (shows where it goes if it worsens), False in reappraisal (if it lifts)."""
    now = ", ".join(f"{s} {p:.0%}" for s, p in em.top(belief))
    nxt = em.normalize(em.predict(belief))
    tiers, direction = ((0,), "if it worsens") if spiral else ((1, 2), "if it lifts")
    likely = ", ".join(f"{s} {p:.0%}" for s, p in em.top(nxt, 3, tiers=tiers))
    path = "\n".join(f"{i + 1}. [{h['action']}, {h['emotion']}] {h['text']}"
                     for i, h in enumerate(history)) or "(nothing yet)"
    return (f"1. Who they are: {persona or '(not given)'}\n"
            f"2. How they likely feel now: {now} (valence {em.valence(belief):.2f})\n"
            f"3. Where it likely goes next, {direction}: {likely}\n"
            f"4. Their thoughts so far:\n{path}\n"
            f"5. What we imagine about their life (scenario log, strongest first):\n{scenario_block(scenarios)}")


if __name__ == "__main__":
    b = em.start(["embarrassed"])
    first = [{"text": "I said something awkward in class today", "action": "own", "emotion": "embarrassed"}]
    who = "A graduate student, 30 year old, single, male, studying at MIT Media Lab"
    print("-- storm\n" + context(b, first, spiral=True, persona=who))
    print("-- reappraise\n" + context(b, first, spiral=False, persona=who))
    print("\noperators, best first:",
          ", ".join(f"{k} {v:.2f}" for k, v in sorted(operator_scores(b).items(), key=lambda x: -x[1])))
    for words in (["afraid"], ["sad"], ["clear-headed"]):
        b2 = em.step(b, words=words)
        print(f"\neligible at {words}:", ", ".join(eligible(b2)))
