"""The session's evaluation, from the environment's records (never the agent's):

- reward:      the programmatic score, tied to the hidden state: storm −Δv − λΔa, clearing +Δv − λΔa
- feeling:     the person's own words, start → after Heal (the feeling named in the clearing): Δvalence
               and Δarousal (word-level NRC VAD), and the hidden state's start → end for comparison.
               Target: pleasant and calm. (The web page no longer asks a last feeling at the very
               end; a terminal session's "end" words stand in when no clearing feeling was named.)
- edits:       how often the person rewrote a card they kept, and how much (higher = the agent
               modelled them worse); whether the rewrite changed the pattern or only the wording
- reflection:  per group of storm thoughts, the person's own reappraisal: whether it is one, its
               relevance to the group, which reappraisal strategies it uses, and their diversity
- surveys:     the questionnaires (surveys.py): the EQ decentering total (11–55) before and after
               and its change; the R2T2 subscales and the TSRI insight mean (after); the SES answers

    metrics.compute(env.psyche, total_reward)
"""

import math
from collections import Counter
from difflib import SequenceMatcher

import actions as ac
import emotions as em


def compute(psyche, total):
    return {"reward": reward(total), "feeling": feeling(psyche), "edits": edits(psyche),
            "reflection": reflection(psyche), "surveys": surveys(psyche)}


def reward(total):
    return {"storm": total["storm"], "clearing": total["reappraise"], "total": total["storm"] + total["reappraise"]}


def reported(emotions, selected=(), log=()):
    """The person's own words, start → after Heal (the last feeling named in the clearing), and the
    change in valence and arousal (word-level NRC VAD). A report saved without its stage (before
    stages were recorded) gets it from the cards kept at that step, or from the agent's log.
    Works on a Psyche's fields or on a saved run file's."""
    stage = {**{e["step"]: "clearing" if e["phase"] == "reappraise" else "storm" for e in log},
             **{s["step"]: s["stage"] for s in selected}}
    named = {e["step"]: e["words"] for e in emotions}
    healed = [e["words"] for e in emotions if e.get("stage", stage.get(e["step"])) == "clearing"]
    end_words = healed[-1] if healed else named.get("end")
    start, end = em.felt(named.get("start")), em.felt(end_words)
    return {
        "start_words": named.get("start", []), "end_words": end_words or [],
        "end_from": "after heal" if healed else "end" if named.get("end") else None,
        "start": start and {"valence": start[0], "arousal": start[1]},
        "end": end and {"valence": end[0], "arousal": end[1]},
        "delta_valence": end[0] - start[0] if start and end else None,
        "delta_arousal": end[1] - start[1] if start and end else None,
    }


def feeling(psyche):
    if not psyche.felt:                                     # saved at the start, before the first feeling
        return reported(psyche.emotions, psyche.selected)
    first, last = psyche.felt[0], psyche.felt[-1]          # the hidden state: start → end (or last step)
    return {**reported(psyche.emotions, psyche.selected),
            "hidden_delta_valence": last["valence"] - first["valence"],
            "hidden_delta_arousal": last["arousal"] - first["arousal"]}


def surveys(psyche):
    by = {(d["when"], d["instrument"]): d["score"] for d in psyche.surveys}
    eq = {w: by[(w, "eq_decentering")]["total"] if (w, "eq_decentering") in by else None for w in ("pre", "post")}
    r2t2, tsri = by.get(("post", "r2t2")), by.get(("post", "tsri_insight"))
    return {"decentering": {**eq, "delta": eq["post"] - eq["pre"] if None not in eq.values() else None},
            "r2t2": r2t2 and {**{k: r2t2[k] for k in ("reflection", "rumination", "thinking")},
                              "sums": r2t2.get("sums")},          # sums: sessions from 2 Dec 2026 on
            "tsri_insight": tsri and tsri["mean"],
            "tsri_insight_sum": tsri and tsri.get("sum"),
            "ses": by.get(("pre", "ses"))}


def changed(before, after):
    """How much of the card the person rewrote: 0 = untouched, 1 = nothing kept (by words)."""
    return 1 - SequenceMatcher(None, before.lower().split(), after.lower().split()).ratio()


def edits(psyche):
    out = {}
    for stage in ("storm", "clearing", "all"):
        kept = [s for s in psyche.selected if stage == "all" or s["stage"] == stage]
        edited = [s for s in kept if s["edited"]]
        out[stage] = {
            "kept": len(kept), "edited": len(edited),
            "rate": len(edited) / len(kept) if kept else None,
            "magnitude": sum(changed(s["original"], s["text"]) for s in edited) / len(edited) if edited else None,
            "pattern_changed": (sum(s["pattern_before"] != s["pattern_after"] for s in edited) / len(edited)
                                if edited else None),
        }
    return out


def entropy(counts):
    n = sum(counts.values())
    return max(0.0, -sum(c / n * math.log2(c / n) for c in counts.values())) if n else 0.0


def reflection(psyche):
    """Relevance and reappraisal strategies are scored over the replies judged reappraisals: a
    suppression or distraction can be about the situation, but it isn't a relevant reappraisal."""
    groups = psyche.reflections
    answered = [r for r in groups if r["judged"]]
    counted = [r for r in answered if r["judged"]["counts"]]          # judged a reappraisal
    techniques = Counter(s for r in counted for s in r["judged"]["strategies"])     # from the pieces
    whole = Counter(s for r in counted for s in r["judged"].get("strategies_whole", []))
    dims = {d: sorted({ac.REGULATION[s][d] for s in techniques}) for d in ("mechanism", "change", "level")}
    return {
        "groups": len(groups), "answered": len(answered), "reappraisals": len(counted),
        "reappraisal_rate": len(counted) / len(answered) if answered else None,
        "relevance_mean": (sum(r["judged"]["level"] for r in counted) / len(counted)) if counted else None,
        "relevant_rate": (sum(r["judged"]["relevant"] for r in counted) / len(counted)) if counted else None,
        "answers_rate": (sum(r["judged"]["level"] == 2 for r in counted) / len(counted)) if counted else None,
        "coverage_mean": (sum(r["judged"]["coverage"] for r in counted) / len(counted))
                         if counted and all(r["judged"].get("coverage") is not None for r in counted) else None,
        "techniques": dict(techniques),
        "technique_count_whole": len(whole),        # read from the whole reply, for comparison
        "technique_count": len(techniques),
        "technique_diversity": len(techniques) / len(counted) if counted else None,   # distinct per reappraisal
        "technique_entropy": entropy(techniques),
        "uusberg_coverage": dims,
    }


def decks(log):
    """Per deck, from the agent's log: cards shown, kept and dropped by the person, slots the filters
    turned away (and why), the shown cards' mean legibility, colloquialism and novelty, and timing
    (where recorded). Works on an Agent's log or a run file's."""
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    out = []
    for e in log:
        cards = e.get("deck", e.get("sky", []))
        rejected = e.get("rejected", [])
        out.append({
            "phase": e["phase"], "shown": len(cards), "kept": len(e["picked"]) if "picked" in e else None,
            "dropped": len(e["dropped"]) if "dropped" in e else None,
            "filtered_novelty": sum(r.get("why", "novelty") == "novelty" for r in rejected),
            "filtered_quality": sum(r.get("why") == "quality" for r in rejected),
            **{k: mean([c[k] for c in cards if c.get(k) is not None]) for k in ("legible", "colloquial", "novelty")},
            "seconds": e.get("seconds"), "first_card_seconds": e.get("first_card_seconds"),
        })
    return out
