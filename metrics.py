"""The session's evaluation, from the environment's records (never the agent's):

- reward:      the programmatic score, tied to the hidden state: storm −Δv − λΔa, clearing +Δv − λΔa
- feeling:     the person's own words, start → end: Δvalence and Δarousal (word-level NRC VAD), and
               the hidden state's start → end for comparison. Target: pleasant and calm
- edits:       how often the person rewrote a card they kept, and how much (higher = the agent
               modelled them worse); whether the rewrite changed the pattern or only the wording
- reflection:  per group of storm thoughts, the person's own reappraisal: whether it is one, its
               relevance to the group, which reappraisal strategies it uses, and their diversity
- decentering: the EQ decentering subscale (11–55) at the start, end of the storm and end of the
               clearing, and the changes between them

    metrics.compute(env.psyche, total_reward)
"""

import math
from collections import Counter
from difflib import SequenceMatcher

import actions as ac
import emotions as em


def compute(psyche, total):
    return {"reward": reward(total), "feeling": feeling(psyche), "edits": edits(psyche),
            "reflection": reflection(psyche), "decentering": decentering(psyche)}


def reward(total):
    return {"storm": total["storm"], "clearing": total["reappraise"], "total": total["storm"] + total["reappraise"]}


def feeling(psyche):
    named = {e["step"]: e["words"] for e in psyche.emotions}
    start, end = em.felt(named.get("start")), em.felt(named.get("end"))
    first, last = psyche.felt[0], psyche.felt[-1]          # the hidden state: start → end (or last step)
    return {
        "start_words": named.get("start", []), "end_words": named.get("end", []),
        "start": start and {"valence": start[0], "arousal": start[1]},
        "end": end and {"valence": end[0], "arousal": end[1]},
        "delta_valence": end[0] - start[0] if start and end else None,
        "delta_arousal": end[1] - start[1] if start and end else None,
        "hidden_delta_valence": last["valence"] - first["valence"],
        "hidden_delta_arousal": last["arousal"] - first["arousal"],
    }


def decentering(psyche):
    by = {d["when"]: d["score"] for d in psyche.decentering}
    diff = lambda a, b: by[b] - by[a] if a in by and b in by else None
    return {**{w: by.get(w) for w in ("start", "storm", "clearing")},
            "delta_storm": diff("start", "storm"), "delta_clearing": diff("storm", "clearing"),
            "delta_total": diff("start", "clearing")}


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
