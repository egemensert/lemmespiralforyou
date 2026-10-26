# Simulated sessions

Three sessions of the week-5 agent against a **simulated person** (an LLM playing an invented
persona), saved exactly as `run.py --reflect` writes them to `runs/`. They contain no real
person's thoughts, which is why they can live in git; real sessions stay in the git-ignored
`runs/`.

| Session | Who (invented) | The thought |
|---|---|---|
| `20261018-194518` | 27, junior data scientist at a hospital in Chicago, long-distance relationship | My manager said my analysis was "not quite there" in front of the whole team and I can't stop replaying it |
| `20261018-224732` | 41, high school chemistry teacher in Columbus, Ohio, married with two kids | A parent emailed the principal complaining about my grading and now I keep imagining the meeting |
| `20261018-224733` | 22, nonbinary barista and part-time art student in Portland, two roommates | My friends made weekend plans in the group chat and nobody asked if I wanted to come |

Their metrics (reflections judged piece by piece):

| Session | Reward storm / clearing / total | Named feeling, start → end | Δvalence | Δarousal | Reappraisals | Distinct reappraisal strategies (whole → split) | Edits |
|---|---|---|---|---|---|---|---|
| `194518` | +0.02 / +0.26 / +0.28 | embarrassed, insecure → relieved, calm | +0.74 | −0.34 | 2/2 | 1 → 4 | 0/14 |
| `224732` | +0.03 / +0.24 / +0.27 | anxious, irritated → clear-headed, relieved | +0.44 | −0.28 | 2/3 | 1 → 1 | 0/10 |
| `224733` | +0.15 / +0.13 / +0.28 | hurt, lonely → hurt, hopeful | +0.35 | +0.07 | 1/1 | 1 → 2 | 0/16 |

The simulated person is **not calibrated** on real sessions yet: it never edits a card, and its
reflections and final feelings are placeholders. Treat these as working examples of the pipeline,
not results.

Recompute the charts or metrics from them:

```
.venv/bin/python charts.py examples/synthetic/*.json --out /tmp/charts
```
