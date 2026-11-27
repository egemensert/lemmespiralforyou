# Card quality: scorers, prompt tuning, novelty filter

A running log of the card-quality work. Newest entries last.

## 2026-11-26 · Three Jev scorers (`predictors/card_quality.py`)

Card-level, each a Jev `noul` probability:

- **legible**: would the person understand the card on first read, given their background, initial
  thought and the cards they kept before this deck?
- **colloquial**: everyday talk, not therapy talk or convoluted writing (judged on the card alone).
- **novel**: first defined as "adds something beyond the thought and kept cards". Redefined the same
  day (see below) as 1 − P(it repeats a card already seen in this section).

`predictors/card_quality_logs.py` scores past runs → `data/card_quality.jsonl` (git-ignored).

**Distributions, 118 cards from the 4 runs of 2026-11-26 (Qwen):**

| scorer | mean | median | p10 | notes |
|---|---|---|---|---|
| legible | 0.86 | 0.89 | 0.75 | lows: unknown references ("that mixer", "two seats over"), garbled logic; nearly all first-deck spirals. Kept 0.88 vs dropped 0.86 |
| colloquial | 0.77 | 0.81 | 0.60 | Heal cards 0.66 vs spiral ~0.82; all 11 cards < 0.6 are Heal ("I'm having the thought that…" = 0.13) |
| novel (new definition) | 0.36 | 0.29 | 0.08 | first deck 0.33, follow-up decks 0.15, Heal 0.50; 35% of cards < 0.2. Kept 0.30 vs dropped 0.39: people keep repeats that resonate |

Repeats come from parallel writers that can't see each other (the first deck's 16 calls all reach for
the strongest images: "the professor moved on", "the silence after I spoke") and from follow-up decks
returning to kept scenes.

## 2026-11-26 · Prompt tuning by reflection, on Haiku (`experiments/prompt_opt.py`)

Two prompt slots in `agent.py` (factored out, text unchanged): `SPIRAL_RULES` (imagery, implicit,
grounded) and `HEAL_RULES`. Everything ran on Claude Haiku 5.5 through the `claude` CLI (subscription,
API key removed from its environment), baseline included, so versions compare prompt to prompt.

- Cases: 8 thoughts from `runs/` for first spiral decks (5 train / 3 test); 6 runs rebuilt at the
  moment Heal began, with their real kept storm threads (4 train / 2 test).
- Each round: whole pipeline (writers + rewriter; imagination once per case) → Jev scores → a Haiku
  reflector sees the best-so-far block, the version history and the 10 lowest / 5 highest train
  cards, and rewrites the block. Spiral targets legibility (guard: colloquialism); Heal targets
  colloquialism (guard: legibility). 10 rounds, 3,635 Haiku calls, 0 refusals, 0 failures, ~28 min.
- Best version picked on test, guard may not drop more than 0.02. Outputs: `data/prompt_opt/`
  (git-ignored), report: `experiments/prompt_opt_report.py`.

**Results (test):**

| slot | v0 | best | |
|---|---|---|---|
| Heal (v2) | colloquial 0.713, legible 0.908 | colloquial 0.776, legible 0.933 | cards < 0.75 colloquial 57% → 43%; repeats unchanged (9%) |
| Spiral (v10) | legible 0.877, colloquial 0.841 | legible 0.933, colloquial 0.875 | **rejected**: see below |

Spiral v10 games the legibility scorer: it bans scenario content ("every person, place… must
appear in the thought"), so cards get shorter (25.1 → 17.5 words) and repeat more (within-deck
repeats 40% → 53%). v4 is the middle ground (legible +0.03, repeats 41%) but still holds back
unkept scenarios in the first deck. Root cause: the legibility scorer penalises any person the user
never mentioned, even "my advisor" for a grad student, which is clear to them.

**Decisions pending:** apply Heal v2; fix the legibility scorer (references introduced by who they
are to the person count as legible, bare "the two of them" doesn't); re-run spiral tuning with
repeats as a guard and scenarios required. Production still runs the original prompts.

## 2026-11-26 · Novelty filter in the writers (`agent.py`)

Novelty redefined: a card is a repeat if it shows the same moment, image, detail or worry as a card
the person already saw in this section (spiral or Heal), kept or not, in earlier decks or earlier in
the same deck. (Heal cards are not compared with storm cards: they answer them by design.)

Every writer call now drafts `CANDIDATES` versions (5 at first, 3 since the same day, for cost) of each card (seed: per pattern; operate: per
operator; Heal: per strategy). `Agent.pick` scores them against what's been seen (earlier decks in
the section + cards already accepted into this deck), keeps the most novel if novelty ≥
`NOVELTY_MIN = 0.2`, and otherwise rejects that slot (logged in the step's `rejected`, with every
candidate and its score). Parallel calls are scored against a snapshot; the winner is re-checked
against cards accepted meanwhile. Only the chosen card goes through the rewriter. The page's card
count shrinks as slots are rejected.

**Live test (Qwen4 Max, "awkward in class"):** first deck 16/16 accepted, novelty mostly 0.4–0.7
(was 0.33 mean, 40% < 0.2); follow-up deck 7/9 accepted at 0.29–0.5 (was 0.15 mean), 2 slots
rejected (all 5 candidates 0.05–0.12). Cost: first deck 31 s (was 18 s), first card 17 s (was 9 s),
follow-up deck 58 s.

## 2026-11-26 · Heal v2 applied

`agent.HEAL_RULES` is now the tuned Heal v2 block (first sentence adapted to the 5-candidate drafts).
Live on Qwen4 Max (conversation run, Heal deck rebuilt): 9/9 cards accepted, colloquial mean 0.70
(Qwen Heal before: 0.66), legible 0.90–0.95, novelty 0.46–1.0. Lowest: a name-the-thought card at
0.53 ("That's a guess about…"). Heal deck with 5 drafts per card: 74 s. Spiral prompt unchanged
(v10 rejected; scorer fix and re-tune pending).

## 2026-11-26 · Stricter novelty, continuous follow-ups, 3 drafts

- Novelty bars per phase: first spiral deck 0.5, follow-up decks 0.3 (they extend kept scenes, so they
  read as half-repeats: winners there were 0.29–0.40), Heal 0.5.
- Writers now see what the section has already shown ("don't repeat these moments, images or
  worries"), so more drafts clear the bar; the filter is the backstop.
- Follow-up decks keep coming (safety cap 10, the reward-plateau stop removed) until one comes back
  empty: every draft repeated something, i.e. no new thoughts left. Then the clearing begins at once.
  The page says "Checking if there are any thoughts left…" while a follow-up deck is written.
- `CANDIDATES` 5 → 3 for cost: ~40% fewer writer tokens and Jev novelty calls per deck.
- Renamed: storm "threads" are now "spirals" in code, look-back and docs (`Agent.load` reads old run
  files that still say "threads").
- Renamed: the agent's `sky` (this step's cards) is now `deck`, matching the page; the novelty
  filter's scratch state is `draft`. `Agent.load` maps old run files ("sky" → "deck").

## 2026-11-27 · Simulated session with continuous follow-ups → follow-ups turned off

Qwen4 Max, simulated person, 5 drafts (before the switch to 3), bars 0.5 / 0.3 / 0.5:

| deck | cards shown | rejected | novelty of shown | time |
|---|---|---|---|---|
| first spiral deck | 9 | 7 | 0.54–1.0 | 27 s |
| follow-ups 1–10 | 2–7 each | 2–7 each | mostly 0.30–0.50 | 52–105 s each |
| Heal 1–3 | 4–9 each | 0–2 each | 0.50–1.0 | 61–91 s each |

The spiral never ran dry: at a 0.3 bar every follow-up deck had cards that barely cleared it, the
simulated person kept 3 each time, and seeing the shown cards let writers find just-new angles. It
hit the 10-deck cap. Decision: no follow-up decks (`OPERATE_STEPS = 0`): first spiral deck → Heal.
Novelty bar 0.5 for both. The first deck can now be shorter than 16 (9 here); the intro says "up to".

## 2026-11-27 · Spiral v10 on trial

At the user's request, `agent.SPIRAL_RULES` is now the tuned spiral v10 block, to try in the app.
Known trade-off (see the tuning entry): it keeps imagined scenario content out of the cards, so they
are shorter and closer to the person's own words. The original block is IMAGERY + IMPLICIT + GROUNDED
(git history / `data/prompt_opt/v0/prompts.json`).

## 2026-11-27 · Novelty bar 0.35

With spiral v10 the user's session kept 3 of 16 spiral cards at 0.5 (v10 confines every card to
the thought's own words, so the patterns repeat each other). Best draft per slot in that deck, as an
upper bound: 0.50 → 3 cards, 0.45 → 6, 0.40 → 9, 0.35 → 10, 0.30 → 14, ≤ 0.20 → 16. Set to 0.35 for
the spiral deck and Heal, keeping spiral v10 on trial.

Also fixed: `tracing.score_session` sent both trace id and session id, which Langfuse rejects, so
session-level scores (surveys, feeling change, reward totals) never reached Langfuse; it now sends
the trace id only. Run files always had them.
