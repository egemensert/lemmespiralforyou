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

## 2026-11-27 · Every kept spiral card goes to Heal

`MAX_SPIRALS` 3 → None: every spiral card the person keeps becomes a spiral the clearing works on
(K = 3 strategies each), not just the 3 the belief rated most likely. The novelty filter (0.35)
trims Heal cards that repeat earlier ones. A Heal deck can now be large (10 kept → up to 30 cards);
its spirals are written in parallel, so the wait grows less than the card count.

## 2026-11-27 · Legibility and colloquialism filter

Scored every draft of the flatmate session (`20261127-184804-b7c8060b3d`, 102 drafts; until now only
novelty was logged per draft). The spiral prompt (v10) scores well; Heal is the weak stage: legibility
median 0.79 (min 0.32), colloquialism median 0.74. Shown cards included "Enjoying my own evening
doesn't mean her maybe was good enough." (legibility 0.32) and imagined facts ("She moved in with her
best friend…", 0.44; "Nobody in the lab heard…", 0.50/0.54).

Thresholds simulated on that session (a slot survives if some draft clears novelty ≥ 0.35 and both):

| legible / colloquial | spiral slots kept | heal slots kept |
|---|---|---|
| 0.5 / 0.5 | 15/15 | 15/16 |
| **0.6 / 0.6** | **14/15** | **14/16** (3 switch to a cleaner draft) |
| 0.7 / 0.6 | 14/15 | 11/16 |
| 0.75 / 0.6 | 14/15 | 10/16 |

Set `QUALITY_MIN = {"legible": 0.6, "colloquial": 0.6}` in `agent.py`. `Agent.pick` now scores each
draft for novelty, legibility (with the person's background, thought and kept thoughts) and
colloquialism in parallel; a draft is eligible only if it clears all three, and the most novel eligible
draft is shown. Rejected slots record why (`novelty` or `quality`); every draft's three scores are
logged in `candidates`. A score Jev can't give counts as a pass.

Live check (Qwen4 Max, flatmate thought): spiral deck 12 shown / 4 rejected (all for novelty), 28 s;
Heal deck 9/9 shown, 81 s; lowest shown card 0.60 legibility / 0.60 colloquialism.
- Cheaper quality check: novelty is scored for every draft; legibility and colloquialism only for the
  most novel draft that clears novelty, then the next if it fails. Live (same thought): spiral deck 35 s,
  13 shown, 3 rejected for novelty, quality scored on 13 drafts; Heal deck 94 s, 9/9 shown, quality
  scored on 14 drafts (was 27). About half the quality calls, but no faster: the Heal wait is mostly
  the writer's 3-draft calls and the rewriter, which vary run to run. Lowest shown: 0.67 / 0.60.
- Figure `images/novelty_flow.png` now has a quality band after each novelty band.

## 2026-11-27 · Why Heal got slower, and the fix

Timed one Heal deck (3 kept spirals, Qwen4 Max): the Heal writer (3 strategies × 3 drafts in one
structured call) took 47 s on average (max 57 s); the rewriter ~6 s per card, in parallel; the 52 Jev
calls (novelty + quality) 0.3 s each. So the filters were not the cost: one call writing 9 drafts was.

Two changes:
- `Agent.heal_drafts` makes one call per strategy (3 drafts each), in parallel.
- Heal jobs start at swipe time: when a spiral card is kept on the page (`/swipe`), its heal call starts
  (`Agent.prefetch_heal`, with the edited text if the card was rewritten); an undone keep cancels it;
  `reappraise` uses a finished job if it answers the same text, otherwise writes it then.

| Heal deck, after the spiral deck is sent | total | first card |
|---|---|---|
| one call per spiral (before) | 66–94 s | 46–50 s |
| one call per strategy | 62 s | 34 s |
| one call per strategy + jobs started at swipe time (deck sent 25 s after the first keep) | 31 s | 19 s |

Only the first Heal deck is prefetched; "keep healing" decks are written when asked for.

## 2026-11-27 · A/B test

Each web session is assigned an arm at random (50/50; `?arm=A` / `?arm=B` on the page forces one), saved
as `arm` in the run file. A (treatment): the agent as above. B (control): the same first screen,
feeling chips and pre-survey; then one page, "This is an AI-generated system that finds psychological
content relevant to the thought you shared", listing the 16 rumination patterns and the 7 reappraisal
strategies as toggles (what each does, an example, the source); Next appears after 10 s; then the same
feeling chips (the control's end point for Δvalence/Δarousal), the post-survey and a thank-you. No
model calls in B. Recorded: time on the page and the toggles opened (`psyche.control`). The admin panel
shows each session's arm, filters by arm, and compares A vs B on the survey outcomes.

## 2026-11-27 · invite links replace the `?arm=` override

The page now needs an invite link (`/?invite=CODE`). Codes are made in the admin panel (Invite links:
a label and an arm, random by default, or fixed to A or B) and stored in `runs/invites/invites.json`.
One code serves any number of people; each person who presses BEGIN with a random code gets A or B
by coin flip on the server, so the arm never appears in the URL. A code can be deactivated; without a
valid code the page says "This is an internal study" and asks for a sign-in link, and the server
refuses to start a session (403). Each saved run records its `invite`; the admin table shows per code
how many people started and how many sessions were saved per arm. Link previews: title
"lemmespiralforyou ❤", the lowercased tagline, and `static/og.png` (1200×630, the storm sky).
Tested on the stub server: 6 starts on one code split 3 A / 3 B; a deactivated code is refused.

## 2026-11-27 · storage moved to Supabase

Saved sessions, invite codes and scenario logs now live in Supabase Postgres (tables `runs`,
`invites`, `scenarios`; `supabase/schema.sql`) through `store.py`, instead of files under `runs/`.
The server connects as the database owner via the IPv4 session pooler with `DATABASE_PASSWORD`; the
tables have row-level security on, no policies, and no privileges for the anon/authenticated roles,
so the publishable key reads nothing. All 21 existing sessions and 30 scenario logs were uploaded
(checked identical). `STORE=files` keeps the old file storage. `python store.py pull` mirrors the
database into `runs/` for the offline scripts (report.py, rescore.py, predictors/, experiments/). The
Jev cache stays a local file.

## 2026-11-27 · control page wording

Control (B) page lead changed from "This is an AI-generated system that finds psychological content
relevant to the thought you shared." to "This system uses AI to find psychological content relevant to
the thought you shared." ("AI-generated" read as low-effort). Sessions before this saw the old line.

## 2026-11-27 · admin: invite-only view, soft delete by invite

The admin panel shows only sessions started from an invite link (a checkbox brings back the older
ones). Each invite row has "delete N" / "restore N": a soft delete that stamps the link's saved
sessions with `deleted` (the rows stay in Supabase) and leaves them out of every tile, the A vs B
table and the list. `store.py pull` copies the stamp too, so offline scripts can skip those runs.

## 2026-11-27 · deployed on Cloudflare Containers

Live at https://lemmespiralforyou.goofball.workers.dev (first deployed at the egemensert subdomain, renamed the same day). A Worker (`worker/index.ts`) routes every
request to one container (`Dockerfile`, basic: 1/4 vCPU, 1 GiB; `max_instances: 1`, since live
sessions are in memory), which sleeps after 2 h without requests. Secrets are Worker secrets passed
into the container's environment; storage is the same Supabase database as the local server. New
ADMIN_TOKEN for both. Checked live: invite gate, start page, icons, link previews (og:image on the
public address), admin panel reading all sessions from Supabase. Redeploy: `npx wrangler deploy`
(Docker running); it restarts the container, so not while someone is mid-session.

## 2026-11-27 · Claude Opus 5.5 writes the cards (Qwen fallback)

`llm.py`: with `MODEL_ID=claude-opus-5-5` the writer calls go to the Anthropic API (structured JSON
output, effort low via `WRITER_EFFORT`, cached system prompt); a refusal or error falls back to
`qwen/qwen4-max` for that call, counted as `writer_refusals` / `writer_fallbacks`. Every call also
counts per model (`model:<id>` in the session's usage), shown in the admin panel.

Replay (`experiments/claude_writer_test.py`): 3 real thoughts from full-disclosure sessions and one
synthetic ("I'm a failure and I'll never be good enough for anyone."); imagination, spiral deck,
first three kept, heal deck.
- effort high (by accident: Claude Code sets CLAUDE_EFFORT in its shells, hence WRITER_EFFORT):
  163 calls, 0 refused; $0.87–1.16 per session; 73–94 s.
- effort low: 162 calls, 0 refused, 0 errors; **$0.45–0.53 per session** (≈140k in / 10k out);
  76–82 s. Spiral decks were short: **5–7 of 16 cards**; the novelty filter dropped 9–11 slots per
  deck (Qwen, same filter: ~12 of 16 shown). Heal decks were full (8–9 cards, 0–1 dropped).
  Opus stays very close to the thought's own words, so its candidates repeat the same moment.

Deployed: Opus is the live writer (start page: "AI models (Claude by Anthropic, with Qwen via
OpenRouter as a backup)"); first live deck: 9 spiral cards. Worker `POST /__restart?token=…` restarts
the container so changed vars/secrets apply (a rollout keeps the old environment).
