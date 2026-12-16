# lemmespiralforyou ❤

*have a thought that keeps you away from being present? lemme spiral for you.*

A web app and research study. A person shares the thought that keeps them from being present and a
one-sentence background. An agent then writes their spiral back to them as cards: what the thought
does when it runs, in their own world. Then it helps them out of it with reappraisal cards. The
person keeps or drops each card by swiping. The study is an A/B test of that experience (A) against
a static page of psychological content (B). It is measured with pre/post surveys.

- **Live:** the Cloudflare deployment (see [Deploying](#deploying)). Participants need an invite link.
- **Admin panel:** `/admin?token=…`, with invite links, results, A vs B, and agent mechanics.
- **Progress log:** `docs/card_quality_log.md`, a dated entry for every change to cards, filters
  and the study.
- **Paper:** [`report.pdf`](report.pdf), [`supplementary_materials.pdf`](supplementary_materials.pdf).
  In-lab study, n = 9 (6 A, 3 B): decentering rose 1.5 points in A (exact p = .063), no clear
  difference from B. Main failure: spiral cards that invent context.

## The study

```
booking (Calendly) ─► /join ─► pre-survey ─► "all set"            (once, on its own)
invite link ─► start ─┬─ A: spiral ─► heal ─► post-survey ─► look back ─► thank you
                      └─ B: content page ─► feeling ─► post-survey ─► thank you
```

**Invite codes are participant ids.** Each person has their own code (`/?invite=CODE`), and their
pre-survey, their one session, its post-survey (and, in the lab, their heart-rate file) are all kept
under it. Codes come from the admin panel, or automatically from a booking: Calendly's confirmation
page redirects to `/join?k=JOIN_KEY`, which makes a code (arm at random) and opens its pre-survey;
the "all set" screen shows the code and the person's link for the session. The redirect must not
pass event details, so no name or email reaches the app. Without a code the page says "This is an
internal study". When someone presses BEGIN, the server assigns them A or B at random (unless the
code is fixed to one arm, for testing). The arm never appears in the URL. The stage names (spiral ·
heal · look back) appear only after BEGIN, and only in A.

**Pre-survey (its own page, once per code).** `/presurvey?invite=CODE`; the invite link sends
people there first if it isn't done. It asks what makes them spiral (in their own words), how they
feel when their thoughts spiral (46 feeling words), a few SES questions (education, parents'
education, occupation, household income, the MacArthur ladder) and the EQ decentering subscale,
with a divider before each section. Each answer is kept as it comes in (table `presurveys`). Every
session started with the code begins from it: its feeling words are the session's first feeling,
and its answers are the session's pre-survey. A session can't start without it, and each code
starts one session only.

**Start.** The person enters three things, and BEGIN unlocks only when all three are given:
- the thought;
- their background in one sentence: `[Role] at [where], [age] years old, [relationship status], [gender]`;
- what may be kept: full, limited, or don't share (see [Privacy](#privacy)).

The session is saved as soon as it starts and again after each questionnaire, not only at the end.

**A · treatment (the agent).**
- **Spiral.** One deck of cards, one per rumination pattern, written into the person's own
  situation. Each card is hinged: drag it right to keep it, left to drop it. You can also edit it
  (E) or undo (Z).
- **Heal.** Each kept spiral gets three reappraisals from the decommit strategies. Reappraisal work
  starts as soon as a spiral card is kept, so the wait after the spiral deck is short.
- **Post-survey**, then the **look back**: each spiral from start to finish, the patterns the
  person ran on, and their spirals by feeling.

**B · control.** "This system uses AI to find psychological content relevant to the thought you
shared." The page shows the thought and lists the rumination and reappraisal patterns as toggles.
The Next button appears after 10 seconds. Then a feeling check and the post-survey. B makes no model
calls. The server records time on the page and which toggles were opened.

**Post-survey.** EQ decentering again (each item shows the answer they gave in the pre-survey,
marked "before"), R2T2 (reflection, rumination, self-focused thinking), and TSRI insight. The app
questionnaires say "the app" throughout (the published items say "this technology" / "the
system"). Scores are kept as means and as sums. Rumination items are worded negatively, and the page
warns that a high score means "more" on those. Items, scoring and references are in `surveys.py`. The surveys use a neutral grey
palette, so neither stage's colours sway the answers.

**Outcomes** (`metrics.py`, shown in the admin panel):

| Outcome | Measure |
|---|---|
| decentering | EQ decentering subscale, pre → post (11–55) |
| feeling | Δvalence and Δarousal of the words named, start → after Heal (A) or after the content page (B), word-level NRC VAD |
| reflection / rumination | R2T2 subscale means, 1–5, post only |
| insight | TSRI insight subscale, 1–7, post only |
| agent mechanics (A) | cards shown / kept / filtered, legibility, colloquialism and novelty of shown cards, tokens, cost, time to first card, session length |

## How the agent works

The agent holds a **belief** over the 18 Thornton & Tamir emotional states. The belief starts from
the feeling words the person named. After each deck it moves with the state-transition data and the
feelings of the cards they kept (`emotions.py`, `docs/affect_simple.md`). The **environment**
(`env.py`) is the person: a hidden state the agent never sees, read by the Jev predictors. It gives
the reward (spiral: −Δvalence − 0.5·Δarousal; heal: +Δvalence − 0.5·Δarousal).

**Writing a card** (`agent.py`):
1. **Imagination.** One call imagines scenarios about the person's life from their background and
   thought: two per question, with questions per rumination pattern (`actions.py`). Scenarios tell
   the writers who people are; they never add content the person didn't mention.
2. **Tools.** The spiral tools write one card per pattern (16 patterns). The heal tools write one
   per reappraisal strategy (3 of the 7 decommit strategies per kept spiral). Each tool sees the
   thought, the background, how the person likely feels now, where it likely goes next, and the
   cards already shown. The writer is **Claude Opus 5.5** on the Anthropic API (`MODEL_ID`,
   effort low, cached system prompt). A call Claude refuses or fails is written by
   `qwen/qwen4-max` on OpenRouter instead, pinned to Alibaba with data collection denied, so a
   person never waits on an empty card. Refusals and fallbacks are counted per session (`llm.py`).
   In a replay of 4 real thoughts, Claude refused none of 162 calls (`experiments/claude_writer_test.py`).
3. **Filters.** Each tool drafts 3 candidates. Jev scores how much each one *repeats* a moment
   already shown, and the most novel is kept if its novelty is at least 0.35. That card must also
   score at least 0.6 on legibility and on colloquialism; otherwise the next most novel is tried.
   A slot with no candidate that passes is dropped. The filters are in `predictors/card_quality.py`.
4. **Rewrite.** A last pass grounds the card in what the person actually said.

The spiral and heal system prompts were tuned with reflective prompt optimization: 10 rounds with a
Haiku actor and reflector through the Claude CLI (subscription, not API credits), scored by Jev on
held-out sessions. See `experiments/prompt_opt.py` and the log.

## Run it locally

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                       # fill in the keys (see below)
.venv/bin/python fetch_vad.py              # the NRC VAD lexicon: not redistributable, so not in git
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8005
```

Open the admin panel (`http://localhost:8005/admin`; from another machine, add `?token=…`), create
an invite link, and open it.

**Environment (`.env`)**

| Variable | |
|---|---|
| `OPENROUTER_API_KEY` | Jev, and the Qwen writer (the fallback, or the writer when `MODEL_ID` isn't Claude) |
| `ANTHROPIC_API_KEY`, `MODEL_ID=claude-opus-5-5` | Claude as the writer; `WRITER_EFFORT` (default `low`), `FALLBACK_MODEL` (default `qwen/qwen4-max`) |
| `ADMIN_TOKEN` | opens `/admin?token=…` from other machines (and on the deployment); without it, localhost only |
| `JOIN_KEY` | turns on `/join?k=…`, the Calendly booking redirect that makes a code per person; without it, `/join` is off |
| `SUPABASE_URL`, `DATABASE_PASSWORD` | storage in Supabase Postgres; without them, files under `runs/` |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | tracing (full-disclosure sessions only); `TRACE=0` turns it off |
| optional | `PROVIDER` (`any` = zero-data-retention routing for Qwen), `EFFORT` (Qwen's), `JEV_MODEL`, `SUPABASE_POOLER`, `STORE=files`, `YOUR_TURN=1` (an extra reflection chapter, off) |

**Other ways to run it**
- `.venv/bin/python app.py`: a session in the terminal.
- `.venv/bin/python run.py "…"`: a simulated person, for testing the agent.

## Storage

Saved sessions, invite links and scenario logs live in **Supabase Postgres** (`store.py`, schema in
`supabase/schema.sql`). The server connects as the database owner through Supabase's IPv4 session
pooler with `DATABASE_PASSWORD`. Row-level security is on with no policies, and the API roles have no
table privileges, so the publishable key can read nothing.

| Table | |
|---|---|
| `runs` | one saved session (`data` jsonb, as much as the person agreed to keep), with `arm`, `invite`, `privacy` and `internal` as columns |
| `invites` | code, label, arm (`random` / `A` / `B`), active, uses |
| `presurveys` | one per invite code: what makes them spiral, the feeling words, SES and EQ answers, and the session it started (`data` jsonb) |
| `scenarios` | the imagination tool's scenarios per session (full disclosure only) |

```bash
.venv/bin/python store.py status     # which store, rows in each table
.venv/bin/python store.py init       # create the tables (idempotent)
.venv/bin/python store.py pull       # mirror the database into runs/, for the offline scripts
.venv/bin/python store.py push       # upload runs/ (upsert)
```

The offline scripts (`report.py`, `rescore.py`, `predictors/`, `experiments/`) read `runs/`, so run
`pull` first. Sessions deleted in the admin panel are soft deleted: they keep a `deleted` timestamp
and stay in the database.

## Admin panel

`/admin?token=…`
- **Invite links:** create a link (label, random or fixed arm) and copy it. Each link shows its
  starts, saved sessions per arm, and an activate/deactivate switch. **delete N / restore N** soft
  deletes that link's results.
- **Models:** the writer and predictor models each session used, with call counts, and how many
  writer calls fell back from Claude to Qwen (recorded from 28 Nov).
- **Results:** only sessions from invite links (a checkbox brings back older ones). It shows the
  means across sessions, A vs B, the agent-mechanics tiles, then each session. Each session opens
  to its breakdown: SES, every survey item before and after, the kept cards and the run, the
  control-page details, and per-deck mechanics with usage and cost.
- Internal test sessions (`"internal": true`) are kept but never shown.

## Privacy

The first screen asks what may be kept:
- **Full:** the background sentence, thought, survey answers, kept cards and the session's logs.
  Traced to Langfuse.
- **Limited:** the background sentence, thought and survey answers, plus usage and timing numbers.
  No cards, no logs, no traces.
- **Don't share:** nothing is saved or traced.

`run.save` writes only what was agreed, and `tracing.mute` keeps non-full sessions out of Langfuse.
Whatever the choice, what the person writes is sent to the writer model (Claude by Anthropic, with
Qwen via OpenRouter as the fallback) and to Jev (TypeSafe via OpenRouter). The start page names the
writer actually configured (`/api/config` → `writer`). The page never asks for a name or email.
`.env`, `runs/`, the Jev cache, predictor data and the NRC lexicon are git-ignored and stay out of
the Docker image.

## The heart-rate monitor (lab laptop)

During a session the participant sits at the lab laptop wearing a COOSPO HW807 armband. The monitor
runs on that laptop (Bluetooth reaches only a few metres), not on Cloudflare; the experience itself is
the live site, opened in the laptop's browser.

**Every session:** double-click **`Heart Rate Monitor.command`** in this folder. It opens
http://localhost:8006: type the participant's invite code, press **New session**, and the 3-minute
baseline starts. Live heart rate, HRV, the baseline and the calendar reminders are on the page. Every
recording is kept on the laptop (`data/hr/`) and uploaded under the invite code (table `heartrate`)
every 20 seconds; the admin panel shows it next to the person's pre-survey (**view** on their invite
code, or inside their session). Close the Terminal window to stop it.

**Setting up a laptop (once):**
1. Clone the repo. Python 3.11+ must be installed (python.org); the first double-click sets up
   `.venv` and installs `requirements-lab.txt` (a minute or two). macOS asks once to allow Terminal
   to use Bluetooth: allow it.
2. Copy `.env.example` to `.env` and fill in `SUPABASE_URL`, `DATABASE_PASSWORD`,
   `HR_SOURCE=armband` (`HR_NAME=HW807` if other straps are nearby) and, for the reminders,
   `CALENDAR_ID`.
3. Calendar reminders (optional): the study calendar must be shared with your Google account. Put the
   OAuth client file in `data/google/credentials.json` (ask whoever set it up; it is not in git), then
   run `.venv/bin/python calendar_feed.py --calendars`: it signs you in once and lists calendar ids.
   `study_ics.py` makes a session's reminder events as an .ics file to import into that calendar.
4. No armband at hand: `HR_SOURCE=sim:60` in `.env` simulates a rise after 60 seconds.

## Deploying

The app runs on **Cloudflare Containers**. A Worker (`worker/index.ts`) sends every request to one
container built from the `Dockerfile` (`wrangler.jsonc`). There is exactly one instance on purpose:
live sessions and their 30–90 s of background model calls are kept in that server's memory.
Storage is Supabase, so the container itself holds nothing that must survive.

- **Plan:** Workers Paid ($5/month), which includes some container time. The "basic" instance
  (1/4 vCPU, 1 GiB) costs about $10–15/month in total if it never sleeps.
- **Sleep:** the container sleeps after 2 hours without a request. A session sends requests with
  every swipe, survey answer and wait, so it never sleeps mid-session. Waking takes a few seconds.
- **Redeploying restarts the container:** sessions in progress are lost. Cloudflare rolls the new
  version out *after* `wrangler deploy` returns (up to a minute or two), so deploy when nobody is
  mid-session (`npx wrangler tail` shows live requests).
- **Changed vars or secrets need a restart:** a rollout swaps the image but keeps the environment the
  container was first started with. After changing `vars` in `wrangler.jsonc` or a secret, run
  `curl -X POST "https://<site>/__restart?token=$ADMIN_TOKEN"`. The next request starts the container
  with the current values. The start page's consent line shows which writer is live.

**First time**
```bash
npm install                                   # wrangler and @cloudflare/containers
npx wrangler login                            # opens the browser
# secrets: each prompts for the value (or pipe it in)
for k in OPENROUTER_API_KEY ANTHROPIC_API_KEY ADMIN_TOKEN JOIN_KEY SUPABASE_URL DATABASE_PASSWORD \
         LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_BASE_URL; do npx wrangler secret put $k; done
```

**Every deploy** (Docker must be running; the image is built locally from this folder, so
`data/nrc_vad/words.csv` must exist: run `fetch_vad.py` once)
```bash
npx wrangler deploy                           # builds linux/amd64, pushes, updates the Worker
npx wrangler tail                             # live logs (also in the dashboard: Workers → Containers)
```
The first deploy takes a few minutes before the container answers. The site is served at
`https://lemmespiralforyou.<your-subdomain>.workers.dev`. A custom domain can be added in the
Cloudflare dashboard. Link previews (title, description and `og.png`) follow whatever address the
page is opened at.

Any Docker host works too: build the `Dockerfile`, pass the same environment variables, and keep it
to one always-on instance.

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI server: the session API the page polls, invites, A/B assignment, the control arm, surveys, admin API, link previews and icons. |
| `static/index.html` | The participant page: invite gate, start, feeling chips, surveys, card decks (touch and mouse), look back, control page. |
| `static/admin.html` | The admin panel. |
| `agent.py` | The agent: belief, imagination, the spiral and heal tools, the novelty and quality filters, heal jobs started at swipe time, the rewrite, the log. |
| `actions.py` | The 16 rumination patterns (and their imagination questions), 10 operators, 19 reappraisal strategies, and the context every tool sees. |
| `emotions.py` | The 18 states, transition data, valence and arousal, belief updates, the reward, word-level VAD. |
| `env.py` | The environment: the person's hidden state, the Jev predictors, the reflection chapter, simulated and terminal people. |
| `surveys.py` | The questionnaires (SES, EQ decentering, R2T2, TSRI insight): items, scoring, schedule. |
| `metrics.py` | The session's evaluation: feeling, surveys, per-deck mechanics. |
| `store.py` | Storage: Supabase or files, plus its command line. `supabase/schema.sql` holds the tables. |
| `run.py` | Saving a session (privacy-aware), the simulated-person runner. |
| `llm.py`, `jev.py` | The writer model and Jev clients (OpenRouter); Jev answers are cached. |
| `meter.py`, `tracing.py` | Per-session usage and cost; Langfuse tracing with muting. |
| `predictors/` | The Jev predictors (emotion, rumination, reappraisal, relevance) and the card-quality scorers (legibility, colloquialism, novelty). See `docs/predictors.md`. |
| `vocab.py` | The 46 feeling words, the only thing the agent and the environment share. |
| `lookback.py`, `report.py`, `rescore.py`, `charts.py` | The look-back, and offline reports over `runs/`. |
| `experiments/` | Prompt optimization (`prompt_opt.py`) and the paper figures (`fig_*.py` → `images/`). |
| `docs/` | Design notes (`agent_design.md`, `agent_spaces.md`, `affect_simple.md`), predictors, and the progress log. |
| `Dockerfile`, `wrangler.jsonc`, `worker/`, `package.json` | The deployment. |
| `monitor.py`, `static/monitor.html`, `Heart Rate Monitor.command` | The heart-rate monitor on the lab laptop: live view, recording, upload under the invite code. |
| `hr.py`, `hrv.py`, `calendar_feed.py`, `study_ics.py` | The armband over Bluetooth, HRV (RMSSD), Google Calendar reminders, the study's reminder .ics files. |
| `data/thornton_tamir_2017/` | The transition data (CC-BY 4.0). |
