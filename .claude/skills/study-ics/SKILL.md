---
name: study-ics
description: Make the .ics calendar file for a lemmespiralforyou user-study session (a quiet baseline, then reminders for the participant's dreaded events), ready to import into the lemmespiralforyou Google calendar. Use when the user says a study session or participant is starting, or asks for study events or an .ics.
---

# Study session calendar

A study session needs calendar reminders that land after a quiet baseline. `study_ics.py` writes
them as a .ics file; the researcher imports it into the lemmespiralforyou Google calendar, and
`calendar_feed.py` (already connected) picks up the reminders.

## 1. Gather (ask only for what's missing, in one question)

- **Invite code** of the participant (from the admin panel), like `K7MQ2P`: their id everywhere. Never a name.
- **Start**: default the next 5 minutes. Accepts `now`, `+30`, `15:00`, `3:00pm`, or ISO.
- **Events**: the titles the participant is dreading (a deadline, a presentation, a person), in
  the order the reminders should land. If none are given, offer the defaults: *Thesis talk*, *Paper
  draft due*, *1:1 with advisor*.
- Timing, only if the user mentions it: `--baseline` (quiet minutes, default 10), `--reminder`
  (minutes before each event, default 10), `--gap` (minutes between reminders, default 1).

## 2. Make the file

```
.venv/bin/python study_ics.py K7MQ2P --start 15:00 --event "Thesis talk" --event "Paper draft due"
```

## 3. Reply

- The file's absolute path, and the timeline the script printed.
- How to import: Google Calendar on the web → ⚙ **Settings** → **Import & export** → **Select file
  from your computer** → **Add to calendar: lemmespiralforyou** → **Import**.
- Import before the first reminder. The armband should be on from the session start, so the
  baseline is quiet.

## 4. Check the import

When the user says it's imported, run `.venv/bin/python calendar_feed.py`. Every event should be
listed with its reminder at the planned time. An event that's missing from the list came in without
its reminder: say which, and suggest adding a 10-minute notification to it by hand in Google Calendar.

## Privacy

Event titles can be personal. The files stay in `studies/` (git-ignored); don't send them anywhere
or paste them into anything outside this machine.
