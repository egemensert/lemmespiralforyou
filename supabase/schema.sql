-- lemmespiralforyou storage. Applied by `python store.py init` (idempotent).
-- Row-level security is on with no policies: the publishable (anon) key can read or write nothing.
-- Only the server, connecting as the database owner with DATABASE_PASSWORD, can.

-- A saved session, as much of it as the person agreed to share (run.save builds `data`).
-- The columns after `data` are copies of its fields, for filtering in the Supabase table view.
create table if not exists runs (
    id         text primary key,                          -- e.g. 20261127-201521-fc2122c368
    data       jsonb not null,
    updated_at timestamptz not null default now(),
    saved_at   text    generated always as (data->>'saved_at') stored,
    arm        text    generated always as (coalesce(data->>'arm', 'A')) stored,
    invite     text    generated always as (data->>'invite') stored,
    privacy    text    generated always as (data->>'privacy') stored,
    source     text    generated always as (data->>'source') stored,
    internal   boolean generated always as (coalesce((data->>'internal')::boolean, false)) stored
);
create index if not exists runs_invite on runs (invite);

-- Invite links: one code, any number of people; arm is random (the study) or fixed to A or B.
create table if not exists invites (
    code    text primary key,
    label   text not null default '',
    arm     text not null default 'random' check (arm in ('random', 'A', 'B')),
    active  boolean not null default true,
    created timestamptz not null default now(),
    uses    integer not null default 0
);

-- The pre-survey, one per invite code (the participant's id): the first feeling and the pre
-- questionnaires, taken once on their own page (/presurvey) before any session.
create table if not exists presurveys (
    code       text primary key references invites (code),
    data       jsonb not null,
    updated_at timestamptz not null default now()
);

-- The heart-rate monitor's recordings (monitor.py on the lab laptop), one per monitor session, under
-- the participant's invite code: every beat, the baseline and the calendar reminders.
create table if not exists heartrate (
    id         text primary key,                          -- e.g. 2026-12-03_101500_72TGF8
    invite     text not null references invites (code),
    data       jsonb not null,
    updated_at timestamptz not null default now()
);
create index if not exists heartrate_invite on heartrate (invite);

-- The imagination tool's scenarios per session, rewritten as they are kept or dropped ("full" only).
create table if not exists scenarios (
    id         text primary key,                          -- the session id
    data       jsonb not null,
    updated_at timestamptz not null default now()
);

alter table runs      enable row level security;
alter table invites   enable row level security;
alter table scenarios enable row level security;
alter table presurveys enable row level security;
alter table heartrate  enable row level security;

-- And no table privileges at all for the API roles, so the tables aren't reachable through the REST API.
revoke all on runs, invites, scenarios, presurveys, heartrate from anon, authenticated;
