"""Where saved sessions, invite codes, pre-surveys, heart-rate recordings and scenario logs live.

Supabase Postgres when SUPABASE_URL and DATABASE_PASSWORD are set (or STORE=supabase), else files
under runs/ as before (STORE=files forces that). The server connects as the database owner through
Supabase's IPv4 session pooler; the tables have row-level security on and no policies, so the
publishable key can't read them (supabase/schema.sql).

    .venv/bin/python store.py status      which store, and how many rows / files
    .venv/bin/python store.py init        create the tables (idempotent)
    .venv/bin/python store.py push        upload runs/*.json and runs/imagination/*.json (upsert)
    .venv/bin/python store.py pull        mirror the database into runs/, for the offline scripts
                                          (report.py, rescore.py, predictors/, experiments/)
"""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")
RUNS = HERE / "runs"
INVITES_FILE = RUNS / "invites" / "invites.json"
SCENARIOS_DIR = RUNS / "imagination"
PRESURVEYS_DIR = RUNS / "presurveys"
HEARTRATE_DIR = RUNS / "heartrate"
NAME = re.compile(r"^[\w-]+$")

_url, _password = os.environ.get("SUPABASE_URL", ""), os.environ.get("DATABASE_PASSWORD", "")
KIND = os.environ.get("STORE") or ("supabase" if _url and _password else "files")


def _dsn():
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    ref = re.match(r"https?://([^.]+)\.", _url).group(1)
    host = os.environ.get("SUPABASE_POOLER", "aws-1-us-east-2.pooler.supabase.com")   # session mode, IPv4
    return {"host": host, "port": 5432, "user": f"postgres.{ref}", "password": _password,
            "dbname": "postgres", "sslmode": "require", "connect_timeout": 10}


# ---------------------------------------------------------------- Postgres: one shared connection
# Traffic is a few writes per session, so one autocommit connection behind a lock is enough; it is
# reopened once if the pooler dropped it.

_conn, _lock = None, threading.Lock()


def _q(sql, args=()):
    global _conn
    import psycopg
    from psycopg.rows import dict_row
    with _lock:
        for attempt in (0, 1):
            try:
                if _conn is None or _conn.closed:
                    dsn = _dsn()
                    _conn = (psycopg.connect(dsn, autocommit=True, row_factory=dict_row, prepare_threshold=None)
                             if isinstance(dsn, str) else
                             psycopg.connect(**dsn, autocommit=True, row_factory=dict_row, prepare_threshold=None))
                with _conn.cursor() as c:
                    c.execute(sql, args)
                    return c.fetchall() if c.description else []
            except psycopg.OperationalError:
                _conn = None
                if attempt:
                    raise


def _jsonb(d):
    from psycopg.types.json import Jsonb
    return Jsonb(d)


def _invite_row(r):
    return {**r, "created": r["created"].strftime("%Y-%m-%dT%H:%M:%S")} if r else None


# ---------------------------------------------------------------- sessions

def save_run(name, data):
    """Write (or rewrite) one saved session under its name, e.g. 20261127-201521-fc2122c368."""
    assert NAME.match(name), name
    if KIND == "supabase":
        _q("insert into runs (id, data) values (%s, %s) "
           "on conflict (id) do update set data = excluded.data, updated_at = now()", (name, _jsonb(data)))
    else:
        RUNS.mkdir(exist_ok=True)
        (RUNS / f"{name}.json").write_text(json.dumps(data, indent=2))
    return name


def load_run(name):
    if not NAME.match(name):
        return None
    if KIND == "supabase":
        rows = _q("select data from runs where id = %s", (name,))
        return rows[0]["data"] if rows else None
    f = RUNS / f"{name}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def runs():
    """Every saved session, newest first, as (name, data)."""
    if KIND == "supabase":
        return [(r["id"], r["data"]) for r in _q("select id, data from runs order by id desc")]
    out = []
    for f in sorted(RUNS.glob("*.json"), reverse=True):
        try:
            out.append((f.stem, json.loads(f.read_text())))
        except json.JSONDecodeError:
            continue
    return out


def run_arms():
    """(invite, arm, deleted) of every saved session: enough to count sessions per invite and arm."""
    if KIND == "supabase":
        return [(r["invite"], r["arm"], r["deleted"]) for r in _q("select invite, arm, data ? 'deleted' as deleted from runs")]
    return [(d.get("invite"), d.get("arm", "A"), "deleted" in d) for _, d in runs()]


def delete_invite_runs(code, deleted=True):
    """Soft delete (or restore) every saved session started from an invite code: the session keeps
    all its data and gets a "deleted" timestamp, which the admin panel leaves out. Returns how many."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    if KIND == "supabase":
        if deleted:
            rows = _q("update runs set data = data || jsonb_build_object('deleted', %s::text), updated_at = now() "
                      "where invite = %s and not data ? 'deleted' returning id", (stamp, code))
        else:
            rows = _q("update runs set data = data - 'deleted', updated_at = now() "
                      "where invite = %s and data ? 'deleted' returning id", (code,))
        return len(rows)
    n = 0
    for name, d in runs():
        if d.get("invite") == code and ("deleted" in d) != deleted:
            if deleted:
                d["deleted"] = stamp
            else:
                d.pop("deleted")
            save_run(name, d)
            n += 1
    return n


# ---------------------------------------------------------------- invites

_files_lock = threading.Lock()


def _invites_file():
    return json.loads(INVITES_FILE.read_text()) if INVITES_FILE.exists() else {}


def _invites_write(invites):
    INVITES_FILE.parent.mkdir(parents=True, exist_ok=True)
    INVITES_FILE.write_text(json.dumps(invites, indent=2))


def invites():
    """All codes, newest first."""
    if KIND == "supabase":
        return [_invite_row(r) for r in _q("select * from invites order by created desc")]
    return sorted(_invites_file().values(), key=lambda x: x["created"], reverse=True)


def invite(code):
    if KIND == "supabase":
        rows = _q("select * from invites where code = %s", (code,))
        return _invite_row(rows[0]) if rows else None
    return _invites_file().get(code)


def new_invite(code, label, arm):
    """Add a code; None if it is taken."""
    if KIND == "supabase":
        rows = _q("insert into invites (code, label, arm) values (%s, %s, %s) on conflict do nothing returning *",
                  (code, label, arm))
        return _invite_row(rows[0]) if rows else None
    with _files_lock:
        inv = _invites_file()
        if code in inv:
            return None
        inv[code] = {"code": code, "label": label, "arm": arm, "active": True,
                     "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "uses": 0}
        _invites_write(inv)
        return inv[code]


def use_invite(code):
    """Count one start on an active code and return it; None if the code is missing or inactive."""
    if KIND == "supabase":
        rows = _q("update invites set uses = uses + 1 where code = %s and active returning *", (code,))
        return _invite_row(rows[0]) if rows else None
    with _files_lock:
        inv = _invites_file()
        x = inv.get(code)
        if not x or not x.get("active", True):
            return None
        x["uses"] = x.get("uses", 0) + 1
        _invites_write(inv)
        return x


def toggle_invite(code):
    if KIND == "supabase":
        rows = _q("update invites set active = not active where code = %s returning *", (code,))
        return _invite_row(rows[0]) if rows else None
    with _files_lock:
        inv = _invites_file()
        if code not in inv:
            return None
        inv[code]["active"] = not inv[code].get("active", True)
        _invites_write(inv)
        return inv[code]


# ---------------------------------------------------------------- pre-surveys
# One per invite code (the code is the participant's id): how they felt and the pre questionnaires,
# taken once on their own page before any session. Kept as each answer comes in.

def presurvey(code):
    if KIND == "supabase":
        rows = _q("select data from presurveys where code = %s", (code,))
        return rows[0]["data"] if rows else None
    f = PRESURVEYS_DIR / f"{code}.json"
    return json.loads(f.read_text()) if NAME.match(code) and f.is_file() else None


def save_presurvey(code, data):
    assert NAME.match(code), code
    if KIND == "supabase":
        _q("insert into presurveys (code, data) values (%s, %s) "
           "on conflict (code) do update set data = excluded.data, updated_at = now()", (code, _jsonb(data)))
    else:
        PRESURVEYS_DIR.mkdir(parents=True, exist_ok=True)
        (PRESURVEYS_DIR / f"{code}.json").write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- heart-rate recordings
# One per monitor session on the lab laptop (monitor.py), under the participant's invite code:
# every beat the armband sent, the baseline, and the calendar reminders, rewritten as it records.

def save_heartrate(rid, invite, data):
    assert NAME.match(rid) and NAME.match(invite), (rid, invite)
    if KIND == "supabase":
        _q("insert into heartrate (id, invite, data) values (%s, %s, %s) "
           "on conflict (id) do update set data = excluded.data, updated_at = now()", (rid, invite, _jsonb(data)))
    else:
        HEARTRATE_DIR.mkdir(parents=True, exist_ok=True)
        (HEARTRATE_DIR / f"{rid}.json").write_text(json.dumps(data))


def heartrate(invite):
    """Every recording under an invite code, oldest first."""
    if KIND == "supabase":
        return [r["data"] for r in _q("select data from heartrate where invite = %s order by id", (invite,))]
    out = []
    for f in sorted(HEARTRATE_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("invite") == invite:
            out.append(d)
    return out


# ---------------------------------------------------------------- scenario logs

def save_scenarios(key, data):
    """The imagination tool's scenarios for a session (key: its id; an old-style path works too)."""
    sid = Path(str(key)).stem
    if KIND == "supabase":
        _q("insert into scenarios (id, data) values (%s, %s) "
           "on conflict (id) do update set data = excluded.data, updated_at = now()", (sid, _jsonb(data)))
    else:
        SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
        (SCENARIOS_DIR / f"{sid}.json").write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- command line

def _need_supabase():
    if KIND != "supabase":
        sys.exit("Supabase isn't configured (SUPABASE_URL and DATABASE_PASSWORD in .env).")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        print(f"store: {KIND}")
        if KIND == "supabase":
            for t in ("runs", "invites", "presurveys", "heartrate", "scenarios"):
                print(f"  {t}: {_q(f'select count(*) as n from {t}')[0]['n']} rows")
        print(f"local runs/: {len(list(RUNS.glob('*.json')))} sessions, "
              f"{len(list(PRESURVEYS_DIR.glob('*.json')))} pre-surveys, "
              f"{len(list(SCENARIOS_DIR.glob('*.json')))} scenario logs")
    elif cmd == "init":
        _need_supabase()
        _q((HERE / "supabase" / "schema.sql").read_text())
        print("tables ready")
    elif cmd == "push":
        _need_supabase()
        n = s = 0
        for f in sorted(RUNS.glob("*.json")):
            save_run(f.stem, json.loads(f.read_text()))
            n += 1
        for f in sorted(SCENARIOS_DIR.glob("*.json")):
            save_scenarios(f.stem, json.loads(f.read_text()))
            s += 1
        for f in sorted(PRESURVEYS_DIR.glob("*.json")):
            save_presurvey(f.stem, json.loads(f.read_text()))
        if INVITES_FILE.exists():
            for x in _invites_file().values():
                _q("insert into invites (code, label, arm, active, created, uses) values (%s, %s, %s, %s, %s, %s) "
                   "on conflict (code) do nothing",
                   (x["code"], x.get("label", ""), x.get("arm", "random"), x.get("active", True), x["created"], x.get("uses", 0)))
        print(f"pushed {n} sessions, {s} scenario logs")
    elif cmd == "pull":
        _need_supabase()
        RUNS.mkdir(exist_ok=True)
        SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
        rows = _q("select id, data from runs")
        for r in rows:
            (RUNS / f"{r['id']}.json").write_text(json.dumps(r["data"], indent=2))
        sc = _q("select id, data from scenarios")
        for r in sc:
            (SCENARIOS_DIR / f"{r['id']}.json").write_text(json.dumps(r["data"], indent=2))
        PRESURVEYS_DIR.mkdir(parents=True, exist_ok=True)
        for r in _q("select code, data from presurveys"):
            (PRESURVEYS_DIR / f"{r['code']}.json").write_text(json.dumps(r["data"], indent=2))
        print(f"pulled {len(rows)} sessions, {len(sc)} scenario logs into runs/")
    else:
        sys.exit(__doc__)
