import json
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

DATA = Path(os.getenv("TRACE_DATA", "backend/data")).resolve()
DAYS = int(os.getenv("RETENTION_DAYS", "30"))
lock = RLock()


def uid():
    return uuid.uuid4().hex


@contextmanager
def db():
    c = sqlite3.connect(DATA / "trace.sqlite", timeout=15)
    try:
        with c:
            yield c
    finally:
        c.close()


def init():
    if DAYS < 1:
        raise ValueError("RETENTION_DAYS must be positive")
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    with db() as c:
        c.executescript("""
        pragma journal_mode=WAL;
        create table if not exists docs(kind text,id text,body text,primary key(kind,id));
        create table if not exists events(ts real,action text,subject text);
        create table if not exists sessions(token text primary key,expires real);
        """)
        c.execute("delete from sessions")


def put(kind, obj):
    with db() as c:
        c.execute(
            "insert or replace into docs values(?,?,?)",
            (kind, obj["id"], json.dumps(obj, allow_nan=False)),
        )


def get(kind, key):
    with db() as c:
        r = c.execute(
            "select body from docs where kind=? and id=?", (kind, key)
        ).fetchone()
    if not r:
        raise KeyError(kind)
    return json.loads(r[0])


def all_docs(kind):
    with db() as c:
        return [
            json.loads(r[0])
            for r in c.execute(
                "select body from docs where kind=? order by rowid desc", (kind,)
            )
        ]


def audit(action, key=""):
    with db() as c:
        c.execute("insert into events values(?,?,?)", (time.time(), action, key))


def remove(kind, key):
    get(kind, key)
    if kind != "camera" and (DATA / key).exists():
        shutil.rmtree(DATA / key)
    with db() as c:
        c.execute("delete from docs where kind=? and id=?", (kind, key))
    audit("removed " + kind, key)


def purge():
    with lock:
        now = time.time()
        with db() as c:
            c.execute("delete from sessions where expires<=?", (now,))
            c.execute("delete from events where ts<?", (now - 90 * 86400,))
        for kind in ["job", "video"]:
            for item in all_docs(kind):
                if item["expires"] <= now:
                    remove(kind, item["id"])
