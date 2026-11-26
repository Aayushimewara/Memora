"""SQLite persistence for episodes and facts. One connection guarded by a lock;
every multi-statement change runs inside a transaction."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager

from .models import Episode, Fact

NS_RE = re.compile(r"^[A-Za-z0-9_\-:.]{1,64}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ns TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL,
  ts REAL NOT NULL, session TEXT, kind TEXT NOT NULL DEFAULT 'message', status TEXT NOT NULL DEFAULT 'active');
CREATE INDEX IF NOT EXISTS ix_ep_ns ON episodes(ns, ts);
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ns TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL,
  object TEXT NOT NULL, qualifier TEXT NOT NULL DEFAULT '', valid_from REAL NOT NULL, valid_to REAL,
  status TEXT NOT NULL DEFAULT 'active', confidence REAL NOT NULL, evidence INTEGER NOT NULL DEFAULT 1,
  sources TEXT NOT NULL DEFAULT '[]', superseded_by INTEGER, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ix_fact_ns ON facts(ns, subject, predicate);
"""


def check_ns(ns: str) -> str:
    if not isinstance(ns, str) or not NS_RE.fullmatch(ns):
        raise ValueError("namespace must match [A-Za-z0-9_.:-]{1,64}")
    return ns


class Store:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    # --- episodes ---
    def add_episode(self, ns, role, text, ts, session=None, kind="message") -> int:
        cur = self.conn.execute("INSERT INTO episodes(ns,role,text,ts,session,kind) VALUES (?,?,?,?,?,?)",
                                (ns, role, text, ts, session, kind))
        return cur.lastrowid

    @staticmethod
    def _ep(r) -> Episode:
        return Episode(id=r["id"], ns=r["ns"], role=r["role"], text=r["text"], ts=r["ts"], session=r["session"],
                       kind=r["kind"], status=r["status"])

    def episodes(self, ns, include_archived=False, until=None, limit=None, offset=0, newest_first=False) -> list[Episode]:
        q, args = "SELECT * FROM episodes WHERE ns=?", [ns]
        if not include_archived:
            q += " AND status='active'"
        if until is not None:
            q += " AND ts<=?"
            args.append(until)
        q += " ORDER BY ts %s, id %s" % (("DESC", "DESC") if newest_first else ("ASC", "ASC"))
        if limit is not None:
            q += " LIMIT ? OFFSET ?"
            args += [limit, offset]
        with self.lock:
            return [self._ep(r) for r in self.conn.execute(q, args)]

    def episode_signature(self, ns) -> tuple:
        with self.lock:
            r = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id),0), COALESCE(SUM(status='active'),0) FROM episodes WHERE ns=?", (ns,)).fetchone()
        return tuple(r)

    def set_episode_status(self, ids, status):
        self.conn.executemany("UPDATE episodes SET status=? WHERE id=?", [(status, i) for i in ids])

    def delete_episodes(self, ns, ids) -> int:
        n = 0
        for i in ids:
            n += self.conn.execute("DELETE FROM episodes WHERE ns=? AND id=?", (ns, i)).rowcount
        return n

    # --- facts ---
    @staticmethod
    def _fact(r) -> Fact:
        return Fact(id=r["id"], ns=r["ns"], subject=r["subject"], predicate=r["predicate"], object=r["object"],
                    qualifier=r["qualifier"], valid_from=r["valid_from"], valid_to=r["valid_to"], status=r["status"],
                    confidence=r["confidence"], evidence=r["evidence"], sources=json.loads(r["sources"]),
                    superseded_by=r["superseded_by"], created_at=r["created_at"])

    def add_fact(self, ns, subject, predicate, obj, qualifier, valid_from, valid_to, status, confidence, sources, created_at) -> int:
        cur = self.conn.execute(
            "INSERT INTO facts(ns,subject,predicate,object,qualifier,valid_from,valid_to,status,confidence,evidence,sources,created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (ns, subject, predicate, obj, qualifier, valid_from, valid_to, status, confidence, max(1, len(sources)), json.dumps(sources), created_at))
        return cur.lastrowid

    def facts(self, ns, subject=None, predicate=None, status=None) -> list[Fact]:
        q, args = "SELECT * FROM facts WHERE ns=?", [ns]
        for col, v in (("subject", subject), ("predicate", predicate), ("status", status)):
            if v is not None:
                q += f" AND {col}=?"
                args.append(v)
        q += " ORDER BY valid_from, id"
        with self.lock:
            return [self._fact(r) for r in self.conn.execute(q, args)]

    def get_fact(self, ns, fid) -> Fact | None:
        with self.lock:
            r = self.conn.execute("SELECT * FROM facts WHERE ns=? AND id=?", (ns, fid)).fetchone()
        return self._fact(r) if r else None

    def update_fact(self, fid, **cols):
        if "sources" in cols:
            cols["sources"] = json.dumps(cols["sources"])
        sets = ", ".join(f"{k}=?" for k in cols)
        self.conn.execute(f"UPDATE facts SET {sets} WHERE id=?", [*cols.values(), fid])

    def delete_fact(self, ns, fid) -> bool:
        return self.conn.execute("DELETE FROM facts WHERE ns=? AND id=?", (ns, fid)).rowcount > 0

    def delete_namespace(self, ns) -> dict:
        with self.tx() as c:
            e = c.execute("DELETE FROM episodes WHERE ns=?", (ns,)).rowcount
            f = c.execute("DELETE FROM facts WHERE ns=?", (ns,)).rowcount
        return {"episodes": e, "facts": f}
