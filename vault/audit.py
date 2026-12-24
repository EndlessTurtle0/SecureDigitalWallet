"""Hash-linked audit log.

Each record stores: payload_hash = sha256(canonical payload),
record_hash = sha256(prev_hash | payload_hash | ts | action).
Changing any stored field breaks the chain at that record.
"""
from __future__ import annotations

import json
import sqlite3

from .hashing import sha256_bytes

GENESIS = "0" * 64


def _canon(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def payload_hash(payload) -> str:
    return sha256_bytes(_canon(payload).encode("utf-8"))


def compute_record_hash(prev_hash: str, p_hash: str, ts: str, action: str) -> str:
    return sha256_bytes(f"{prev_hash}|{p_hash}|{ts}|{action}".encode("utf-8"))


def append(conn: sqlite3.Connection, action: str, payload, user_id: int | None = None, ts: str | None = None) -> int:
    """Append a record to the chain. Uses the caller's transaction."""
    from .db import utcnow

    ts = ts or utcnow()
    p_hash = payload_hash(payload)
    row = conn.execute("SELECT record_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev_hash = row["record_hash"] if row else GENESIS
    record_hash = compute_record_hash(prev_hash, p_hash, ts, action)
    cursor = conn.execute(
        "INSERT INTO audit_log (ts, user_id, action, payload_hash, prev_hash, record_hash) VALUES (?,?,?,?,?,?)",
        (ts, user_id, action, p_hash, prev_hash, record_hash),
    )
    return int(cursor.lastrowid)


def verify_chain(conn: sqlite3.Connection) -> dict:
    """Recompute the whole chain. Return the first broken record if any."""
    rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
    expected_prev = GENESIS
    for row in rows:
        problem = None
        if row["prev_hash"] != expected_prev:
            problem = "prev_hash does not match the previous record hash (record removed, inserted or reordered)"
        else:
            recomputed = compute_record_hash(row["prev_hash"], row["payload_hash"], row["ts"], row["action"])
            if recomputed != row["record_hash"]:
                problem = "record_hash does not match the record content (record was modified)"
        if problem:
            return {
                "ok": False,
                "records": len(rows),
                "broken_at": row["id"],
                "reason": problem,
                "record": dict(row),
            }
        expected_prev = row["record_hash"]
    return {"ok": True, "records": len(rows), "broken_at": None, "reason": "chain intact", "record": None}


def tamper_record(conn: sqlite3.Connection, record_id: int) -> bool:
    """Demonstration only: silently alter one stored record's action text."""
    row = conn.execute("SELECT id, action FROM audit_log WHERE id = ?", (record_id,)).fetchone()
    if not row:
        return False
    conn.execute("UPDATE audit_log SET action = ? WHERE id = ?", (row["action"] + " [TAMPERED]", record_id))
    conn.commit()
    return True


def chain_excerpt(conn: sqlite3.Connection, limit: int = 50) -> list[dict]:
    rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in reversed(rows)]
