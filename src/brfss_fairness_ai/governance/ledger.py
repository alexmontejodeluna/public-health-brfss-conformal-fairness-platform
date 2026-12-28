"""Append-only SHA-256 tamper-evident SQLite audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brfss_fairness_ai.config import LEDGER_PATH

GENESIS_HASH = "0" * 64


def _compute_hash(prev_hash: str, stage: str, event_key: str, payload_json: str, created_at: str) -> str:
    return hashlib.sha256(f"{prev_hash}|{stage}|{event_key}|{payload_json}|{created_at}".encode("utf-8")).hexdigest()


class AuditLedger:
    def __init__(self, path: Path = LEDGER_PATH, reset: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset and self.path.exists():
            self.path.unlink()
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                stage TEXT NOT NULL,
                event_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                row_hash TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def _last_hash(self) -> str:
        row = self.conn.execute("SELECT row_hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row[0]) if row else GENESIS_HASH

    def append(self, stage: str, event_key: str, payload: dict[str, Any]) -> str:
        prev = self._last_hash()
        pjson = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rh = _compute_hash(prev, stage, event_key, pjson, ts)
        self.conn.execute(
            "INSERT INTO audit_events (stage, event_key, payload_json, created_at, prev_hash, row_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (stage, event_key, pjson, ts, prev, rh),
        )
        self.conn.commit()
        return rh

    def close(self) -> None:
        self.conn.close()


def verify_ledger(path: Path = LEDGER_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"valid": False, "rows": 0, "head_hash": None, "error": "missing ledger file"}
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT seq, stage, event_key, payload_json, created_at, prev_hash, row_hash FROM audit_events ORDER BY seq ASC"
        ).fetchall()
    finally:
        conn.close()
    prev = GENESIS_HASH
    for seq, stage, event_key, pjson, ts, r_prev, r_hash in rows:
        if r_prev != prev or r_hash != _compute_hash(prev, stage, event_key, pjson, ts):
            return {"valid": False, "rows": len(rows), "head_hash": prev, "broken_seq": seq}
        prev = r_hash
    return {"valid": True, "rows": len(rows), "head_hash": prev}
