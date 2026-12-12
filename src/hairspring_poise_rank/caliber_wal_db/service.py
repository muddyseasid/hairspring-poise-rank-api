"""SQLite WAL ledger service with BEGIN IMMEDIATE optimistic epoch locks."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from hairspring_poise_rank.caliber_wal_db.contracts import (
    BatchConflictError,
    CaliberEpochState,
    CommitRecord,
    CommitRequest,
    EpochConflictError,
    LedgerSnapshot,
    RetractedWeightRecord,
    RollbackReceipt,
)

_DDL_STATEMENTS: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS caliber_epochs (
        caliber_ref TEXT PRIMARY KEY,
        current_epoch INTEGER NOT NULL,
        policy_epoch INTEGER NOT NULL,
        updated_at REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS poise_rank_commits (
        commit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        caliber_ref TEXT NOT NULL,
        batch_key TEXT NOT NULL,
        epoch INTEGER NOT NULL,
        payload_hash TEXT NOT NULL,
        digest TEXT NOT NULL,
        top_k_json TEXT NOT NULL,
        weights_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'committed',
        created_at REAL NOT NULL,
        UNIQUE (caliber_ref, batch_key)
    )""",
    """CREATE TABLE IF NOT EXISTS retracted_weights (
        retraction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        caliber_ref TEXT NOT NULL,
        batch_key TEXT NOT NULL,
        poise_sku TEXT NOT NULL,
        bench_seq INTEGER NOT NULL,
        epoch INTEGER NOT NULL,
        reason TEXT NOT NULL,
        created_at REAL NOT NULL
    )""",
)


class CaliberWalDbService:
    """Manages SQLite WAL persistence for caliber epochs, commits, and retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._initialize_schema()

    @property
    def journal_mode(self) -> str:
        """Return active SQLite journal mode."""
        return self._journal_mode

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def _initialize_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                for ddl in _DDL_STATEMENTS:
                    self._conn.execute(ddl)
                self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            return str(mode_row[0]).lower() if mode_row else "unknown"

    def _ensure_epoch_row(self, caliber_ref: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM caliber_epochs WHERE caliber_ref = ?", (caliber_ref,)
        ).fetchone()
        if row is not None:
            return row
        self._conn.execute(
            "INSERT INTO caliber_epochs (caliber_ref, current_epoch, policy_epoch, updated_at) VALUES (?, 0, 0, ?)",
            (caliber_ref, time.time()),
        )
        created = self._conn.execute(
            "SELECT * FROM caliber_epochs WHERE caliber_ref = ?", (caliber_ref,)
        ).fetchone()
        assert created is not None
        return created

    def get_epoch_state(self, caliber_ref: str) -> CaliberEpochState:
        """Read or initialize the current epoch state for a caliber."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._ensure_epoch_row(caliber_ref)
                self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            return CaliberEpochState(
                caliber_ref=str(row["caliber_ref"]),
                current_epoch=int(row["current_epoch"]),
                policy_epoch=int(row["policy_epoch"]),
                updated_at=float(row["updated_at"]),
            )

    def _row_to_commit(self, row: sqlite3.Row, replay: bool = False) -> CommitRecord:
        return CommitRecord(
            int(row["commit_id"]), str(row["caliber_ref"]), str(row["batch_key"]),
            int(row["epoch"]), str(row["payload_hash"]), str(row["digest"]),
            json.loads(str(row["top_k_json"])), json.loads(str(row["weights_json"])),
            str(row["status"]), float(row["created_at"]), replay,
        )

    def _row_to_retraction(self, row: sqlite3.Row) -> RetractedWeightRecord:
        return RetractedWeightRecord(
            int(row["retraction_id"]), str(row["caliber_ref"]), str(row["batch_key"]),
            str(row["poise_sku"]), int(row["bench_seq"]), int(row["epoch"]),
            str(row["reason"]), float(row["created_at"]),
        )

    def lookup_batch(self, caliber_ref: str, batch_key: str) -> CommitRecord | None:
        """Inspect whether a batch_key already exists for a caliber."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM poise_rank_commits WHERE caliber_ref = ? AND batch_key = ?",
                (caliber_ref, batch_key),
            ).fetchone()
            return self._row_to_commit(row, replay=True) if row is not None else None

    def commit_batch(self, request: CommitRequest) -> CommitRecord:
        """Commit a poise ranking batch under BEGIN IMMEDIATE optimistic epoch lock."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM poise_rank_commits WHERE caliber_ref = ? AND batch_key = ?",
                    (request.caliber_ref, request.batch_key),
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) == request.payload_hash:
                        self._conn.execute("COMMIT;")
                        return self._row_to_commit(existing, replay=True)
                    self._conn.execute("ROLLBACK;")
                    raise BatchConflictError(
                        f"Batch key {request.batch_key!r} for {request.caliber_ref} conflicts"
                    )

                ep_row = self._ensure_epoch_row(request.caliber_ref)
                current_ep = int(ep_row["current_epoch"])
                if request.expected_epoch != current_ep:
                    self._conn.execute("ROLLBACK;")
                    raise EpochConflictError(
                        f"Expected epoch {request.expected_epoch} != active {current_ep}"
                    )

                next_ep = current_ep + 1
                now = time.time()
                cur = self._conn.execute(
                    """INSERT INTO poise_rank_commits (
                        caliber_ref, batch_key, epoch, payload_hash,
                        digest, top_k_json, weights_json, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?)""",
                    (
                        request.caliber_ref,
                        request.batch_key,
                        next_ep,
                        request.payload_hash,
                        request.digest,
                        json.dumps(request.top_k, separators=(",", ":")),
                        json.dumps(request.weights, sort_keys=True, separators=(",", ":")),
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE caliber_epochs SET current_epoch = ?, updated_at = ? WHERE caliber_ref = ?",
                    (next_ep, now, request.caliber_ref),
                )
                inserted = self._conn.execute(
                    "SELECT * FROM poise_rank_commits WHERE commit_id = ?", (cur.lastrowid,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                assert inserted is not None
                return self._row_to_commit(inserted, replay=False)
            except (BatchConflictError, EpochConflictError):
                raise
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def record_retraction(
        self, caliber_ref: str, batch_key: str, poise_sku: str, bench_seq: int, reason: str = "recalibration"
    ) -> RetractedWeightRecord:
        """Persist a late poise-screw retraction in retracted_weights."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                epoch = int(self._ensure_epoch_row(caliber_ref)["current_epoch"])
                now = time.time()
                cur = self._conn.execute(
                    """INSERT INTO retracted_weights (
                        caliber_ref, batch_key, poise_sku, bench_seq, epoch, reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (caliber_ref, batch_key, poise_sku, bench_seq, epoch, reason, now),
                )
                row = self._conn.execute(
                    "SELECT * FROM retracted_weights WHERE retraction_id = ?", (cur.lastrowid,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                assert row is not None
                return self._row_to_retraction(row)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def rollback_to_epoch(self, caliber_ref: str, target_epoch: int) -> RollbackReceipt:
        """Atomically roll back caliber_epochs and mark newer commits rolled_back."""
        if target_epoch < 0:
            raise ValueError("target_epoch must be >= 0")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                ep_row = self._ensure_epoch_row(caliber_ref)
                prev_ep = int(ep_row["current_epoch"])
                if target_epoch > prev_ep:
                    self._conn.execute("ROLLBACK;")
                    raise EpochConflictError(f"Cannot roll back forward {prev_ep} -> {target_epoch}")
                new_policy = int(ep_row["policy_epoch"]) + 1
                cur = self._conn.execute(
                    "UPDATE poise_rank_commits SET status = 'rolled_back' WHERE caliber_ref = ? AND epoch > ? AND status = 'committed'",
                    (caliber_ref, target_epoch),
                )
                self._conn.execute(
                    "UPDATE caliber_epochs SET current_epoch = ?, policy_epoch = ?, updated_at = ? WHERE caliber_ref = ?",
                    (target_epoch, new_policy, time.time(), caliber_ref),
                )
                self._conn.execute("COMMIT;")
                return RollbackReceipt(caliber_ref, prev_ep, target_epoch, new_policy, int(cur.rowcount))
            except EpochConflictError:
                raise
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def snapshot(self, caliber_ref: str) -> LedgerSnapshot:
        """Return full epoch, commit, and retraction ledger snapshot for a caliber."""
        ep_state = self.get_epoch_state(caliber_ref)
        with self._lock:
            c_rows = self._conn.execute(
                "SELECT * FROM poise_rank_commits WHERE caliber_ref = ? ORDER BY commit_id ASC",
                (caliber_ref,),
            ).fetchall()
            r_rows = self._conn.execute(
                "SELECT * FROM retracted_weights WHERE caliber_ref = ? ORDER BY retraction_id ASC",
                (caliber_ref,),
            ).fetchall()
        commits = tuple(self._row_to_commit(r, replay=False) for r in c_rows)
        retractions = tuple(self._row_to_retraction(r) for r in r_rows)
        return LedgerSnapshot(epoch_state=ep_state, commits=commits, retractions=retractions)

    def export_commit_log(self, caliber_ref: str) -> list[dict[str, Any]]:
        """Export ordered commit entries for Phase-2 bench snapshot replication."""
        return [c.to_dict() for c in self.snapshot(caliber_ref).commits]
