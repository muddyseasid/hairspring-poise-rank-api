"""Unit tests for caliber_wal_db SQLite WAL ledger, locks, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hairspring_poise_rank.caliber_wal_db import (
    BatchConflictError,
    CaliberWalDbService,
    CommitRequest,
    EpochConflictError,
)


def _req(
    batch_key: str,
    expected_epoch: int,
    payload_hash: str = "hash-a",
    caliber: str = "CAL-3235",
) -> CommitRequest:
    return CommitRequest(
        caliber_ref=caliber,
        batch_key=batch_key,
        expected_epoch=expected_epoch,
        payload_hash=payload_hash,
        digest=f"dig-{batch_key}",
        top_k=[{"poise_sku": "PS-AU-01", "score_float": 0.9}],
        weights={"rate_delta_z": -0.65},
    )


class TestCaliberWalDb(unittest.TestCase):
    """Verify WAL mode, optimistic epoch locks, idempotency, conflict, and rollback."""

    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "caliber_ledger.sqlite"
            db = CaliberWalDbService(db_file)
            try:
                self.assertEqual(db.journal_mode, "wal")
                rec = db.commit_batch(_req("b-wal-1", expected_epoch=0))
                self.assertEqual(rec.epoch, 1)
                self.assertFalse(rec.idempotent_replay)
            finally:
                db.close()

    def test_idempotent_batch_key_replay_does_not_advance_epoch(self) -> None:
        db = CaliberWalDbService(":memory:")
        try:
            first = db.commit_batch(_req("b-idem", expected_epoch=0, payload_hash="h1"))
            replay = db.commit_batch(_req("b-idem", expected_epoch=0, payload_hash="h1"))
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(first.commit_id, replay.commit_id)
            self.assertEqual(db.get_epoch_state("CAL-3235").current_epoch, 1)
        finally:
            db.close()

    def test_conflicting_payload_for_same_batch_key_raises_conflict(self) -> None:
        db = CaliberWalDbService(":memory:")
        try:
            db.commit_batch(_req("b-dup", expected_epoch=0, payload_hash="hash-v1"))
            with self.assertRaises(BatchConflictError):
                db.commit_batch(_req("b-dup", expected_epoch=1, payload_hash="hash-v2"))
        finally:
            db.close()

    def test_optimistic_epoch_mismatch_raises_epoch_conflict(self) -> None:
        db = CaliberWalDbService(":memory:")
        try:
            db.commit_batch(_req("b-1", expected_epoch=0))
            with self.assertRaises(EpochConflictError):
                db.commit_batch(_req("b-stale", expected_epoch=0))
            with self.assertRaises(EpochConflictError):
                db.commit_batch(_req("b-future", expected_epoch=5))
        finally:
            db.close()

    def test_rollback_marks_newer_commits_and_bumps_policy_epoch(self) -> None:
        db = CaliberWalDbService(":memory:")
        try:
            db.commit_batch(_req("b-1", expected_epoch=0))
            db.commit_batch(_req("b-2", expected_epoch=1))
            db.commit_batch(_req("b-3", expected_epoch=2))
            receipt = db.rollback_to_epoch("CAL-3235", target_epoch=1)
            self.assertEqual(receipt.previous_epoch, 3)
            self.assertEqual(receipt.target_epoch, 1)
            self.assertEqual(receipt.new_policy_epoch, 1)
            self.assertEqual(receipt.rolled_back_commits, 2)

            snap = db.snapshot("CAL-3235")
            self.assertEqual(snap.epoch_state.current_epoch, 1)
            statuses = [c.status for c in snap.commits]
            self.assertEqual(statuses, ["committed", "rolled_back", "rolled_back"])
            with self.assertRaises(EpochConflictError):
                db.rollback_to_epoch("CAL-3235", target_epoch=4)
        finally:
            db.close()

    def test_record_retraction_and_export_commit_log(self) -> None:
        db = CaliberWalDbService(":memory:")
        try:
            db.commit_batch(_req("b-1", expected_epoch=0))
            ret = db.record_retraction("CAL-3235", "b-1", "PS-AU-02", bench_seq=4, reason="magnetized")
            self.assertEqual(ret.epoch, 1)
            self.assertEqual(ret.poise_sku, "PS-AU-02")
            snap = db.snapshot("CAL-3235")
            self.assertEqual(len(snap.retractions), 1)
            exported = db.export_commit_log("CAL-3235")
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["batch_key"], "b-1")
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
