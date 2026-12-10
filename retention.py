"""Dry-run-first cleanup for finished VoiceGuard jobs and evaluation evidence.

Run only after an owner has approved retention periods and a restorable backup.
This command never touches active work or dataset-linked evaluation samples.
"""

import argparse
import os
import sqlite3
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import evaluations
import jobs


def _utc(value):
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return None
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _safe_file(path, root):
    """Accept only regular files inside the configured root, never symlinks."""
    if not path:
        return None
    root = Path(root).resolve()
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root) or resolved == root:
            return None
        if candidate.exists():
            mode = candidate.lstat().st_mode
            if not stat.S_ISREG(mode):
                return None
        return candidate
    except (OSError, RuntimeError):
        return None


def _eligible_job(row, cutoff):
    return row["status"] in {"done", "error"} and (
        (stamp := _utc(row["finished_at"])) is not None and stamp < cutoff)


def _eligible_batch(row, cutoff):
    return row["status"] in {"complete", "complete_with_errors", "error"} and (
        (stamp := _utc(row["finished_at"])) is not None and stamp < cutoff)


def prune_jobs(days, *, apply=False, now=None):
    """Remove terminal rows after deleting any retained input within jobs_input."""
    if days < 1:
        raise ValueError("job retention must be at least one day")
    if apply:
        jobs.init_db()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    root = os.environ.get("VOICEGUARD_JOBS_INPUT", "jobs_input")
    conn = (jobs._connect() if apply else
            sqlite3.connect(Path(jobs._db_path()).resolve().as_uri() + "?mode=ro", uri=True))
    conn.row_factory = sqlite3.Row
    removed = []
    skipped = []
    try:
        if apply:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("SELECT job_id, status, finished_at, input_path FROM jobs").fetchall()
        for row in rows:
            if not _eligible_job(row, cutoff):
                continue
            path = _safe_file(row["input_path"], root) if row["input_path"] else None
            if row["input_path"] and path is None:
                skipped.append(row["job_id"])
                continue
            if apply:
                if path is not None:
                    path.unlink(missing_ok=True)
                conn.execute("DELETE FROM jobs WHERE job_id=? AND status IN ('done','error')",
                             (row["job_id"],))
            removed.append(row["job_id"])
        if apply:
            conn.commit()
    except Exception:
        if apply:
            conn.rollback()
        raise
    finally:
        conn.close()
    return {"eligible": removed, "skipped_unsafe_path": skipped, "applied": apply}


def prune_orphan_inputs(days, *, apply=False, now=None):
    """Remove old upload files with no job-row reference, within one flat root."""
    if days < 1:
        raise ValueError("orphan retention must be at least one day")
    root = Path(os.environ.get("VOICEGUARD_JOBS_INPUT", "jobs_input"))
    if not root.is_dir():
        return {"eligible": [], "applied": apply}
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).timestamp()
    conn = sqlite3.connect(Path(jobs._db_path()).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        referenced = {str(Path(row[0]).resolve()) for row in conn.execute(
            "SELECT input_path FROM jobs WHERE input_path IS NOT NULL")}
    finally:
        conn.close()
    eligible = []
    for candidate in root.iterdir():
        try:
            info = candidate.lstat()
            if (stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff and
                    str(candidate.resolve()) not in referenced):
                if apply:
                    candidate.unlink()
                eligible.append(candidate.name)
        except FileNotFoundError:
            continue
    return {"eligible": eligible, "applied": apply}


def prune_evaluations(days, *, apply=False, now=None):
    """Remove old terminal batches unless a frozen dataset still references them."""
    if days < 1:
        raise ValueError("evaluation retention must be at least one day")
    if apply:
        evaluations.init_db()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    root = evaluations._root_dir()
    conn = (evaluations._connect() if apply else
            sqlite3.connect(Path(evaluations._db_path()).resolve().as_uri() + "?mode=ro", uri=True))
    conn.row_factory = sqlite3.Row
    removed = []
    skipped = []
    try:
        if apply:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
        batches = conn.execute("SELECT batch_id, status, finished_at FROM evaluation_batches").fetchall()
        for batch in batches:
            if not _eligible_batch(batch, cutoff):
                continue
            batch_id = batch["batch_id"]
            samples = conn.execute(
                "SELECT sample_id, stored_path, status FROM evaluation_samples WHERE batch_id=?",
                (batch_id,)).fetchall()
            if any(row["status"] not in {"done", "error"} for row in samples):
                skipped.append({"batch_id": batch_id, "reason": "active sample"})
                continue
            if conn.execute(
                "SELECT 1 FROM training_dataset_samples WHERE sample_id IN "
                "(SELECT sample_id FROM evaluation_samples WHERE batch_id=?) LIMIT 1",
                (batch_id,)).fetchone():
                skipped.append({"batch_id": batch_id, "reason": "dataset reference"})
                continue
            paths = [_safe_file(row["stored_path"], root) for row in samples]
            if any(path is None for path in paths):
                skipped.append({"batch_id": batch_id, "reason": "unsafe stored path"})
                continue
            if apply:
                for path in paths:
                    path.unlink(missing_ok=True)
                conn.execute("DELETE FROM evaluation_samples WHERE batch_id=?", (batch_id,))
                conn.execute("DELETE FROM evaluation_batches WHERE batch_id=?", (batch_id,))
            removed.append(batch_id)
        if apply:
            conn.commit()
    except Exception:
        if apply:
            conn.rollback()
        raise
    finally:
        conn.close()
    return {"eligible": removed, "skipped": skipped, "applied": apply}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preview or apply approved retention periods")
    parser.add_argument("--job-days", type=int, required=True)
    parser.add_argument("--evaluation-days", type=int, required=True)
    parser.add_argument("--orphan-days", type=int, default=2)
    parser.add_argument("--apply", action="store_true", help="delete eligible data; default is preview")
    args = parser.parse_args(argv)
    print("jobs:", prune_jobs(args.job_days, apply=args.apply))
    print("orphan inputs:", prune_orphan_inputs(args.orphan_days, apply=args.apply))
    print("evaluations:", prune_evaluations(args.evaluation_days, apply=args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
