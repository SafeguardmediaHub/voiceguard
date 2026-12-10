"""Retention never removes active or frozen evidence and defaults to preview."""

import io
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import evaluations
import jobs
import retention


OLD = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()


def test_job_retention_previews_then_removes_only_finished_data(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    input_dir = tmp_path / "jobs_input"
    input_dir.mkdir()
    monkeypatch.setenv("VOICEGUARD_JOBS_INPUT", str(input_dir))
    old_file = input_dir / "old.wav"
    old_file.write_bytes(b"synthetic")
    old_id = jobs.enqueue("Acme", "k_1", str(old_file))
    assert jobs.claim_next()["job_id"] == old_id
    jobs.complete(old_id, {"verdict": "synthetic"})
    active_id = jobs.enqueue("Acme", "k_1", str(input_dir / "active.wav"))
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE jobs SET finished_at=? WHERE job_id=?", (OLD, old_id))
    preview = retention.prune_jobs(30)
    assert preview["eligible"] == [old_id]
    assert old_file.exists() and jobs.get(old_id)
    retention.prune_jobs(30, apply=True)
    assert not old_file.exists() and jobs.get(old_id) is None
    assert jobs.get(active_id) is not None


def test_evaluation_retention_preserves_dataset_references(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "eval.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DIR", str(tmp_path / "audio"))
    batch = evaluations.create_batch("k_admin", "Synthetic", "synthetic", 1)
    upload = evaluations.add_upload(batch["batch_id"], "sample.wav", io.BytesIO(b"synthetic"), 100)
    evaluations.start_batch(batch["batch_id"])
    sample = evaluations.claim_next_sample()
    evaluations.complete_sample(sample["sample_id"], {"verdict": "AUTO_FAKE"})
    path = evaluations.get_sample(sample["sample_id"])["stored_path"]
    with sqlite3.connect(os.environ["VOICEGUARD_EVALUATION_DB"]) as conn:
        conn.execute("UPDATE evaluation_batches SET finished_at=? WHERE batch_id=?", (OLD, batch["batch_id"]))
    assert retention.prune_evaluations(30)["eligible"] == [batch["batch_id"]]
    assert os.path.exists(path)
    retention.prune_evaluations(30, apply=True)
    assert not os.path.exists(path)
    assert evaluations.get_sample(upload["sample_id"]) is None


def test_retention_rejects_unsafe_job_path(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_JOBS_INPUT", str(tmp_path / "jobs_input"))
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"synthetic")
    old_id = jobs.enqueue("Acme", "k_1", str(outside))
    jobs.claim_next()
    jobs.complete(old_id, {"ok": True})
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE jobs SET finished_at=? WHERE job_id=?", (OLD, old_id))
    result = retention.prune_jobs(30, apply=True)
    assert result["skipped_unsafe_path"] == [old_id]
    assert outside.exists() and jobs.get(old_id)


def test_evaluation_retention_skips_frozen_dataset_samples(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "eval.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DIR", str(tmp_path / "audio"))
    batch = evaluations.create_batch("k_admin", "Frozen", "frozen", 1)
    upload = evaluations.add_upload(batch["batch_id"], "sample.wav", io.BytesIO(b"synthetic frozen"), 100)
    evaluations.start_batch(batch["batch_id"])
    sample = evaluations.claim_next_sample()
    evaluations.complete_sample(sample["sample_id"], {"verdict": "AUTO_FAKE"})
    path = evaluations.get_sample(upload["sample_id"])["stored_path"]
    with sqlite3.connect(os.environ["VOICEGUARD_EVALUATION_DB"]) as conn:
        conn.execute("UPDATE evaluation_batches SET finished_at=? WHERE batch_id=?", (OLD, batch["batch_id"]))
        conn.execute("INSERT INTO training_dataset_revisions "
                     "(revision_id, owner_key_id, name, created_at) VALUES (?,?,?,?)",
                     ("revision_1", "k_admin", "frozen", OLD))
        conn.execute("INSERT INTO training_dataset_samples "
                     "(revision_id, sample_id, dataset_split, original_name, stored_path, sha256, label, source) "
                     "VALUES (?,?,?,?,?,?,?,?)",
                     ("revision_1", upload["sample_id"], "train", "sample.wav", path,
                      upload["sha256"], 1, "frozen"))
    result = retention.prune_evaluations(30, apply=True)
    assert result["skipped"] == [{"batch_id": batch["batch_id"], "reason": "dataset reference"}]
    assert os.path.exists(path) and evaluations.get_sample(upload["sample_id"])


def test_orphan_cleanup_skips_active_input_and_symlink(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    root = tmp_path / "jobs_input"
    root.mkdir()
    monkeypatch.setenv("VOICEGUARD_JOBS_INPUT", str(root))
    orphan = root / "orphan.wav"
    active = root / "active.wav"
    orphan.write_bytes(b"old")
    active.write_bytes(b"active")
    jobs.enqueue("Acme", "k_1", str(active))
    old_time = (datetime.now(timezone.utc) - timedelta(days=4)).timestamp()
    os.utime(orphan, (old_time, old_time))
    os.utime(active, (old_time, old_time))
    assert retention.prune_orphan_inputs(2)["eligible"] == ["orphan.wav"]
    retention.prune_orphan_inputs(2, apply=True)
    assert not orphan.exists() and active.exists()
