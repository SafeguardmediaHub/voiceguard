"""The offline migration must preserve existing jobs and stored audio paths."""
import sqlite3

import pytest

from deploy import migrate_isolated_state as migration


def test_migration_is_read_only_by_default_and_rewrites_paths(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "jobs_input").mkdir()
    (root / "jobs_input" / "a.wav").write_bytes(b"synthetic")
    (root / "evaluations").mkdir()
    (root / "evaluations" / "b.wav").write_bytes(b"evaluation")
    (root / "governance").mkdir()
    (root / "governance" / "audit_log.jsonl").write_bytes(b"audit\n")
    with sqlite3.connect(root / "jobs.db") as conn:
        conn.execute("CREATE TABLE jobs (job_id TEXT, input_path TEXT)")
        conn.execute("INSERT INTO jobs VALUES ('j1', '/data/jobs_input/a.wav')")
    with sqlite3.connect(root / "evaluations.db") as conn:
        conn.execute("CREATE TABLE evaluation_samples (sample_id TEXT, stored_path TEXT)")
        conn.execute("INSERT INTO evaluation_samples VALUES ('es1', '/data/evaluations/b.wav')")
        conn.execute("CREATE TABLE training_dataset_samples (sample_id TEXT, stored_path TEXT)")
        conn.execute("INSERT INTO training_dataset_samples VALUES ('es1', '/data/evaluations/b.wav')")

    planned = migration.migrate(root)
    assert set(planned) == set(migration.DATABASES + migration.DIRECTORIES)
    assert not (root / "state").exists()
    with pytest.raises(ValueError, match="services-stopped"):
        migration.migrate(root, apply=True)

    migration.migrate(root, apply=True, services_stopped=True)
    assert (root / "state" / ".migration_complete").exists()
    assert (root / "jobs_input" / "a.wav").exists()  # rollback copy retained
    assert (root / "state" / "jobs_input" / "a.wav").read_bytes() == b"synthetic"
    with sqlite3.connect(root / "state" / "jobs.db") as conn:
        assert conn.execute("SELECT input_path FROM jobs").fetchone()[0] == "/data/state/jobs_input/a.wav"
    with sqlite3.connect(root / "state" / "evaluations.db") as conn:
        for table in ("evaluation_samples", "training_dataset_samples"):
            assert conn.execute(f"SELECT stored_path FROM {table}").fetchone()[0] == "/data/state/evaluations/b.wav"
    with pytest.raises(FileExistsError, match="marker"):
        migration.migrate(root, apply=True, services_stopped=True)
