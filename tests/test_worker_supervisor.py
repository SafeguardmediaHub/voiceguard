import os
import io
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_live_heartbeat_prevents_stale_reclaim(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    import jobs

    job_id = jobs.enqueue("Acme", "k_1", str(tmp_path / "audio.wav"))
    claimed = jobs.claim_next()
    assert jobs.heartbeat(job_id, claimed["attempts"]) is True
    with jobs._connect() as conn:
        conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (job_id,))
    assert jobs.requeue_stale(older_than_seconds=60) == 0
    assert jobs.get(job_id)["status"] == "running"
    with jobs._connect() as conn:
        conn.execute("UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (job_id,))
    assert jobs.running_for_worker("other-container-worker") == []
    assert jobs.requeue_stale(older_than_seconds=60, worker_id="other-container-worker") == 0
    assert jobs.requeue_stale(older_than_seconds=60, worker_id=jobs.WORKER_ID) == 1
    assert jobs.get(job_id)["status"] == "queued"


def test_supervisor_deadline_marks_job_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "evaluations.db"))
    monkeypatch.setenv("VOICEGUARD_MAX_JOB_WALL_SECONDS", "1")
    import jobs
    import worker_supervisor as supervisor

    job_id = jobs.enqueue("Acme", "k_1", str(tmp_path / "audio.wav"))
    claimed = jobs.claim_next()
    with jobs._connect() as conn:
        conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (job_id,))
    overdue = supervisor._running_over_deadline(jobs.WORKER_ID)
    assert overdue == [("job", job_id, claimed["attempts"])]
    supervisor._mark_timed_out(overdue)
    assert jobs.get(job_id)["status"] == "error"
    assert "wall-clock limit" in jobs.get(job_id)["error"]


def test_evaluation_heartbeat_and_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "evaluations.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DIR", str(tmp_path / "audio"))
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_WALL_SECONDS", "1")
    import evaluations
    import worker_supervisor as supervisor

    batch = evaluations.create_batch("k_admin", "Timeout", "timeout", 0)
    evaluations.add_upload(batch["batch_id"], "a.wav", io.BytesIO(b"audio"), 1024)
    evaluations.start_batch(batch["batch_id"])
    sample = evaluations.claim_next_sample()
    assert evaluations.heartbeat_sample(sample["sample_id"], sample["attempts"]) is True
    with evaluations._connect() as conn:
        conn.execute("UPDATE evaluation_samples SET started_at='2000-01-01T00:00:00+00:00'")
    assert evaluations.requeue_stale(older_than_seconds=60) == 0
    overdue = supervisor._running_over_deadline(evaluations.WORKER_ID)
    assert overdue == [("evaluation", sample["sample_id"], sample["attempts"])]
    supervisor._mark_timed_out(overdue)
    assert evaluations.get_batch(batch["batch_id"])["status"] == "complete_with_errors"


def test_supervisor_terminates_its_local_child():
    import worker_supervisor as supervisor

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             start_new_session=(os.name == "posix"))
    try:
        supervisor._kill_worker_tree(child)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def test_declared_worker_role_uses_supervisor():
    entrypoint = (Path(__file__).resolve().parent.parent / "deploy" / "docker-entrypoint.sh").read_text()
    assert "exec python worker_supervisor.py" in entrypoint
