# tests/test_jobs.py
import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    import jobs as jobs_mod
    return jobs_mod


def test_enqueue_and_get(jobs):
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    j = jobs.get(jid)
    assert j["status"] == "queued" and j["client"] == "Acme" and j["key_id"] == "k_1"
    assert j["input_path"] == "/tmp/x.wav" and jid.startswith("j_")


def test_claim_marks_running(jobs):
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    claimed = jobs.claim_next()
    assert claimed["job_id"] == jid and claimed["status"] == "running" and claimed["started_at"]


def test_claim_once(jobs):
    jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    assert jobs.claim_next() is not None
    assert jobs.claim_next() is None          # no more queued after the first claim


def test_complete_roundtrips_result(jobs):
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    jobs.claim_next()
    jobs.complete(jid, {"verdict": "LIKELY_FAKE", "score": 0.82})
    j = jobs.get(jid)
    assert j["status"] == "done" and j["result"]["verdict"] == "LIKELY_FAKE" and j["finished_at"]


def test_fail_records_error(jobs):
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    jobs.claim_next()
    jobs.fail(jid, "boom")
    j = jobs.get(jid)
    assert j["status"] == "error" and j["error"] == "boom"


def test_requeue_stale_zero_threshold_requeues(jobs):
    import time
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    jobs.claim_next()                                  # running, started_at = now
    time.sleep(0.01)                                   # age past the 0s cutoff (avoid the now==now race)
    assert jobs.requeue_stale(older_than_seconds=0) == 1   # threshold 0 → requeue all running
    assert jobs.get(jid)["status"] == "queued"


def test_requeue_stale_leaves_fresh(jobs):
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    jobs.claim_next()                                  # just-claimed, started_at = now
    assert jobs.requeue_stale() == 0                   # default 600s → fresh job untouched
    assert jobs.get(jid)["status"] == "running"


def test_requeue_stale_reclaims_old(jobs):
    import sqlite3
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    jobs.claim_next()
    # backdate started_at to simulate a worker that crashed long ago
    conn = sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"])
    conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (jid,))
    conn.commit()
    conn.close()
    assert jobs.requeue_stale() == 1                   # older than 600s → reclaimed
    assert jobs.get(jid)["status"] == "queued"


def test_crashed_job_stops_after_bounded_attempts(jobs, monkeypatch):
    import sqlite3
    monkeypatch.setenv("VOICEGUARD_MAX_JOB_ATTEMPTS", "2")
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    for attempt in (1, 2):
        assert jobs.claim_next()["attempts"] == attempt
        with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
            conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (jid,))
        assert jobs.requeue_stale() == (1 if attempt == 1 else 0)
    assert jobs.get(jid)["status"] == "error"
    assert jobs.claim_next() is None


def test_stale_worker_cannot_overwrite_new_job_attempt(jobs):
    import sqlite3
    jid = jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    old = jobs.claim_next()
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (jid,))
    assert jobs.requeue_stale() == 1
    new = jobs.claim_next()
    assert jobs.complete(jid, {"verdict": "stale"}, expected_attempts=old["attempts"]) is False
    assert jobs.fail(jid, "stale", expected_attempts=old["attempts"]) is False
    assert jobs.complete(jid, {"verdict": "fresh"}, expected_attempts=new["attempts"]) is True
    assert jobs.get(jid)["result"]["verdict"] == "fresh"


def test_self_heals_if_db_deleted_midprocess(jobs):
    # init_db() is memoized per path; if the DB file vanishes after that first call,
    # a naive memoized init would skip re-creating the table and every op would fail
    # 'no such table' for the rest of the process. _with_schema must self-heal.
    jobs.enqueue("Acme", "k_1", "/tmp/x.wav")          # creates + memoizes the schema
    db = os.environ["VOICEGUARD_JOBS_DB"]
    for suffix in ("", "-wal", "-shm"):                # drop the DB out from under it
        try:
            os.remove(db + suffix)
        except FileNotFoundError:
            pass
    jid = jobs.enqueue("Acme", "k_1", "/tmp/y.wav")    # would raise without self-heal
    assert jobs.get(jid)["status"] == "queued"


def test_claim_next_atomic_under_concurrency(jobs):
    import threading
    jobs.enqueue("Acme", "k_1", "/tmp/x.wav")
    winners, lock = [], threading.Lock()

    def claim():
        c = jobs.claim_next()          # each thread opens its own connection
        if c is not None:
            with lock:
                winners.append(c["job_id"])

    threads = [threading.Thread(target=claim) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1           # exactly one claimer wins the single queued job


def test_reservation_finalizes_once_and_worker_can_claim(jobs):
    jid = jobs.reserve("Acme", "k_1")
    assert jobs.get(jid)["status"] == "uploading"
    assert jobs.claim_next() is None
    jobs.finalize_upload(jid, "/tmp/x.wav")
    jobs.abort_reservation(jid)
    assert jobs.claim_next()["job_id"] == jid
    with pytest.raises(ValueError):
        jobs.finalize_upload(jid, "/tmp/other.wav")


def test_reservation_capacity_and_release(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_ACTIVE_PER_KEY", "1")
    monkeypatch.setenv("VOICEGUARD_MAX_ACTIVE_JOBS", "2")
    first = jobs.reserve("Acme", "k_1")
    with pytest.raises(jobs.AdmissionDenied) as denied:
        jobs.reserve("Acme", "k_1")
    assert denied.value.status_code == 429
    second = jobs.reserve("Other", "k_2")
    with pytest.raises(jobs.AdmissionDenied) as denied:
        jobs.reserve("Third", "k_3")
    assert denied.value.status_code == 503
    jobs.abort_reservation(first)
    assert jobs.get(first) is None
    third = jobs.reserve("Third", "k_3")
    jobs.finalize_upload(second, "/tmp/b.wav")
    jobs.finalize_upload(third, "/tmp/c.wav")
    jobs.claim_next()
    jobs.complete(second, {"ok": True})
    assert jobs.reserve("Fourth", "k_4")


def test_reservation_quotas_persist_after_abort(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_RATE_PER_MINUTE", "2")
    monkeypatch.setenv("VOICEGUARD_RATE_PER_DAY", "2")
    for _ in range(2):
        jid = jobs.reserve("Acme", "k_1")
        jobs.abort_reservation(jid)
    with pytest.raises(jobs.AdmissionDenied) as denied:
        jobs.reserve("Acme", "k_1")
    assert denied.value.reason == "minute quota exceeded"
    assert denied.value.retry_after > 0


def test_daily_quota_survives_expired_minute_window(jobs, monkeypatch):
    import sqlite3
    import time
    monkeypatch.setenv("VOICEGUARD_RATE_PER_MINUTE", "1")
    monkeypatch.setenv("VOICEGUARD_RATE_PER_DAY", "1")
    jid = jobs.reserve("Acme", "k_1")
    jobs.abort_reservation(jid)
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE quota_events SET at=?", (time.time() - 61,))
    with pytest.raises(jobs.AdmissionDenied) as denied:
        jobs.reserve("Acme", "k_1")
    assert denied.value.reason == "daily quota exceeded"


def test_concurrent_reservations_respect_shared_capacity(jobs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("VOICEGUARD_MAX_ACTIVE_JOBS", "3")
    monkeypatch.setenv("VOICEGUARD_MAX_ACTIVE_PER_KEY", "3")

    def attempt(_):
        try:
            return jobs.reserve("Acme", "k_1")
        except jobs.AdmissionDenied:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(8)))
    assert sum(jid is not None for jid in outcomes) == 3


def test_crashed_upload_reservation_is_reclaimed(jobs):
    import sqlite3
    jid = jobs.reserve("Acme", "k_1")
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE jobs SET created_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (jid,))
    jobs.reserve("Other", "k_2")
    assert jobs.get(jid) is None


def test_decoded_audio_budget_blocks_inference_after_limit(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", "3")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_GLOBAL_DAY", "4")
    first = jobs.enqueue("Acme", "k_1", "/tmp/a.wav")
    assert jobs.claim_next()["job_id"] == first
    jobs.reserve_compute(first, 2.5)

    second = jobs.enqueue("Acme", "k_1", "/tmp/b.wav")
    assert jobs.claim_next()["job_id"] == second
    with pytest.raises(jobs.AdmissionDenied, match="daily decoded-audio budget"):
        jobs.reserve_compute(second, 1.0)

    third = jobs.enqueue("Other", "k_2", "/tmp/c.wav")
    assert jobs.claim_next()["job_id"] == third
    with pytest.raises(jobs.AdmissionDenied, match="service decoded-audio budget"):
        jobs.reserve_compute(third, 2.0)
    jobs.reserve_compute(third, 1.5)

    with pytest.raises(ValueError):
        jobs.reserve_compute(third, float("nan"))


def test_decoded_audio_budget_is_atomic_across_workers(jobs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", "1")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_GLOBAL_DAY", "1")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "36000")
    job_ids = [jobs.enqueue("Acme", "k_1", f"/tmp/{i}.wav") for i in range(8)]
    claimed = [jobs.claim_next()["job_id"] for _ in job_ids]

    def charge(job_id):
        try:
            jobs.reserve_compute(job_id, 0.6)
            return True
        except jobs.AdmissionDenied:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(charge, claimed)) == 1


def test_cpu_reservations_are_account_scoped_and_skip_blocked_accounts(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_CPU_RESERVATION_PER_JOB", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "21")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", "40")
    own = [jobs.enqueue("Acme", f"k_{i}", f"/tmp/{i}.wav", "acct_acme")
           for i in range(3)]
    other = jobs.enqueue("Other", "k_other", "/tmp/other.wav", "acct_other")
    assert jobs.claim_next()["job_id"] == own[0]
    assert jobs.claim_next()["job_id"] == own[1]
    assert jobs.claim_next()["job_id"] == other
    assert jobs.claim_next() is None
    assert jobs.get(own[2])["status"] == "queued"
    assert jobs.record_cpu_usage(own[0], 1, 1.0)
    assert jobs.claim_next()["job_id"] == own[2]


def test_measured_cpu_is_charged_once_and_budget_blocks_new_attempt(jobs, monkeypatch, caplog):
    import sqlite3
    import time
    monkeypatch.setenv("VOICEGUARD_CPU_RESERVATION_PER_JOB", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", "20")
    first = jobs.enqueue("Acme", "k_a", "/tmp/a.wav", "acct_acme")
    claimed = jobs.claim_next()
    assert claimed["job_id"] == first
    assert jobs.record_cpu_usage(first, claimed["attempts"], 9.0)
    assert not jobs.record_cpu_usage(first, claimed["attempts"], 9.0)
    assert "cpu_budget_threshold scope=account" in caplog.text
    assert "acct_acme" not in caplog.text
    jobs.complete(first, {"ok": True}, expected_attempts=claimed["attempts"])
    second = jobs.enqueue("Acme", "k_b", "/tmp/b.wav", "acct_acme")
    assert jobs.claim_next() is None
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        assert conn.execute("SELECT COUNT(*), SUM(cpu_seconds) FROM cpu_usage").fetchone() == (1, 9.0)
        conn.execute("UPDATE cpu_usage SET at=?", (time.time() - 86401,))
    assert jobs.claim_next()["job_id"] == second


def test_failed_or_crashed_attempt_charges_full_cpu_reservation(jobs, monkeypatch):
    import sqlite3
    monkeypatch.setenv("VOICEGUARD_CPU_RESERVATION_PER_JOB", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "20")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", "20")
    first = jobs.enqueue("Acme", "k_a", "/tmp/a.wav", "acct_acme")
    claimed = jobs.claim_next()
    assert jobs.fail(first, "synthetic crash", expected_attempts=claimed["attempts"])
    second = jobs.enqueue("Acme", "k_b", "/tmp/b.wav", "acct_acme")
    claimed = jobs.claim_next()
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        conn.execute("UPDATE jobs SET started_at='2000-01-01T00:00:00+00:00' WHERE job_id=?", (second,))
    assert jobs.requeue_stale(older_than_seconds=0) == 1
    assert jobs.claim_next() is None
    with sqlite3.connect(os.environ["VOICEGUARD_JOBS_DB"]) as conn:
        rows = conn.execute("SELECT job_id, cpu_seconds FROM cpu_usage ORDER BY job_id").fetchall()
    assert sorted(rows) == sorted([(first, 10.0), (second, 10.0)])


def test_cpu_claim_budget_is_atomic_across_workers(jobs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("VOICEGUARD_CPU_RESERVATION_PER_JOB", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "20")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", "20")
    for i in range(8):
        jobs.enqueue("Acme", f"k_{i}", f"/tmp/{i}.wav", "acct_acme")
    with ThreadPoolExecutor(max_workers=8) as pool:
        claimed = list(pool.map(lambda _: jobs.claim_next(), range(8)))
    assert sum(row is not None for row in claimed) == 2
    with jobs._connect() as conn:
        reserved = conn.execute("SELECT SUM(cpu_reserved_seconds) FROM jobs").fetchone()[0]
    assert reserved == 20


def test_upload_finalization_reserves_cpu_before_queue(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_CPU_RESERVATION_PER_JOB", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", "10")
    monkeypatch.setenv("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", "20")
    first = jobs.reserve("Acme", "k_a", "acct_acme")
    second = jobs.reserve("Acme", "k_b", "acct_acme")
    jobs.finalize_upload(first, "/tmp/a.wav")
    with pytest.raises(jobs.AdmissionDenied, match="account daily CPU capacity"):
        jobs.finalize_upload(second, "/tmp/b.wav")
    assert jobs.get(second)["status"] == "uploading"
    assert jobs.get(first)["cpu_reserved_seconds"] == 10
    claimed = jobs.claim_next()
    assert claimed["job_id"] == first
    assert claimed["cpu_reserved_seconds"] == 10


def test_account_budget_covers_multiple_keys_before_queue_and_inference(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_AUDIO_SECONDS", "2")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_ACCOUNT_DAY", "3")
    first = jobs.reserve("Acme", "k_a", "acct_acme")
    second = jobs.reserve("Acme", "k_b", "acct_acme")
    jobs.finalize_upload(first, "/tmp/first.wav")
    with pytest.raises(jobs.AdmissionDenied, match="account daily decoded-audio"):
        jobs.finalize_upload(second, "/tmp/second.wav")
    assert jobs.claim_next()["job_id"] == first
    jobs.reserve_compute(first, 0.5)
    jobs.finalize_upload(second, "/tmp/second.wav")
    assert jobs.get(second)["account_id"] == "acct_acme"


def test_account_request_limit_is_atomic_across_keys(jobs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("VOICEGUARD_RATE_PER_ACCOUNT_DAY", "2")
    def admit(key):
        try:
            return jobs.reserve("Acme", key, "acct_acme")
        except jobs.AdmissionDenied:
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(x is not None for x in pool.map(admit, ["k_a", "k_b", "k_c", "k_d"])) == 2


def test_reassign_key_carries_recent_usage_to_account(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_ACCOUNT_DAY", "2")
    first = jobs.enqueue("Acme", "k_old", "/tmp/old.wav")
    jobs.claim_next()
    jobs.reserve_compute(first, 1.5)
    jobs.complete(first, {"ok": True})
    jobs.reassign_key_account("k_old", "acct_acme")
    second = jobs.enqueue("Acme", "k_new", "/tmp/new.wav", "acct_acme")
    jobs.claim_next()
    with pytest.raises(jobs.AdmissionDenied, match="account daily decoded-audio"):
        jobs.reserve_compute(second, 0.6)


def test_worst_case_audio_is_reserved_before_queue_and_released_at_decode(jobs, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_AUDIO_SECONDS", "2")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", "3")
    first = jobs.reserve("Acme", "k_1")
    second = jobs.reserve("Acme", "k_1")
    jobs.finalize_upload(first, "/tmp/a.wav")
    with pytest.raises(jobs.AdmissionDenied, match="capacity reserved"):
        jobs.finalize_upload(second, "/tmp/b.wav")
    assert jobs.get(second)["status"] == "uploading"
    assert jobs.claim_next()["job_id"] == first
    jobs.reserve_compute(first, 0.5)
    assert jobs.get(first)["reserved_seconds"] == 0
    jobs.finalize_upload(second, "/tmp/b.wav")
    assert jobs.get(second)["status"] == "queued"


def test_worst_case_reservations_are_atomic(jobs, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("VOICEGUARD_MAX_AUDIO_SECONDS", "1")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", "1")
    ids = [jobs.reserve("Acme", "k_1") for _ in range(2)]

    def finalize(job_id):
        try:
            jobs.finalize_upload(job_id, f"/tmp/{job_id}.wav")
            return "queued"
        except jobs.AdmissionDenied:
            return "limited"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(finalize, ids)) == ["limited", "queued"]
