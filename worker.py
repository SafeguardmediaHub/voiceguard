#!/usr/bin/env python3
"""worker.py — VoiceGuard async detection worker (Phase 7 / C2).

Polls the SQLite job queue, runs detector.detect on each job's input, writes the
result back, and deletes the input file. Run alongside the API:
    python worker.py
"""
import os, time, logging, threading
from contextlib import contextmanager
import jobs
import detector
import evaluations

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger("worker")


@contextmanager
def _heartbeat(callback):
    interval = max(1, int(os.environ.get("VOICEGUARD_WORKER_HEARTBEAT_SECONDS", "15")))
    stop = threading.Event()

    def beat():
        while not stop.is_set():
            try:
                if not callback():
                    return
            except Exception as exc:
                log.error(f"worker heartbeat failed: {exc}")
            stop.wait(interval)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


def process_one(mode=None):
    """Claim and process one customer job, then a queued evaluation item.

    Customer detection work keeps priority. Evaluation samples run with audit=False:
    they are labelled test data, not customer detections, and must not enter the
    tamper-evident chain of custody.
    """
    mode = mode or os.environ.get("VOICEGUARD_WORKER_MODE", "both")
    if mode not in {"both", "customer", "evaluation"}:
        raise ValueError("VOICEGUARD_WORKER_MODE must be both, customer or evaluation")
    job = jobs.claim_next() if mode != "evaluation" else None
    if job is not None:
        job_id, path = job["job_id"], job["input_path"]
        log.info(f"processing {job_id} ({path})")
        try:
            cpu_started = time.process_time()
            with _heartbeat(lambda: jobs.heartbeat(job_id, job["attempts"])):
                try:
                    result = detector.detect(path, on_decoded=lambda seconds: jobs.reserve_compute(job_id, seconds))
                finally:
                    jobs.record_cpu_usage(job_id, job["attempts"],
                                          time.process_time() - cpu_started)
            if jobs.complete(job_id, result, expected_attempts=job["attempts"]):
                log.info(f"done {job_id}: {result.get('verdict')}")
            else:
                log.warning(f"discarded stale completion for {job_id}")
        except Exception as e:
            jobs.fail(job_id, str(e), expected_attempts=job["attempts"])
            log.error(f"failed {job_id}: {e}")
        finally:
            try:
                os.unlink(path)
            except Exception:
                pass
        return True

    sample = evaluations.claim_next_sample() if mode != "customer" else None
    if sample is None:
        return False
    sample_id, path = sample["sample_id"], sample["stored_path"]
    log.info(f"evaluating {sample_id} ({path})")
    try:
        cpu_started = time.process_time()
        with _heartbeat(lambda: evaluations.heartbeat_sample(sample_id, sample["attempts"])):
            try:
                result = detector.detect(path, audit=False)
            finally:
                evaluations.record_cpu_usage(sample_id, sample["attempts"],
                                             time.process_time() - cpu_started)
        if evaluations.complete_sample(sample_id, result, expected_attempts=sample["attempts"]):
            log.info(f"evaluation complete {sample_id}: {result.get('verdict')}")
        else:
            log.warning(f"discarded stale evaluation completion for {sample_id}")
    except Exception as e:
        evaluations.fail_sample(sample_id, str(e), expected_attempts=sample["attempts"])
        log.error(f"evaluation failed {sample_id}: {e}")
    # Retain labelled evaluation audio. It is part of the batch evidence and
    # may be re-run deliberately; cleanup is an explicit retention operation.
    return True


def run_forever(poll_interval=0.5):
    log.info(f"worker started (active bundle {detector.ACTIVE_VERSION}); polling every {poll_interval}s")
    while True:
        try:
            processed = process_one()
        except Exception as e:
            # A DB error (e.g. 'database is locked' under load) must not kill the
            # worker — log and keep polling. requeue_stale on next start recovers.
            log.error(f"process_one crashed, continuing: {e}")
            processed = False
        if not processed:
            time.sleep(poll_interval)


if __name__ == "__main__":
    n = jobs.requeue_stale()
    n_eval = evaluations.requeue_stale()
    if n:
        log.info(f"requeued {n} stale running job(s)")
    if n_eval:
        log.info(f"requeued {n_eval} stale evaluation sample(s)")
    run_forever()
