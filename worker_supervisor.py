#!/usr/bin/env python3
"""Restart the model worker and enforce a wall-clock limit outside its process."""
import logging
import os
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import evaluations
import jobs


log = logging.getLogger("worker-supervisor")


def _positive_seconds(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _expired(started_at, limit_seconds, now=None):
    if not started_at:
        return False
    now = time.time() if now is None else now
    return now - datetime.fromisoformat(started_at).timestamp() >= limit_seconds


def _running_over_deadline(worker_id, now=None):
    customer_limit = _positive_seconds("VOICEGUARD_MAX_JOB_WALL_SECONDS", 1800)
    evaluation_limit = _positive_seconds("VOICEGUARD_MAX_EVAL_WALL_SECONDS", 1800)
    overdue = []
    for row in jobs.running_for_worker(worker_id):
        if _expired(row["started_at"], customer_limit, now):
            overdue.append(("job", row["job_id"], row["attempts"]))
    for row in evaluations.running_for_worker(worker_id):
        if _expired(row["started_at"], evaluation_limit, now):
            overdue.append(("evaluation", row["sample_id"], row["attempts"]))
    return overdue


def _kill_worker_tree(child):
    if child.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(child.pid, signal.SIGKILL)
        else:
            child.kill()
    except ProcessLookupError:
        pass
    child.wait(timeout=30)


def _mark_timed_out(overdue):
    for kind, item_id, attempts in overdue:
        if kind == "job":
            jobs.fail(item_id, "inference wall-clock limit exceeded", expected_attempts=attempts)
        else:
            evaluations.fail_sample(item_id, "inference wall-clock limit exceeded",
                                    expected_attempts=attempts)


def _recover_child(worker_id):
    # Only this dead child is eligible; peer workers may still be active.
    jobs.requeue_stale(older_than_seconds=0, worker_id=worker_id)
    evaluations.requeue_stale(older_than_seconds=0, worker_id=worker_id)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    child_script = str(Path(__file__).with_name("worker.py"))
    while not stop:
        worker_id = secrets.token_hex(16)
        child_env = dict(os.environ, VOICEGUARD_WORKER_ID=worker_id)
        child = subprocess.Popen([sys.executable, child_script],
                                 start_new_session=(os.name == "posix"), env=child_env)
        log.info("started worker pid=%s", child.pid)
        overdue = []
        try:
            while not stop and child.poll() is None:
                overdue = _running_over_deadline(worker_id)
                if overdue:
                    log.error("worker pid=%s exceeded inference deadline", child.pid)
                    break
                time.sleep(1)
        finally:
            _kill_worker_tree(child)
        if overdue:
            _mark_timed_out(overdue)
        _recover_child(worker_id)
        if not stop:
            time.sleep(2)


if __name__ == "__main__":
    main()
