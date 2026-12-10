#!/usr/bin/env python3
"""jobs.py — SQLite-backed async job queue for VoiceGuard (Phase 7 / C2).

Shared by api.py (enqueue + read) and worker.py (claim + complete/fail).
DB path from $VOICEGUARD_JOBS_DB (default jobs.db), WAL mode, read per call.
"""
import os, sqlite3, json, secrets, functools, time, math, threading, logging, hashlib
from datetime import datetime, timezone, timedelta
from worker_identity import WORKER_ID

log = logging.getLogger("voiceguard.cpu_budget")


def _db_path():
    return os.environ.get("VOICEGUARD_JOBS_DB", "jobs.db")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _connect():
    conn = sqlite3.connect(_db_path(), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


_initialized = set()   # DB paths whose schema has been created this process
_schema_lock = threading.Lock()


def init_db():
    # Memoized per DB path: creating the schema is idempotent but not free
    # (a connection + CREATE + commit); doing it on every enqueue/get was a
    # per-request cost under load. First call per path does the work; rest no-op.
    path = _db_path()
    with _schema_lock:
        if path in _initialized:
            return
        conn = _connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                client TEXT, key_id TEXT,
                account_id TEXT,
                status TEXT NOT NULL,
                created_at TEXT, started_at TEXT, finished_at TEXT,
                input_path TEXT, result_json TEXT, error TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                reserved_seconds REAL NOT NULL DEFAULT 0,
                cpu_reserved_seconds REAL NOT NULL DEFAULT 0,
                worker_pid INTEGER,
                worker_id TEXT,
                heartbeat_at TEXT
            )""")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            if "attempts" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
            if "account_id" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN account_id TEXT")
            conn.execute("UPDATE jobs SET account_id=key_id WHERE account_id IS NULL")
            if "reserved_seconds" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN reserved_seconds REAL NOT NULL DEFAULT 0")
            if "cpu_reserved_seconds" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN cpu_reserved_seconds REAL NOT NULL DEFAULT 0")
            if "worker_pid" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN worker_pid INTEGER")
            if "worker_id" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN worker_id TEXT")
            if "heartbeat_at" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN heartbeat_at TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_key_status ON jobs(key_id, status)")
            conn.execute("""CREATE TABLE IF NOT EXISTS quota_events (
            key_id TEXT NOT NULL, account_id TEXT, at REAL NOT NULL
        )""")
            quota_columns = {row["name"] for row in conn.execute("PRAGMA table_info(quota_events)")}
            if "account_id" not in quota_columns:
                conn.execute("ALTER TABLE quota_events ADD COLUMN account_id TEXT")
            conn.execute("UPDATE quota_events SET account_id=key_id WHERE account_id IS NULL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_quota_key_at ON quota_events(key_id, at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_quota_account_at ON quota_events(account_id, at)")
            conn.execute("""CREATE TABLE IF NOT EXISTS admin_quota_events (
            key_id TEXT NOT NULL, at REAL NOT NULL
        )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_admin_quota_key_at ON admin_quota_events(key_id, at)")
            conn.execute("""CREATE TABLE IF NOT EXISTS compute_usage (
                event_id INTEGER PRIMARY KEY,
                job_id TEXT NOT NULL,
                key_id TEXT NOT NULL,
                account_id TEXT,
                at REAL NOT NULL,
                audio_seconds REAL NOT NULL
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_compute_key_at ON compute_usage(key_id, at)")
            compute_columns = {row["name"] for row in conn.execute("PRAGMA table_info(compute_usage)")}
            if "account_id" not in compute_columns:
                conn.execute("ALTER TABLE compute_usage ADD COLUMN account_id TEXT")
            conn.execute("UPDATE compute_usage SET account_id=key_id WHERE account_id IS NULL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_compute_account_at ON compute_usage(account_id, at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_compute_at ON compute_usage(at)")
            conn.execute("""CREATE TABLE IF NOT EXISTS cpu_usage (
                job_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                key_id TEXT NOT NULL, account_id TEXT NOT NULL,
                at REAL NOT NULL, cpu_seconds REAL NOT NULL,
                PRIMARY KEY(job_id, attempt)
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cpu_account_at ON cpu_usage(account_id, at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_cpu_at ON cpu_usage(at)")
            conn.execute("""CREATE TABLE IF NOT EXISTS cpu_budget_alerts (
                scope TEXT NOT NULL, scope_id TEXT NOT NULL, day TEXT NOT NULL,
                PRIMARY KEY(scope, scope_id, day)
            )""")
            conn.commit()
        finally:
            conn.close()
        _initialized.add(path)


def _with_schema(fn):
    """Ensure the schema exists before the op; if the DB file was deleted/recreated
    mid-process (memoized init_db would otherwise skip re-creating the table), catch
    the 'no such table' error, re-init once, and retry — so callers self-heal instead
    of failing permanently for the rest of the process."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        init_db()
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as e:
            if "no such table" not in str(e).lower():
                raise
            _initialized.discard(_db_path())     # force a real re-create
            init_db()
            return fn(*args, **kwargs)
    return wrapper


def _row_to_job(row):
    if row is None:
        return None
    d = dict(row)
    if d.get("result_json"):
        try:
            d["result"] = json.loads(d["result_json"])
        except Exception:
            d["result"] = None
    d.pop("result_json", None)
    return d


class AdmissionDenied(Exception):
    def __init__(self, reason, status_code, retry_after):
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code
        self.retry_after = max(1, math.ceil(retry_after))


def _positive_limit(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _cpu_budget_config():
    # The reservation must cover the declared production worker's maximum
    # 1800-second wall time at its 2-CPU cgroup limit.
    reservation = _positive_limit("VOICEGUARD_CPU_RESERVATION_PER_JOB", 3600)
    account = _positive_limit("VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY", 14400)
    global_limit = _positive_limit("VOICEGUARD_CPU_SECONDS_GLOBAL_DAY", 72000)
    if account < reservation or global_limit < reservation:
        raise ValueError("CPU budgets must each cover one job reservation")
    return reservation, account, global_limit


def _settle_unmeasured_cpu(conn, where, params):
    """Charge a full reservation when a claimed attempt has no CPU receipt."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO cpu_usage(job_id, attempt, key_id, account_id, at, cpu_seconds) "
        "SELECT job_id, attempts, key_id, account_id, ?, cpu_reserved_seconds "
        "FROM jobs WHERE " + where + " AND cpu_reserved_seconds>0",
        (time.time(), *params))
    if cur.rowcount:
        log.warning("cpu_usage_estimated_after_unmeasured_attempt count=%s", cur.rowcount)


@_with_schema
def reassign_key_account(key_id, account_id):
    """Carry the key's recent usage and active reservations to a new account.

    Called by offline key administration before publishing the new key record.
    Schedule reassignment while uploads are paused so in-flight requests cannot
    arrive with the previous account ID after this transaction.
    """
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        for table in ("jobs", "quota_events", "compute_usage", "cpu_usage"):
            conn.execute(f"UPDATE {table} SET account_id=? WHERE key_id=?",
                         (account_id, key_id))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@_with_schema
def admit_admin(key_id):
    """Atomically rate-limit admin mutations before their request body is read."""
    minute_limit = _positive_limit("VOICEGUARD_ADMIN_RATE_PER_MINUTE", 30)
    day_limit = _positive_limit("VOICEGUARD_ADMIN_RATE_PER_DAY", 500)
    now = time.time()
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM admin_quota_events WHERE at <= ?", (now - 86400,))
            for window, limit, reason in ((60, minute_limit, "admin minute quota exceeded"),
                                          (86400, day_limit, "admin daily quota exceeded")):
                count = conn.execute(
                    "SELECT COUNT(*) FROM admin_quota_events WHERE key_id=? AND at>?",
                    (key_id, now - window)).fetchone()[0]
                if count >= limit:
                    oldest = conn.execute(
                        "SELECT at FROM admin_quota_events WHERE key_id=? AND at>? "
                        "ORDER BY at DESC LIMIT 1 OFFSET ?",
                        (key_id, now - window, limit - 1)).fetchone()[0]
                    raise AdmissionDenied(reason, 429, oldest + window - now)
            conn.execute("INSERT INTO admin_quota_events(key_id, at) VALUES (?,?)", (key_id, now))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


@_with_schema
def reserve_compute(job_id, audio_seconds):
    """Charge actual decoded duration before a worker starts model inference.

    Every processing attempt is charged, including a retry after a worker crash.
    The transaction serializes checks across workers and API processes.
    """
    seconds = float(audio_seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("decoded audio duration must be finite and positive")
    key_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", 3600)
    account_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_PER_ACCOUNT_DAY", 7200)
    global_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_GLOBAL_DAY", 36000)
    now = time.time()
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            job = conn.execute("SELECT key_id, account_id, status, reserved_seconds FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if job is None or job["status"] != "running":
                raise ValueError("compute reservation requires a running job")
            conn.execute("DELETE FROM compute_usage WHERE at <= ?", (now - 86400,))
            used_by_key = conn.execute(
                "SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage WHERE key_id=? AND at>?",
                (job["key_id"], now - 86400)).fetchone()[0]
            pending_key = conn.execute(
                "SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs WHERE key_id=?",
                (job["key_id"],)).fetchone()[0]
            if used_by_key + pending_key - job["reserved_seconds"] + seconds > key_limit:
                raise AdmissionDenied("daily decoded-audio budget exceeded", 429, 86400)
            used_by_account = conn.execute(
                "SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage WHERE account_id=? AND at>?",
                (job["account_id"], now - 86400)).fetchone()[0]
            pending_account = conn.execute(
                "SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs WHERE account_id=?",
                (job["account_id"],)).fetchone()[0]
            if used_by_account + pending_account - job["reserved_seconds"] + seconds > account_limit:
                raise AdmissionDenied("account daily decoded-audio budget exceeded", 429, 86400)
            used_global = conn.execute(
                "SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage WHERE at>?",
                (now - 86400,)).fetchone()[0]
            pending_global = conn.execute("SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs").fetchone()[0]
            if used_global + pending_global - job["reserved_seconds"] + seconds > global_limit:
                raise AdmissionDenied("service decoded-audio budget exceeded", 503, 86400)
            conn.execute(
                "INSERT INTO compute_usage(job_id, key_id, account_id, at, audio_seconds) VALUES (?,?,?,?,?)",
                (job_id, job["key_id"], job["account_id"], now, seconds))
            conn.execute("UPDATE jobs SET reserved_seconds=0 WHERE job_id=?", (job_id,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


@_with_schema
def reserve(client, key_id, account_id=None):
    """Atomically admit a request across API processes before reading its body.

    A request consumes a quota event even if its upload later fails. Uploading
    reservations count against capacity until finalized or aborted. A crashed
    upload is released after 30 minutes; normal uploads finish within the proxy
    timeout and the middleware aborts failed requests immediately.
    """
    minute_limit = _positive_limit("VOICEGUARD_RATE_PER_MINUTE", 30)
    day_limit = _positive_limit("VOICEGUARD_RATE_PER_DAY", 500)
    account_day_limit = _positive_limit("VOICEGUARD_RATE_PER_ACCOUNT_DAY", 1000)
    key_limit = _positive_limit("VOICEGUARD_MAX_ACTIVE_PER_KEY", 10)
    account_active_limit = _positive_limit("VOICEGUARD_MAX_ACTIVE_PER_ACCOUNT", 20)
    global_limit = _positive_limit("VOICEGUARD_MAX_ACTIVE_JOBS", 50)
    now = time.time()
    account_id = account_id or key_id
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM jobs WHERE status='uploading' AND created_at < ?", (cutoff,))
            conn.execute("DELETE FROM quota_events WHERE at <= ?", (now - 86400,))
            for window, limit, reason in ((60, minute_limit, "minute quota exceeded"),
                                          (86400, day_limit, "daily quota exceeded")):
                rows = conn.execute(
                    "SELECT at FROM quota_events WHERE key_id=? AND at>? ORDER BY at LIMIT 1 OFFSET ?",
                    (key_id, now - window, limit - 1)).fetchone()
                if rows is not None:
                    oldest = conn.execute(
                        "SELECT MIN(at) FROM (SELECT at FROM quota_events WHERE key_id=? AND at>? "
                        "ORDER BY at DESC LIMIT ?)", (key_id, now - window, limit)).fetchone()[0]
                    raise AdmissionDenied(reason, 429, oldest + window - now)
            account_count = conn.execute(
                "SELECT COUNT(*) FROM quota_events WHERE account_id=? AND at>?",
                (account_id, now - 86400)).fetchone()[0]
            if account_count >= account_day_limit:
                raise AdmissionDenied("account daily request budget exceeded", 429, 86400)
            active = "('uploading','queued','running')"
            key_count = conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE key_id=? AND status IN {active}", (key_id,)).fetchone()[0]
            if key_count >= key_limit:
                raise AdmissionDenied("key job capacity reached", 429, 30)
            account_active = conn.execute(
                f"SELECT COUNT(*) FROM jobs WHERE account_id=? AND status IN {active}",
                (account_id,)).fetchone()[0]
            if account_active >= account_active_limit:
                raise AdmissionDenied("account job capacity reached", 429, 30)
            total = conn.execute(f"SELECT COUNT(*) FROM jobs WHERE status IN {active}").fetchone()[0]
            if total >= global_limit:
                raise AdmissionDenied("service job capacity reached", 503, 30)
            job_id = "j_" + secrets.token_hex(8)
            conn.execute("INSERT INTO jobs(job_id, client, key_id, account_id, status, created_at) VALUES (?,?,?,?,?,?)",
                         (job_id, client, key_id, account_id, "uploading", _now()))
            conn.execute("INSERT INTO quota_events(key_id, account_id, at) VALUES (?,?,?)",
                         (key_id, account_id, now))
            conn.execute("COMMIT")
            return job_id
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


@_with_schema
def finalize_upload(job_id, input_path):
    max_seconds = _positive_limit("VOICEGUARD_MAX_AUDIO_SECONDS", 900)
    key_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", 3600)
    account_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_PER_ACCOUNT_DAY", 7200)
    global_limit = _positive_limit("VOICEGUARD_AUDIO_SECONDS_GLOBAL_DAY", 36000)
    cpu_reservation, account_cpu_limit, global_cpu_limit = _cpu_budget_config()
    now = time.time()
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            job = conn.execute("SELECT key_id, account_id FROM jobs WHERE job_id=? AND status='uploading'",
                               (job_id,)).fetchone()
            if job is None:
                raise ValueError("upload reservation is missing or expired")
            conn.execute("DELETE FROM compute_usage WHERE at <= ?", (now - 86400,))
            key_used = conn.execute("SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage "
                                    "WHERE key_id=?", (job["key_id"],)).fetchone()[0]
            key_pending = conn.execute("SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs "
                                       "WHERE key_id=?", (job["key_id"],)).fetchone()[0]
            if key_used + key_pending + max_seconds > key_limit:
                raise AdmissionDenied("daily decoded-audio capacity reserved", 429, 86400)
            account_used = conn.execute(
                "SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage WHERE account_id=?",
                (job["account_id"],)).fetchone()[0]
            account_pending = conn.execute(
                "SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs WHERE account_id=?",
                (job["account_id"],)).fetchone()[0]
            if account_used + account_pending + max_seconds > account_limit:
                raise AdmissionDenied("account daily decoded-audio capacity reserved", 429, 86400)
            global_used = conn.execute("SELECT COALESCE(SUM(audio_seconds), 0) FROM compute_usage").fetchone()[0]
            global_pending = conn.execute("SELECT COALESCE(SUM(reserved_seconds), 0) FROM jobs").fetchone()[0]
            if global_used + global_pending + max_seconds > global_limit:
                raise AdmissionDenied("service decoded-audio capacity reserved", 503, 86400)
            account_cpu_used = conn.execute(
                "SELECT COALESCE(SUM(cpu_seconds),0) FROM cpu_usage "
                "WHERE account_id=? AND at>?", (job["account_id"], now - 86400)).fetchone()[0]
            account_cpu_pending = conn.execute(
                "SELECT COALESCE(SUM(cpu_reserved_seconds),0) FROM jobs "
                "WHERE account_id=?", (job["account_id"],)).fetchone()[0]
            if account_cpu_used + account_cpu_pending + cpu_reservation > account_cpu_limit:
                raise AdmissionDenied("account daily CPU capacity reserved", 429, 86400)
            global_cpu_used = conn.execute(
                "SELECT COALESCE(SUM(cpu_seconds),0) FROM cpu_usage WHERE at>?",
                (now - 86400,)).fetchone()[0]
            global_cpu_pending = conn.execute(
                "SELECT COALESCE(SUM(cpu_reserved_seconds),0) FROM jobs").fetchone()[0]
            if global_cpu_used + global_cpu_pending + cpu_reservation > global_cpu_limit:
                raise AdmissionDenied("service daily CPU capacity reserved", 503, 86400)
            conn.execute("UPDATE jobs SET status='queued', input_path=?, reserved_seconds=?, "
                         "cpu_reserved_seconds=? WHERE job_id=?",
                         (input_path, max_seconds, cpu_reservation, job_id))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


@_with_schema
def abort_reservation(job_id):
    conn = _connect()
    try:
        conn.execute("DELETE FROM jobs WHERE job_id=? AND status='uploading'", (job_id,))
        conn.commit()
    finally:
        conn.close()


@_with_schema
def enqueue(client, key_id, input_path, account_id=None):
    job_id = "j_" + secrets.token_hex(8)
    conn = _connect()
    try:
        conn.execute(
            "INSERT INTO jobs(job_id, client, key_id, account_id, status, created_at, input_path) "
            "VALUES (?,?,?,?,?,?,?)",
            (job_id, client, key_id, account_id or key_id, "queued", _now(), input_path))
        conn.commit()
    finally:
        conn.close()
    return job_id


@_with_schema
def claim_next():
    cpu_reservation, account_cpu_limit, global_cpu_limit = _cpu_budget_config()
    conn = _connect()
    try:
        conn.isolation_level = None                  # manual transaction control
        conn.execute("BEGIN IMMEDIATE")
        try:
            now = time.time()
            conn.execute("DELETE FROM cpu_usage WHERE at <= ?", (now - 86400,))
            used_global = conn.execute(
                "SELECT COALESCE(SUM(cpu_seconds),0) FROM cpu_usage WHERE at>?",
                (now - 86400,)).fetchone()[0]
            pending_global = conn.execute(
                "SELECT COALESCE(SUM(cpu_reserved_seconds),0) FROM jobs").fetchone()[0]
            row = None
            for candidate in conn.execute(
                    "SELECT job_id, account_id, cpu_reserved_seconds FROM jobs "
                    "WHERE status='queued' ORDER BY created_at"):
                additional = 0 if candidate["cpu_reserved_seconds"] > 0 else cpu_reservation
                if used_global + pending_global + additional > global_cpu_limit:
                    continue
                used_account = conn.execute(
                    "SELECT COALESCE(SUM(cpu_seconds),0) FROM cpu_usage "
                    "WHERE account_id=? AND at>?",
                    (candidate["account_id"], now - 86400)).fetchone()[0]
                pending_account = conn.execute(
                    "SELECT COALESCE(SUM(cpu_reserved_seconds),0) FROM jobs "
                    "WHERE account_id=?", (candidate["account_id"],)).fetchone()[0]
                if used_account + pending_account + additional <= account_cpu_limit:
                    row = candidate
                    break
            if row is None:
                conn.execute("COMMIT")
                return None
            job_id = row["job_id"]
            cur = conn.execute(
                "UPDATE jobs SET status='running', started_at=?, attempts=attempts+1, "
                "worker_pid=?, worker_id=?, heartbeat_at=NULL, cpu_reserved_seconds=? "
                "WHERE job_id=? AND status='queued'",
                (_now(), os.getpid(), WORKER_ID,
                 row["cpu_reserved_seconds"] or cpu_reservation, job_id))
            claimed = cur.rowcount == 1
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")                 # never leave the write txn open on error
            raise
        if not claimed:
            return None                              # another worker grabbed it
        return _row_to_job(conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())
    finally:
        conn.close()


@_with_schema
def record_cpu_usage(job_id, expected_attempts, cpu_seconds):
    """Settle the claimed attempt using measured worker-process CPU time."""
    seconds = float(cpu_seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("CPU duration must be finite and nonnegative")
    _, account_limit, global_limit = _cpu_budget_config()
    conn = _connect()
    alerts = []
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT key_id, account_id, cpu_reserved_seconds FROM jobs "
            "WHERE job_id=? AND status='running' AND attempts=?",
            (job_id, expected_attempts)).fetchone()
        if row is None:
            conn.execute("ROLLBACK")
            return False
        if row["cpu_reserved_seconds"] <= 0:
            conn.execute("ROLLBACK")
            return False
        now = time.time()
        conn.execute("INSERT INTO cpu_usage(job_id, attempt, key_id, account_id, at, cpu_seconds) "
                     "VALUES (?,?,?,?,?,?)",
                     (job_id, expected_attempts, row["key_id"], row["account_id"], now, seconds))
        conn.execute("UPDATE jobs SET cpu_reserved_seconds=0 WHERE job_id=?", (job_id,))
        day = datetime.now(timezone.utc).date().isoformat()
        conn.execute("DELETE FROM cpu_budget_alerts WHERE day < ?",
                     ((datetime.now(timezone.utc) - timedelta(days=7)).date().isoformat(),))
        for scope, scope_id, limit, filter_sql, args in (
                ("account", row["account_id"], account_limit, "account_id=?", (row["account_id"],)),
                ("global", "service", global_limit, "1=1", ())):
            used = conn.execute(
                "SELECT COALESCE(SUM(cpu_seconds),0) FROM cpu_usage "
                f"WHERE {filter_sql} AND at>?", (*args, now - 86400)).fetchone()[0]
            if used >= limit * 0.8:
                cur = conn.execute("INSERT OR IGNORE INTO cpu_budget_alerts(scope, scope_id, day) "
                                   "VALUES (?,?,?)", (scope, scope_id, day))
                if cur.rowcount:
                    alerts.append((scope, scope_id, round(used, 2), limit))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    for scope, scope_id, used, limit in alerts:
        identifier = hashlib.sha256(scope_id.encode()).hexdigest()[:12]
        log.warning("cpu_budget_threshold scope=%s id_hash=%s used_seconds=%s limit_seconds=%s",
                    scope, identifier, used, limit)
    return True


@_with_schema
def complete(job_id, result, expected_attempts=None):
    conn = _connect()
    try:
        where = "job_id=? AND status='running'"
        values = [json.dumps(result), _now(), job_id]
        if expected_attempts is not None:
            where += " AND attempts=?"
            values.append(expected_attempts)
        _settle_unmeasured_cpu(conn, where, values[2:])
        cur = conn.execute(f"UPDATE jobs SET status='done', result_json=?, finished_at=?, "
                           f"reserved_seconds=0, cpu_reserved_seconds=0 WHERE {where}", values)
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


@_with_schema
def fail(job_id, error, expected_attempts=None):
    conn = _connect()
    try:
        where = "job_id=? AND status='running'"
        values = [str(error), _now(), job_id]
        if expected_attempts is not None:
            where += " AND attempts=?"
            values.append(expected_attempts)
        _settle_unmeasured_cpu(conn, where, values[2:])
        cur = conn.execute(f"UPDATE jobs SET status='error', error=?, finished_at=?, "
                           f"reserved_seconds=0, cpu_reserved_seconds=0 WHERE {where}", values)
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


@_with_schema
def get(job_id):
    conn = _connect()
    try:
        return _row_to_job(conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())
    finally:
        conn.close()


@_with_schema
def heartbeat(job_id, expected_attempts):
    conn = _connect()
    try:
        cur = conn.execute("UPDATE jobs SET heartbeat_at=? WHERE job_id=? AND status='running' "
                           "AND attempts=? AND worker_id=?",
                           (_now(), job_id, expected_attempts, WORKER_ID))
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


@_with_schema
def running_for_worker(worker_id):
    conn = _connect()
    try:
        return [dict(row) for row in conn.execute(
            "SELECT job_id, started_at, attempts FROM jobs WHERE status='running' AND worker_id=?",
            (worker_id,))]
    finally:
        conn.close()


@_with_schema
def requeue_stale(older_than_seconds=None, worker_id=None):
    """Requeue running jobs orphaned by a crash — only those whose started_at is
    older than the threshold, so a peer worker's active job is left alone."""
    if older_than_seconds is None:
        older_than_seconds = max(600, _positive_limit("VOICEGUARD_MAX_JOB_WALL_SECONDS", 1800) + 60)
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)).isoformat()
    max_attempts = _positive_limit("VOICEGUARD_MAX_JOB_ATTEMPTS", 2)
    owner_filter = " AND worker_id=?" if worker_id is not None else ""
    params = (cutoff, max_attempts) + ((worker_id,) if worker_id is not None else ())
    conn = _connect()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        _settle_unmeasured_cpu(
            conn,
            "status='running' AND COALESCE(heartbeat_at, started_at) < ?" + owner_filter,
            (cutoff,) + ((worker_id,) if worker_id is not None else ()))
        conn.execute(
            "UPDATE jobs SET status='error', error='worker retry limit exceeded', "
            "finished_at=?, reserved_seconds=0, cpu_reserved_seconds=0 "
            "WHERE status='running' AND COALESCE(heartbeat_at, started_at) < ? "
            "AND attempts>=?" + owner_filter,
            (_now(),) + params)
        cur = conn.execute(
            "UPDATE jobs SET status='queued', started_at=NULL, heartbeat_at=NULL, "
            "worker_pid=NULL, worker_id=NULL, cpu_reserved_seconds=0 "
            "WHERE status='running' AND COALESCE(heartbeat_at, started_at) < ? "
            "AND attempts<?" + owner_filter,
            params)
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
