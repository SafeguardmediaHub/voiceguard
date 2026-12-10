# tests/test_backup.py
"""Backup unit tests. No weights, no network — runs in the fast CI tier."""
import json
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deploy import backup
from cryptography.fernet import Fernet


TEST_BACKUP_KEY = Fernet.generate_key().decode()


def _run_backup(*args, **kwargs):
    return backup.run_backup(*args, fernet_key=TEST_BACKUP_KEY, **kwargs)


def _make_db(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, status TEXT)")
    con.execute("INSERT INTO jobs VALUES ('j1', 'done')")
    con.execute("INSERT INTO jobs VALUES ('j2', 'queued')")
    con.commit()
    return con                      # left OPEN: a live writer is the realistic case


def test_snapshot_is_consistent_while_the_db_is_open(tmp_path):
    src = tmp_path / "jobs.db"
    con = _make_db(str(src))
    dest = backup.snapshot_sqlite(str(src), str(tmp_path / "snap.db"))
    con.close()

    rows = sqlite3.connect(dest).execute("SELECT job_id, status FROM jobs ORDER BY job_id").fetchall()
    assert rows == [("j1", "done"), ("j2", "queued")]


def test_encrypt_round_trip(tmp_path):
    from cryptography.fernet import Fernet

    key = Fernet.generate_key().decode()
    src = tmp_path / "secret.json"
    src.write_text('{"key_id": "k_abc"}', encoding="utf-8")

    enc = backup.encrypt_file(str(src), str(tmp_path / "secret.json.enc"), key)
    blob = open(enc, "rb").read()
    assert b"k_abc" not in blob                       # ciphertext, not plaintext

    assert Fernet(key.encode()).decrypt(blob).decode() == '{"key_id": "k_abc"}'


def test_streaming_backup_is_fernet_compatible_across_chunks(tmp_path):
    key = Fernet.generate_key().decode()
    payload = os.urandom(2 * 1024 * 1024 + 37)
    source = tmp_path / "large.db"
    source.write_bytes(payload)
    encrypted = backup.encrypt_file(str(source), str(tmp_path / "large.db.enc"), key)
    assert Fernet(key.encode()).decrypt(open(encrypted, "rb").read()) == payload


def test_run_backup_uploads_both_artifacts_under_a_dated_prefix(tmp_path, fake_s3):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(str(data / "jobs.db")).close()
    (data / "auth_keys.json").write_text(json.dumps([{"key_id": "k_1"}]), encoding="utf-8")

    keys = _run_backup(fake_s3, "bkt", "voiceguard/model_store",
                             str(data), str(tmp_path / "out"), now="2026-07-21")

    assert sorted(keys) == [
        "voiceguard/model_store/backups/2026-07-21/auth_keys.json.enc",
        "voiceguard/model_store/backups/2026-07-21/jobs.db.enc",
    ]
    assert all(("bkt", k) in fake_s3.store for k in keys)


def test_run_backup_encrypts_uploaded_artifacts(tmp_path, fake_s3):
    from cryptography.fernet import Fernet

    fkey = Fernet.generate_key().decode()
    data = tmp_path / "data"
    data.mkdir()
    _make_db(str(data / "jobs.db")).close()
    (data / "auth_keys.json").write_text('[{"key_id": "k_1"}]', encoding="utf-8")

    keys = backup.run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"),
                             fernet_key=fkey, now="2026-07-21")

    assert sorted(keys) == ["p/backups/2026-07-21/auth_keys.json.enc",
                            "p/backups/2026-07-21/jobs.db.enc"]
    stored = fake_s3.store[("bkt", "p/backups/2026-07-21/auth_keys.json.enc")]
    assert b"k_1" not in stored
    assert Fernet(fkey.encode()).decrypt(stored) == b'[{"key_id": "k_1"}]'


def test_run_backup_includes_the_tamper_evident_audit_log(tmp_path, fake_s3):
    """The audit log is the one artifact whose whole purpose is durable evidence;
    a droplet loss must not be able to destroy it."""
    data = tmp_path / "data"
    (data / "governance").mkdir(parents=True)
    _make_db(str(data / "jobs.db")).close()
    # write_bytes, not write_text: the latter translates \n -> \r\n on Windows and
    # the backup must be a byte-for-byte copy (the hash chain is over exact bytes).
    (data / "governance" / "audit_log.jsonl").write_bytes(
        b'{"seq":1,"verdict":"AUTO_FAKE"}\n')

    keys = _run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"),
                             now="2026-07-21")

    assert "p/backups/2026-07-21/audit_log.jsonl.enc" in keys
    assert Fernet(TEST_BACKUP_KEY.encode()).decrypt(
        fake_s3.store[("bkt", "p/backups/2026-07-21/audit_log.jsonl.enc")]) == \
        b'{"seq":1,"verdict":"AUTO_FAKE"}\n'


def test_run_backup_includes_evaluation_database_when_present(tmp_path, fake_s3):
    data = tmp_path / "data"
    data.mkdir()
    _make_db(str(data / "jobs.db")).close()
    _make_db(str(data / "evaluations.db")).close()
    keys = _run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"), now="2026-07-21")
    assert "p/backups/2026-07-21/evaluations.db.enc" in keys


def test_missing_audit_log_is_not_fatal(tmp_path, fake_s3):
    """A droplet that has served no detections yet has no audit log."""
    data = tmp_path / "data"
    data.mkdir()
    _make_db(str(data / "jobs.db")).close()

    keys = _run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"), now="2026-07-21")
    assert keys == ["p/backups/2026-07-21/jobs.db.enc"]


def test_missing_auth_keys_is_not_fatal(tmp_path, fake_s3):
    """A droplet with no keys issued yet must still back up the queue."""
    data = tmp_path / "data"
    data.mkdir()
    _make_db(str(data / "jobs.db")).close()

    keys = _run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"), now="2026-07-21")
    assert keys == ["p/backups/2026-07-21/jobs.db.enc"]


def test_backup_uses_isolated_state_after_migration(tmp_path, fake_s3):
    data = tmp_path / "data"
    (data / "state" / "governance").mkdir(parents=True)
    _make_db(str(data / "state" / "jobs.db")).close()
    (data / "state" / "governance" / "audit_log.jsonl").write_bytes(b"isolated audit\n")
    (data / "auth_keys.json").write_text('[]', encoding="utf-8")
    # A rollback copy may remain at the old path; the live state takes precedence.
    _make_db(str(data / "jobs.db")).close()

    keys = _run_backup(fake_s3, "bkt", "p", str(data), str(tmp_path / "out"), now="2026-07-21")
    assert sorted(keys) == ["p/backups/2026-07-21/audit_log.jsonl.enc",
                            "p/backups/2026-07-21/auth_keys.json.enc",
                            "p/backups/2026-07-21/jobs.db.enc"]
    assert Fernet(TEST_BACKUP_KEY.encode()).decrypt(
        fake_s3.store[("bkt", "p/backups/2026-07-21/audit_log.jsonl.enc")]) == b"isolated audit\n"


def test_missing_or_invalid_backup_key_fails_before_staging_or_upload(tmp_path, fake_s3):
    data = tmp_path / "data"
    data.mkdir()
    (data / "auth_keys.json").write_text("synthetic", encoding="utf-8")
    out = tmp_path / "out"
    for key in (None, "not-a-fernet-key"):
        with pytest.raises(ValueError, match="VOICEGUARD_BACKUP_KEY"):
            backup.run_backup(fake_s3, "bkt", "p", str(data), str(out), fernet_key=key)
    assert not out.exists()
    assert fake_s3.store == {}


def test_upload_failure_removes_private_staging_and_preserves_other_files(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "auth_keys.json").write_text("synthetic", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")

    def fail_upload(client, bucket, key, staged):
        assert staged.endswith(".enc")
        assert not os.path.exists(staged[:-4])
        raise RuntimeError("simulated upload failure")

    monkeypatch.setattr(backup.remote_store, "upload_file", fail_upload)
    with pytest.raises(RuntimeError, match="simulated upload failure"):
        _run_backup(object(), "bkt", "p", str(data), str(out))
    assert [entry.name for entry in out.iterdir()] == ["keep.txt"]


def test_cli_checks_key_before_creating_remote_client(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("VOICEGUARD_BACKUP_KEY", raising=False)
    monkeypatch.setattr(backup.remote_store, "make_client",
                        lambda: pytest.fail("network client created without encryption key"))
    assert backup.main(["--data-dir", str(tmp_path)]) == 2
    assert "VOICEGUARD_BACKUP_KEY is required" in capsys.readouterr().err
