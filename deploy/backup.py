#!/usr/bin/env python3
"""deploy/backup.py — nightly backup of VoiceGuard's critical state to Spaces.

Backs up the things a droplet loss would otherwise destroy:
  * auth_keys.json              — losing it revokes every client's API key
  * jobs.db                     — the job queue and its results
  * governance/audit_log.jsonl  — the tamper-evident chain-of-custody log. It is
    the one artifact whose entire purpose is durable evidence, so it is also the
    one that must survive the droplet. Paths are relative to --data-dir, which is
    the vg-data volume the container writes to (VOICEGUARD_GOVERNANCE_DIR).
    After worker isolation, jobs/evaluations/governance are under state/ while
    auth_keys.json stays at the volume root. The backup selects that layout.

jobs.db runs in WAL mode, so it is captured with SQLite's online backup API
rather than a file copy: a copy taken mid-write is not guaranteed consistent.

Mandatory client-side encryption (Fernet / AES-128-CBC + HMAC) via
$VOICEGUARD_BACKUP_KEY. Backups fail closed without a valid key.

Run from cron on the droplet — see docs/RUNBOOK-deploy.md:
    python deploy/backup.py --data-dir /var/lib/docker/volumes/voiceguard_vg-data/_data
"""
import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import remote_store

# Paths relative to --data-dir. Staged (and uploaded) under their basename, which
# is unique across this set.
ARTIFACTS = ("jobs.db", "evaluations.db", "auth_keys.json", "governance/audit_log.jsonl")
ISOLATED_ARTIFACTS = ("state/jobs.db", "state/evaluations.db", "auth_keys.json",
                      "state/governance/audit_log.jsonl")


def snapshot_sqlite(src_path, dest_path):
    """Consistent copy of a live (WAL-mode) SQLite database. Returns dest_path."""
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(dest_path)
        try:
            src.backup(dst)          # online backup API: safe against concurrent writers
        finally:
            dst.close()
    finally:
        src.close()
    return dest_path


def encrypt_file(src_path, dest_path, key):
    """Fernet-encrypt src_path to dest_path. `key` is a urlsafe-base64 Fernet key."""
    from cryptography.fernet import Fernet

    token = Fernet(key.encode() if isinstance(key, str) else key)
    with open(src_path, "rb") as f:
        blob = token.encrypt(f.read())
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(blob)
    return dest_path


def validate_backup_key(key):
    from cryptography.fernet import Fernet

    if not key:
        raise ValueError("VOICEGUARD_BACKUP_KEY is required")
    try:
        Fernet(key.encode() if isinstance(key, str) else key)
    except (TypeError, ValueError) as exc:
        raise ValueError("VOICEGUARD_BACKUP_KEY is invalid") from exc


def run_backup(client, bucket, prefix, data_dir, out_dir, fernet_key=None, now=None):
    """Snapshot, encrypt, and upload each artifact. Returns object keys."""
    validate_backup_key(fernet_key)
    stamp = now or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    os.makedirs(out_dir, exist_ok=True)
    uploaded = []

    state_dir = os.path.join(data_dir, "state")
    isolated = os.path.exists(os.path.join(state_dir, "jobs.db")) or (
        os.path.isdir(state_dir) and not os.path.exists(os.path.join(data_dir, "jobs.db")))
    # TemporaryDirectory uses mode 0700 and cleans snapshots even when encrypt
    # or upload raises. Do not remove the caller's out_dir: it may contain other
    # files. A process killed without cleanup still needs an operator sweep.
    with tempfile.TemporaryDirectory(prefix="backup-", dir=out_dir) as scratch:
        for rel in ISOLATED_ARTIFACTS if isolated else ARTIFACTS:
            src = os.path.join(data_dir, rel)
            if not os.path.exists(src):
                # A new droplet may have no keys or audit log yet.
                continue

            name = os.path.basename(rel)
            staged = os.path.join(scratch, name)
            if name.endswith(".db"):
                snapshot_sqlite(src, staged)
            else:
                shutil.copy2(src, staged)

            encrypted = encrypt_file(staged, staged + ".enc", fernet_key)
            os.unlink(staged)
            key = f"{prefix}/backups/{stamp}/{name}.enc"
            remote_store.upload_file(client, bucket, key, encrypted)
            uploaded.append(key)

    return uploaded


def main(argv=None):
    p = argparse.ArgumentParser(description="Back up VoiceGuard state to Spaces")
    p.add_argument("--data-dir", required=True,
                   help="host path of the vg-data volume (contains jobs.db, auth_keys.json)")
    p.add_argument("--out-dir", default="/tmp/voiceguard-backup",
                   help="scratch dir for snapshots before upload")
    args = p.parse_args(argv)

    backup_key = os.environ.get("VOICEGUARD_BACKUP_KEY")
    try:
        validate_backup_key(backup_key)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    client = remote_store.make_client()
    bucket, prefix = remote_store.bucket_prefix()
    keys = run_backup(client, bucket, prefix, args.data_dir, args.out_dir,
                      fernet_key=backup_key)

    if not keys:
        print("WARNING: nothing backed up — is --data-dir correct?", file=sys.stderr)
        return 1
    for k in keys:
        print(f"uploaded s3://{bucket}/{k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
