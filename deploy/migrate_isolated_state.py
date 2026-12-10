#!/usr/bin/env python3
"""Copy legacy /data runtime state into the worker-isolated subtree.

Run only after stopping API and worker containers and taking a backup. The
default is a read-only plan; --apply --services-stopped performs the copy.
Legacy files are retained for rollback and are not mounted into the worker.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


DATABASES = ("jobs.db", "evaluations.db")
DIRECTORIES = ("jobs_input", "evaluations", "governance")
PATH_REWRITES = {
    "jobs.db": (("jobs", "input_path", "/data/jobs_input/", "/data/state/jobs_input/"),),
    "evaluations.db": (
        ("evaluation_samples", "stored_path", "/data/evaluations/", "/data/state/evaluations/"),
        ("training_dataset_samples", "stored_path", "/data/evaluations/", "/data/state/evaluations/"),
    ),
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _reject_symlinks(path):
    if path.is_symlink():
        raise ValueError(f"symlink in migration source: {path}")
    if path.is_dir():
        for current, dirs, files in os.walk(path, followlinks=False):
            for name in dirs + files:
                child = Path(current) / name
                if child.is_symlink():
                    raise ValueError(f"symlink in migration source: {child}")


def _copy_directory(src, dest):
    _reject_symlinks(src)
    if dest.is_symlink():
        raise ValueError(f"symlink in migration target: {dest}")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"migration target is not empty: {dest}")
    shutil.copytree(src, dest, dirs_exist_ok=True)
    for current, _, files in os.walk(src):
        for name in files:
            original = Path(current) / name
            copied = dest / original.relative_to(src)
            if _sha256(original) != _sha256(copied):
                raise OSError(f"migration copy verification failed: {original}")


def _copy_database(src, dest, name):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"migration target already exists: {dest}")
    staged = dest.with_name(dest.name + ".migrating")
    if staged.exists() or staged.is_symlink():
        raise FileExistsError(f"incomplete staged database requires review: {staged}")
    source = sqlite3.connect(src.as_uri() + "?mode=ro", uri=True)
    target = sqlite3.connect(staged)
    try:
        source.backup(target)
        for table, column, old, new in PATH_REWRITES[name]:
            existing = target.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                                      (table,)).fetchone()
            if existing is None:
                continue
            for rowid, value in target.execute(f"SELECT rowid, {column} FROM {table}").fetchall():
                if value and value.startswith(old):
                    target.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?",
                                   (new + value[len(old):], rowid))
        if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"SQLite integrity check failed for {name}")
        target.commit()
    finally:
        target.close()
        source.close()
    os.replace(staged, dest)


def migrate(data_dir, apply=False, services_stopped=False):
    root = Path(data_dir).resolve(strict=True)
    state = root / "state"
    marker = state / ".migration_complete"
    if state.is_symlink() or marker.is_symlink():
        raise ValueError("migration target contains a symlink")
    if marker.exists():
        raise FileExistsError("migration marker already exists; review existing state")
    present = [name for name in DATABASES + DIRECTORIES if (root / name).exists()]
    if not apply:
        return present
    if not services_stopped:
        raise ValueError("--services-stopped is required for --apply")
    state.mkdir(exist_ok=True)
    for name in present:
        _reject_symlinks(root / name)
        if name in DATABASES:
            _copy_database(root / name, state / name, name)
        else:
            _copy_directory(root / name, state / name)
    marker.write_text(json.dumps({"completed_at": datetime.now(timezone.utc).isoformat(),
                                  "copied": present}) + "\n", encoding="utf-8")
    return present


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="host path of voiceguard_vg-data")
    parser.add_argument("--apply", action="store_true", help="copy state into /data/state")
    parser.add_argument("--services-stopped", action="store_true",
                        help="confirm API and worker writes are stopped")
    args = parser.parse_args(argv)
    copied = migrate(args.data_dir, args.apply, args.services_stopped)
    print(("Copied" if args.apply else "Would copy") + ": " + (", ".join(copied) or "nothing"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
