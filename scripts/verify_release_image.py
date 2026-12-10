"""Fail a release image build if local state or private artifacts entered /app.

Run after the final COPY in Dockerfile. This checks the actual image filesystem,
which is stronger than interpreting .dockerignore rules in a source-tree test.
It reports paths only, never file contents.
"""

import json
import sys
from pathlib import Path

# Docker invokes this file by path. In that mode Python puts /app/scripts,
# rather than /app, on sys.path, so the bundle verifier must add the app root.
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


FORBIDDEN_TOP_LEVEL = {
    ".git", ".aws", ".ssh", "audit", "auth_keys.json", "jobs_input",
    "governance", "output", "stress_set", "eval_out", "exports",
    "yt_audio", "yt_chunks", "DEEP-VOICE - Fake", "chunks_real",
    "chunks", "voice_guard 0ffline", "data", "models", "mlruns",
    "adapted_checkpoints", "held_out", "new_samples", "archive",
}
FORBIDDEN_FILE_SUFFIXES = (
    ".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3",
    ".pem", ".key", ".p12", ".pfx", ".bak", ".backup", ".dump",
    ".tar.gz", ".zip", ".rar", ".docx", ".ipynb", ".log",
)
REQUIRED_FILES = (
    "api.py", "worker.py", "detector.py", "requirements.txt",
    "model_store/ACTIVE.json", "model_store/registry.jsonl",
    "model_store/APPROVED.json",
    "tests/probe_clips/manifest.json",
)


def problems(root):
    root = Path(root)
    issues = []
    for name in sorted(FORBIDDEN_TOP_LEVEL):
        if (root / name).exists():
            issues.append(f"forbidden path: {name}")
    for name in REQUIRED_FILES:
        if not (root / name).is_file():
            issues.append(f"missing required file: {name}")

    for path in root.rglob("*"):
        if path.is_symlink():
            issues.append(f"unexpected symlink: {path.relative_to(root).as_posix()}")
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        name = path.name.lower()
        if name.startswith(".env") and name != ".env.example":
            issues.append(f"environment file: {rel}")
        elif name.endswith(FORBIDDEN_FILE_SUFFIXES):
            issues.append(f"private or build artifact: {rel}")
        elif name in {"id_rsa", "id_ed25519", "credentials", "auth_keys.json"}:
            issues.append(f"credential-like file: {rel}")

    active = root / "model_store" / "ACTIVE.json"
    if active.is_file():
        try:
            entries = json.loads(active.read_text(encoding="utf-8"))
            version = entries[-1]["version"]
            if (not isinstance(version, str) or not version
                    or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
                           for c in version)
                    or not (root / "model_store" / version).is_dir()):
                issues.append("active model bundle directory is missing or invalid")
            else:
                try:
                    from bundle_registry import verify_approved_bundle
                    verify_approved_bundle(root / "model_store" / version,
                                           root / "model_store")
                except Exception:
                    issues.append("active model bundle lacks source approval or failed integrity")
        except (ValueError, TypeError, KeyError, IndexError):
            issues.append("active model pointer is invalid")
    return issues


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/app")
    found = problems(root)
    if found:
        for issue in found:
            print(issue, file=sys.stderr)
        return 1
    print("Release image filesystem check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
