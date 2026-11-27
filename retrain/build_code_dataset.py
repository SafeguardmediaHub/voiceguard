#!/usr/bin/env python3
"""Zip the VoiceGuard code (no weights) for upload to Kaggle as `voiceguard-code`.

    python retrain/build_code_dataset.py [--out voiceguard-code.zip]

Contents = every git-tracked file plus the (possibly uncommitted) retrain/ folder,
read from the WORKING TREE, minus weights and model stores. A
VOICEGUARD_CODE_VERSION.txt inside records the commit and any uncommitted
changes, so a Kaggle run can always be traced back to the exact code.
Re-upload whenever detector.py or retrain/ changes.
"""
import argparse
import os
import subprocess
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE_PREFIXES = ("model_store/", "models/", ".github/", ".superpowers/")
EXCLUDE_SUFFIXES = (".pt", ".pth", ".bin", ".onnx", ".tar.gz", ".zip", ".ipynb_checkpoints")


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def keep(path: str) -> bool:
    if path.startswith(EXCLUDE_PREFIXES) or path.endswith(EXCLUDE_SUFFIXES):
        return False
    if path.startswith("tests/") and not path.startswith("tests/golden_clips/"):
        return False
    return "__pycache__" not in path


def file_list() -> list:
    tracked = _git("ls-files").splitlines()
    extra = _git("ls-files", "--others", "--exclude-standard", "retrain/").splitlines()
    return sorted({p for p in tracked + extra if keep(p) and os.path.isfile(os.path.join(REPO, p))})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(REPO, "voiceguard-code.zip"))
    args = ap.parse_args(argv)
    sha = _git("rev-parse", "--short", "HEAD").strip()
    dirty = _git("status", "--porcelain", "--", "detector.py", "retrain/", "bundle_registry.py",
                 "evaluations.py").strip()
    files = file_list()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(os.path.join(REPO, p), p)
        z.writestr("VOICEGUARD_CODE_VERSION.txt",
                   f"commit: {sha}\nuncommitted changes to pipeline code:\n{dirty or '(none)'}\n")
    mb = os.path.getsize(args.out) / 1e6
    print(f"Wrote {args.out}  ({len(files)} files, {mb:.1f} MB, commit {sha}{' + local changes' if dirty else ''})")
    print("Upload it to Kaggle: Datasets -> New Dataset -> drop the zip -> name it 'voiceguard-code' "
          "(or 'New Version' on the existing one).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
