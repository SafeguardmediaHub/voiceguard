"""Score held-out rows through detector.detect() with a forced bundle.

    python -m retrain.heldout_worker --bundle DIR --work DIR --rows rows.json --out out.json

Runs in its own process because detector.py loads one bundle at import time.
"""
import argparse
import json
import os
import shutil
import tempfile


def score_rows(det, rows: list, sample_outcome, scratch_dir: str = None) -> list:
    """detector.detect writes <input>_converted.wav beside its input, and Kaggle
    inputs are read-only, so each clip is scored from a writable scratch copy."""
    scratch_dir = scratch_dir or tempfile.mkdtemp(prefix="vg_heldout_")
    os.makedirs(scratch_dir, exist_ok=True)
    out = []
    for i, r in enumerate(rows):
        copy = os.path.join(scratch_dir, f"{i}_{os.path.basename(r['path'])}")
        shutil.copyfile(r["path"], copy)
        try:
            res = det.detect(copy, audit=False)
        finally:
            for p in (copy, copy + "_converted.wav"):
                try:
                    os.unlink(p)
                except OSError:
                    pass
        outcome = sample_outcome(r["label"], "done", res)
        out.append({"path": r["path"], "label": r["label"], "source": r.get("source"),
                    "score": float(res["score"]), "verdict": res.get("verdict"),
                    "caught": outcome.get("predicted_label") == 1})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ("--bundle", "--work", "--rows", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv)
    from retrain.vg_score import import_detector_with_bundle
    det = import_detector_with_bundle(args.bundle, args.work)
    from evaluations import sample_outcome
    with open(args.rows) as f:
        rows = json.load(f)
    with open(args.out, "w") as f:
        json.dump(score_rows(det, rows, sample_outcome, os.path.join(args.work, "scratch")), f)


if __name__ == "__main__":
    main()
