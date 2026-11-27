"""vg_retrain — pure logic for the Kaggle retrain pipeline.

Spec: docs/superpowers/specs/2026-11-26-kaggle-retrain-pipeline-design.md

Everything here is torch-free so it runs in the fast CI tier: input discovery,
export validation, data assembly, the gate, bundle assembly, the report and
stage state. Torch work lives in retrain/vg_score.py.
"""
import dataclasses
import os
from dataclasses import dataclass, field

BUNDLE_FILES = ("aasist.pt", "wav2vec.pt", "rawnet.pt", "xgb.json",
                "cal.json", "thresholds.json", "lcnn.pt")

GATE_DEFAULTS = {
    "eer_pp": 1.0,         # old-test gate-half EER may rise at most this many pp
    "src_catch_pp": 5.0,   # any old fake source's catch rate may drop at most this
    "src_fp_pp": 5.0,      # any old real source's FP rate may rise at most this
    "heldout_fp_pp": 5.0,  # held-out real FP rate may rise at most this
    "min_spread": 0.05,    # Wav2Vec2 collapse floor (scripts/submodel_health.py)
}

_SEARCH_DEPTH = 4


class PreflightError(Exception):
    """A problem the operator must fix. The message says how, in plain English."""


@dataclass
class Config:
    export_name: str | None = None
    version: str | None = None
    input_root: str = "/kaggle/input"
    work_dir: str = "/kaggle/working"
    dry_run: bool = False
    force_restart: bool = False
    replay_ratio: int = 4
    lr: float = 5e-5
    max_epochs: int = 10
    gate: dict = field(default_factory=lambda: dict(GATE_DEFAULTS))
    train_models: tuple = ("wav2vec",)      # any of TRAINABLE; set by TRAIN in the notebook
    aasist_lr: float = 1e-5
    aasist_max_epochs: int = 8

    def non_defaults(self) -> dict:
        """Settings the operator changed from the defaults (shown in the report)."""
        default = Config()
        out = {}
        for f in dataclasses.fields(self):
            if f.name in ("input_root", "work_dir"):
                continue
            mine, theirs = getattr(self, f.name), getattr(default, f.name)
            if f.name == "gate":
                changed = {k: v for k, v in mine.items() if theirs.get(k) != v}
                if changed:
                    out["gate"] = changed
            elif mine != theirs:
                out[f.name] = mine
        return out


TRAINABLE = ("wav2vec", "aasist")
MEMBER_FILE = {"wav2vec": "wav2vec.pt", "aasist": "aasist.pt"}


def validate_train_models(cfg: Config) -> tuple:
    models = tuple(cfg.train_models or ())
    if not models or len(set(models)) != len(models) or not set(models) <= set(TRAINABLE):
        raise PreflightError(f"TRAIN must be a list from {list(TRAINABLE)} with each name at most once, "
                             f"for example TRAIN = [\"wav2vec\"] (got {list(models)}).")
    return models


@dataclass
class Inputs:
    export_dir: str
    bundle_dir: str
    v8_dir: str


def remap_path(path: str, input_root: str) -> tuple:
    """Resolve a manifest path recorded as /kaggle/input/datasets/<owner>/<slug>/...

    Kaggle mounts a dataset either at that path or at /kaggle/input/<slug>/...
    Returns (existing_path, rule) or (None, "missing")."""
    norm = path.replace("\\", "/")
    prefix = "/kaggle/input/"
    rel = norm[len(prefix):] if norm.startswith(prefix) else norm.lstrip("/")
    candidate = os.path.join(input_root, *rel.split("/"))
    if os.path.isfile(candidate):
        return candidate, "as-is"
    parts = rel.split("/")
    if len(parts) > 3 and parts[0] == "datasets":
        candidate = os.path.join(input_root, *parts[2:])
        if os.path.isfile(candidate):
            return candidate, "strip-owner"
    return None, "missing"


def _walk_dirs(root, depth=_SEARCH_DEPTH):
    """Yield (dirpath, filenames) up to `depth` levels below root."""
    root = os.path.abspath(root)
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.count(os.sep) - base_depth >= depth:
            dirnames[:] = []
        dirnames.sort()
        yield dirpath, set(filenames)


def find_inputs(cfg: Config) -> Inputs:
    if not os.path.isdir(cfg.input_root):
        raise PreflightError(f"No Kaggle inputs folder at {cfg.input_root}. "
                             "Attach the datasets with 'Add Input' in the notebook sidebar.")
    exports, bundles, v8s, broken_bundles = [], [], [], []
    for d, files in _walk_dirs(cfg.input_root):
        if "dataset_revision.json" in files:
            exports.append(d)
        if "bundle.json" in files:
            missing = [n for n in BUNDLE_FILES if n not in files]
            (broken_bundles.append((d, missing)) if missing else bundles.append(d))
        if {"train_v8_fresh.json", "val_v8_fresh.json"} <= files:
            v8s.append(d)

    if cfg.export_name:
        exports = [d for d in exports if cfg.export_name in d]
    if not exports:
        raise PreflightError(
            "Add the dashboard export: download the dataset zip from the dashboard "
            "(Datasets -> Download), upload it to Kaggle as a dataset, and attach it."
            + (f" (No export matched EXPORT_NAME={cfg.export_name!r}.)" if cfg.export_name else ""))
    if len(exports) > 1:
        names = ", ".join(os.path.relpath(d, cfg.input_root) for d in exports)
        raise PreflightError(f"Several dashboard exports are attached ({names}). "
                             "Set EXPORT_NAME in the config cell to the one to train on.")

    if not bundles:
        if broken_bundles:
            d, missing = broken_bundles[0]
            raise PreflightError(f"The production bundle at {d} is missing {', '.join(missing)}. "
                                 "Re-upload the whole model_store/<version>/ folder.")
        raise PreflightError("Attach the production bundle: upload model_store/<active version>/ "
                             "(7 model files + bundle.json) as a Kaggle dataset.")
    if len(bundles) > 1:
        raise PreflightError("More than one model bundle is attached "
                             f"({', '.join(bundles)}). Attach only the current production bundle.")
    if not v8s:
        raise PreflightError("Attach the 'voiceguard-v8-artefacts' dataset "
                             "(it holds train_v8_fresh.json and val_v8_fresh.json).")
    return Inputs(export_dir=exports[0], bundle_dir=bundles[0], v8_dir=v8s[0])


# ══════════════════════════════════════════════════════════════════════════
#  Dashboard export (api.py evaluation_dataset_archive)
# ══════════════════════════════════════════════════════════════════════════
import hashlib as _hashlib
import json as _json

EXPORT_SPLITS = ("train", "validation", "heldout")
MIN_TRAIN = 10


def sha256_file(path, chunk=1 << 20):
    h = _hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_export(export_dir: str) -> dict:
    """Parse and verify a dataset-revision export. Every problem is collected and
    reported together so the operator fixes them in one pass."""
    rev_path = os.path.join(export_dir, "dataset_revision.json")
    with open(rev_path, encoding="utf-8") as f:
        revision = _json.load(f)
    out, problems = {"revision": revision}, []
    for split in EXPORT_SPLITS:
        mpath = os.path.join(export_dir, f"{split}.json")
        if not os.path.isfile(mpath):
            problems.append(f"{split}.json is missing from the export")
            out[split] = []
            continue
        with open(mpath, encoding="utf-8") as f:
            raw = _json.load(f)
        rows = []
        for r in raw:
            sid = r.get("sample_id", "?")
            if not r.get("path"):
                problems.append(f"{split}: sample {sid} has no audio file in the export "
                                "(its stored file was missing on the server)")
                continue
            path = os.path.join(export_dir, *r["path"].split("/"))
            name = os.path.basename(r["path"])
            if r.get("label") not in (0, 1):
                problems.append(f"{split}: {name} has label {r.get('label')!r} (must be 0=real or 1=fake)")
                continue
            if not os.path.isfile(path):
                problems.append(f"{split}: {name} is listed but not in the upload")
                continue
            if sha256_file(path) != r.get("sha256"):
                problems.append(f"{split}: {name} does not match its checksum (corrupted upload?)")
                continue
            rows.append({"path": path, "label": int(r["label"]), "source": r.get("source", "unknown"),
                         "sha256": r["sha256"], "split": split, "sample_id": sid})
        out[split] = rows
    if problems:
        raise PreflightError("The dashboard export has problems:\n  - " + "\n  - ".join(problems)
                             + "\nRe-export the dataset from the dashboard and re-upload it.")
    if len(out["train"]) < MIN_TRAIN:
        raise PreflightError(f"The export has only {len(out['train'])} training clips; at least "
                             f"{MIN_TRAIN} are needed. Approve more clips for training on the dashboard.")
    return out


import re as _re

_FAMILY_RE = _re.compile(r"fam-[0-9a-f]{8}")


def family_of(row: dict) -> str:
    """The stress-set family token (scripts/make_stress_set.py puts fam-<8 hex> in
    every variant's filename), else the same token computed from the clip's own
    sha256 — so a clean original and its channel variants are one family."""
    m = _FAMILY_RE.search(os.path.basename(row["path"]))
    return m.group(0) if m else "fam-" + str(row["sha256"])[:8]


def auto_holdout(export: dict, min_heldout: int = 10, frac: float = 0.2) -> tuple:
    """Keep variant families whole, then, if the operator held out fewer than
    `min_heldout` clips, move ~`frac` of the training FAMILIES (stratified by base
    source and label, deterministic) into heldout so every run can show whether
    the model improved. Versions of one original never straddle the split."""
    out, moved = dict(export), []
    to_held = lambda r: dict(r, split="heldout")      # noqa: E731

    def pull(rows, fams):
        keep, take = [], []
        for r in rows:
            (take if family_of(r) in fams else keep).append(r)
        return keep, take

    # 1. A clip held out by hand drags its family's other versions with it.
    held_fams = {family_of(r) for r in export["heldout"]}
    train, t_take = pull(export["train"], held_fams)
    val, v_take = pull(export["validation"], held_fams)
    moved += [to_held(r) for r in t_take + v_take]
    heldout = list(export["heldout"]) + moved

    # 2. Too few held out: pick whole families from training.
    if len(heldout) < min_heldout:
        fams = {}
        for r in train:
            fams.setdefault(family_of(r), []).append(r)
        strata = {}
        for f, rs in fams.items():
            strata.setdefault((rs[0]["source"].split("__")[0], rs[0]["label"]), []).append(f)
        pick = set()
        for key in sorted(strata):
            fl = sorted(strata[key])
            pick.update(fl[:max(1 if len(fl) >= 3 else 0, round(frac * len(fl)))])
        train, t_take = pull(train, pick)
        val, v_take = pull(val, pick)
        newly = [to_held(r) for r in t_take + v_take]
        moved += newly
        heldout += newly
    if len(train) < MIN_TRAIN:
        dragged = len(t_take) if len(export["heldout"]) >= min_heldout else len(moved)
        raise PreflightError(
            f"Only {len(train)} training clips are left after keeping each clip family together "
            f"({dragged} clip(s) were moved to held-out because another version of the same original "
            f"is held out). At least {MIN_TRAIN} are needed. On the dashboard, mark whole families "
            "(all versions of an original) as either training or holdout only, then re-export.")
    out["train"], out["validation"], out["heldout"] = train, val, heldout
    if not any(r["label"] == 1 for r in out["heldout"]):
        raise PreflightError("There are no fake clips available for the held-out check, so the "
                             "notebook cannot show the new model catches more fakes. Add fake "
                             "clips to the dataset (or mark some 'holdout only') and re-export.")
    return out, moved


# ══════════════════════════════════════════════════════════════════════════
#  Original (v8) training data: replay set + old test set
# ══════════════════════════════════════════════════════════════════════════
from collections import Counter as _Counter

MIN_RESOLVED = 0.90


def _dataset_prefix(path):
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[:6])          # /kaggle/input/datasets/<owner>/<slug>


def load_v8(v8_dir: str, input_root: str) -> tuple:
    """Load train_v8_fresh.json / val_v8_fresh.json, resolving each path on this
    Kaggle mount. Missing files are skipped and counted; fewer than 90% resolved
    in either manifest is a stop (a whole replay dataset is probably not attached)."""
    stats = {"resolved": 0, "missing": 0, "rules": _Counter(), "missing_datasets": _Counter()}
    result = []
    for name in ("train_v8_fresh.json", "val_v8_fresh.json"):
        with open(os.path.join(v8_dir, name), encoding="utf-8") as f:
            raw = _json.load(f)
        rows, missing = [], _Counter()
        for r in raw:
            path, rule = remap_path(r["path"], input_root)
            stats["rules"][rule] += 1
            if path is None:
                missing[_dataset_prefix(r["path"])] += 1
                continue
            rows.append({"path": path, "label": int(r["label"]), "source": r.get("source", "unknown"),
                         "sha256": None, "split": "replay"})
        stats["resolved"] += len(rows)
        stats["missing"] += sum(missing.values())
        stats["missing_datasets"].update(missing)
        if raw and len(rows) / len(raw) < MIN_RESOLVED:
            top = ", ".join(f"{p} ({n} files)" for p, n in missing.most_common(3))
            raise PreflightError(f"Only {len(rows)} of {len(raw)} files in {name} were found. "
                                 f"Attach the missing Kaggle dataset(s): {top}.")
        result.append(rows)
    stats["rules"].pop("missing", None)
    return result[0], result[1], stats


def _path_hash(path):
    return int(_hashlib.sha256(path.replace("\\", "/").encode()).hexdigest(), 16)


def split_old_test(val_rows: list) -> tuple:
    """Deterministic halves: calibration (tunes the candidate) vs gate (judges it)."""
    cal, gate = [], []
    for r in val_rows:
        h = _path_hash(os.path.basename(r["path"]) + "|" + r["source"])
        (cal if h % 2 == 0 else gate).append(dict(r, split="old_cal" if h % 2 == 0 else "old_gate"))
    return cal, gate


def dedupe(new_rows: list, other_rows: list, sha_fn=None) -> list:
    """Drop rows from `other_rows` whose audio is byte-identical to a new clip, so no
    clip is both trained on and judged."""
    sha_fn = sha_fn or sha256_file
    new = {r["sha256"] for r in new_rows}
    fams = {family_of(r) for r in new_rows}       # channel variants of a v8 clip count too
    kept = []
    for r in other_rows:
        sha = sha_fn(r["path"])
        if sha not in new and "fam-" + sha[:8] not in fams:
            kept.append(r)
    return kept


def sample_replay(v8_train: list, n_new: int, ratio: int, seed: int = 42) -> list:
    """Stratified-by-source replay sample of size min(ratio * n_new, len(v8_train))."""
    n = min(ratio * n_new, len(v8_train))
    by_src = {}
    for r in v8_train:
        by_src.setdefault(r["source"], []).append(r)
    total = len(v8_train)
    quota = {s: n * len(g) / total for s, g in by_src.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    if n >= len(by_src):
        for s in alloc:
            alloc[s] = max(alloc[s], 1)
    # largest-remainder top-up (or trim) to hit n exactly, deterministic order
    order = sorted(by_src, key=lambda s: (-(quota[s] - int(quota[s])), s))
    i = 0
    while sum(alloc.values()) < n:
        s = order[i % len(order)]
        if alloc[s] < len(by_src[s]):
            alloc[s] += 1
        i += 1
    for s in sorted(by_src, key=lambda s: (-alloc[s], s)):
        while sum(alloc.values()) > n and alloc[s] > 1:
            alloc[s] -= 1
    out = []
    for s in sorted(by_src):
        g = sorted(by_src[s], key=lambda r: _path_hash(f"{seed}|{r['path']}"))
        out.extend(dict(r, split="replay") for r in g[:alloc[s]])
    return out


def prefix_new(rows: list) -> list:
    """Tag export clips so the report can break them out from the v8 sources."""
    return [dict(r, source=r["source"] if r["source"].startswith("new_") else "new_" + r["source"])
            for r in rows]


# ══════════════════════════════════════════════════════════════════════════
#  Stage state — survive Kaggle restarts
# ══════════════════════════════════════════════════════════════════════════
import shutil as _shutil


class StageState:
    """One marker file per finished stage: state/<name>.done = {"fp", "outputs"}.
    A stage is skipped only when its input fingerprint is unchanged."""

    def __init__(self, state_dir: str, force_restart: bool = False):
        self.state_dir = state_dir
        if force_restart and os.path.isdir(state_dir):
            _shutil.rmtree(state_dir)
        os.makedirs(state_dir, exist_ok=True)

    @staticmethod
    def fingerprint(*objs) -> str:
        return _hashlib.sha256(_json.dumps(objs, sort_keys=True, default=str).encode()).hexdigest()

    def _marker(self, name):
        return os.path.join(self.state_dir, f"{name}.done")

    def _read(self, name):
        try:
            with open(self._marker(name), encoding="utf-8") as f:
                return _json.load(f)
        except (OSError, ValueError):
            return None

    def is_done(self, name: str, fp: str) -> bool:
        m = self._read(name)
        return bool(m) and m.get("fp") == fp

    def mark_done(self, name: str, fp: str, outputs: dict) -> None:
        tmp = self._marker(name) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            _json.dump({"fp": fp, "outputs": outputs}, f, default=str)
        os.replace(tmp, self._marker(name))

    def outputs(self, name: str) -> dict:
        m = self._read(name)
        return (m or {}).get("outputs", {})


# ══════════════════════════════════════════════════════════════════════════
#  Metrics and the gate
# ══════════════════════════════════════════════════════════════════════════
import numpy as _np


def compute_eer(scores, labels) -> float:
    """Equal error rate in percent. None when only one class is present."""
    labels = list(labels)
    if len(set(labels)) < 2:
        return None
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, list(scores), pos_label=1)
    fnr = 1 - tpr
    i = int(_np.nanargmin(_np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2 * 100)


def per_source_rates(rows: list, threshold: float) -> dict:
    out = {}
    for src in sorted({r["source"] for r in rows}):
        g = [r for r in rows if r["source"] == src]
        flagged = sum(r["score"] >= threshold for r in g)
        if all(r["label"] == 1 for r in g):
            out[src] = {"kind": "fake", "n": len(g), "catch": 100.0 * flagged / len(g)}
        else:
            reals = [r for r in g if r["label"] == 0]
            out[src] = {"kind": "real", "n": len(reals),
                        "fp": 100.0 * sum(r["score"] >= threshold for r in reals) / len(reals)}
    return out


def heldout_counts(rows: list) -> dict:
    fakes = [r for r in rows if r["label"] == 1]
    reals = [r for r in rows if r["label"] == 0]
    return {"fake_n": len(fakes), "fake_caught": sum(bool(r["caught"]) for r in fakes),
            "real_n": len(reals), "real_fp": sum(bool(r["caught"]) for r in reals),
            "eer": compute_eer([r["score"] for r in rows], [r["label"] for r in rows])}


@dataclass
class GateResult:
    passed: bool
    improved: bool
    checks: list
    decision: str           # "ship" | "reject" | "no_improvement"

    def as_dict(self):
        return dataclasses.asdict(self)


def _pct(n, d):
    return 100.0 * n / d if d else 0.0


def evaluate_gate(base: dict, cand: dict, cfg: Config) -> GateResult:
    g = {**GATE_DEFAULTS, **(cfg.gate or {})}
    checks = []

    def add(name, value, limit, ok, detail=""):
        checks.append({"name": name, "value": value, "limit": limit, "ok": bool(ok), "detail": detail})

    def eer(rows):
        return compute_eer([r["score"] for r in rows], [r["label"] for r in rows])

    b_eer, c_eer = eer(base["old_gate"]), eer(cand["old_gate"])
    if b_eer is not None and c_eer is not None:
        add("old_gate_eer", round(c_eer, 3), round(b_eer + g["eer_pp"], 3), c_eer <= b_eer + g["eer_pp"],
            f"base {b_eer:.2f}% -> candidate {c_eer:.2f}%")

    b_src = per_source_rates(base["old_gate"], base["to_review"])
    c_src = per_source_rates(cand["old_gate"], cand["to_review"])
    for src, b in b_src.items():
        c = c_src.get(src)
        if c is None:
            continue
        if b["kind"] == "fake":
            add(f"source:{src}", round(c["catch"], 2), round(b["catch"] - g["src_catch_pp"], 2),
                c["catch"] >= b["catch"] - g["src_catch_pp"], f"fake catch {b['catch']:.1f}% -> {c['catch']:.1f}%")
        else:
            add(f"source:{src}", round(c["fp"], 2), round(b["fp"] + g["src_fp_pp"], 2),
                c["fp"] <= b["fp"] + g["src_fp_pp"], f"real false positives {b['fp']:.1f}% -> {c['fp']:.1f}%")

    bh, ch = heldout_counts(base["heldout"]), heldout_counts(cand["heldout"])
    add("heldout_fake_catch", ch["fake_caught"], bh["fake_caught"], ch["fake_caught"] >= bh["fake_caught"],
        f"held-out fakes caught {bh['fake_caught']}/{bh['fake_n']} -> {ch['fake_caught']}/{ch['fake_n']}")
    if bh["real_n"]:
        b_fp, c_fp = _pct(bh["real_fp"], bh["real_n"]), _pct(ch["real_fp"], ch["real_n"])
        add("heldout_real_fp", round(c_fp, 2), round(b_fp + g["heldout_fp_pp"], 2), c_fp <= b_fp + g["heldout_fp_pp"],
            f"held-out real false positives {bh['real_fp']}/{bh['real_n']} -> {ch['real_fp']}/{ch['real_n']}")

    spread = float(_np.std(cand["w2v_gate_scores"])) if len(cand["w2v_gate_scores"]) else 0.0
    add("w2v_spread", round(spread, 4), g["min_spread"], spread >= g["min_spread"],
        "Wav2Vec2 output spread (collapse check, as scripts/submodel_health.py)")
    if "aasist_gate_scores" in cand:          # only when AASIST was retrained this run
        a = cand["aasist_gate_scores"]
        a_spread = float(_np.std(a)) if len(a) else 0.0
        add("aasist_spread", round(a_spread, 4), g["min_spread"], a_spread >= g["min_spread"],
            "AASIST output spread (the check that would have caught the V9 collapse)")

    passed = all(c["ok"] for c in checks)
    improved = ch["fake_caught"] > bh["fake_caught"] or (
        bh["eer"] is not None and ch["eer"] is not None and ch["eer"] < bh["eer"])
    decision = "reject" if not passed else ("ship" if improved else "no_improvement")
    return GateResult(passed=passed, improved=improved, checks=checks, decision=decision)


# ══════════════════════════════════════════════════════════════════════════
#  Bundle assembly and report
# ══════════════════════════════════════════════════════════════════════════
import zipfile as _zipfile
from datetime import datetime as _dt, timezone as _tz

FUSION_FILES = ("xgb.json", "cal.json")
NEW_FILES = ("wav2vec.pt", "xgb.json", "cal.json")      # the default (Wav2Vec2-only) run


def make_version(base_version: str, revision_id: str, override) -> str:
    rid = str(revision_id)
    rid = rid[3:] if rid.startswith("ds_") else rid          # evaluations.py: "ds_" + 16 hex
    v = override or f"{base_version}-r{rid[:8]}"
    if v == base_version:
        raise PreflightError(f"VERSION={v!r} is the current production version; choose a new name.")
    return v


def assemble_bundle(base_dir: str, new_files: dict, out_root: str, version: str, meta_extra: dict) -> str:
    """Build <out_root>/<version>/ (7 files + bundle.json via bundle_registry's own
    writer) and <out_root>/<version>.zip. Returns the bundle dir."""
    import bundle_registry
    members = set(new_files) - set(FUSION_FILES)
    if not set(FUSION_FILES) <= set(new_files) or not members or not members <= set(MEMBER_FILE.values()):
        raise ValueError(f"new_files must be {list(FUSION_FILES)} plus at least one of "
                         f"{sorted(MEMBER_FILE.values())}, got {sorted(new_files)}")
    with open(os.path.join(base_dir, "bundle.json"), encoding="utf-8") as f:
        base_meta = _json.load(f)
    out = os.path.join(out_root, version)
    if os.path.isdir(out):
        _shutil.rmtree(out)
    os.makedirs(out)
    for n in sorted(set(BUNDLE_FILES) - set(new_files)):     # untouched members, byte-for-byte
        _shutil.copyfile(os.path.join(base_dir, n), os.path.join(out, n))
    for n, src in new_files.items():
        _shutil.copyfile(src, os.path.join(out, n))
    meta = {k: v for k, v in base_meta.items() if k not in ("files", "created_at")}
    meta.update(meta_extra)
    meta["version"] = version
    meta["parent_version"] = base_meta["version"]
    meta["created_at"] = _dt.now(_tz.utc).isoformat()
    bundle_registry.write_manifest(out, meta)
    _zip_bundle(out, os.path.join(out_root, f"{version}.zip"), version)
    return out


def _zip_bundle(bundle_dir, zip_path, version):
    with _zipfile.ZipFile(zip_path, "w", _zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for n in sorted(BUNDLE_FILES) + ["bundle.json"]:
            z.write(os.path.join(bundle_dir, n), f"{version}/{n}")


def finalize_bundle(bundle_dir: str, decision: str, cfg: Config, gate: dict) -> None:
    """Record how the bundle was produced in its bundle.json (hashes rewritten by
    bundle_registry's own writer; the 7 model files are untouched)."""
    import bundle_registry
    meta = {k: v for k, v in _load_json(os.path.join(bundle_dir, "bundle.json")).items() if k != "files"}
    overrides = cfg.non_defaults()
    failed = [c["name"] for c in gate.get("checks", []) if not c["ok"]]
    meta["retrain"] = {"decision": decision, "models": list(cfg.train_models),
                       "gate_overrides": overrides, "failed_checks": failed}
    meta["notes"] = (meta.get("notes", "") + f" Gate: {decision}; "
                     + (f"NON-DEFAULT settings {_json.dumps(overrides)}." if overrides else "default gate settings."))
    bundle_registry.write_manifest(bundle_dir, meta)


_DECISION_TEXT = {
    "ship": "SHIP: the candidate passed every check and improved on the held-out clips.",
    "reject": "REJECTED: the candidate failed at least one check. Keep the current model.",
    "no_improvement": "NO IMPROVEMENT: the candidate is not worse, but not better on the held-out "
                      "clips either. Keep the current model.",
}


def write_report(path_md: str, path_json: str, report: dict) -> None:
    decision = report["decision"]
    version = report.get("version", "<version>")
    if decision == "ship":
        report["next_commands"] = [
            f"python bundle_registry.py register model_store/{version}",
            f'python bundle_registry.py promote {version} --actor "firstname.lastname" --reason "..."',
        ]
    else:
        report.pop("next_commands", None)
    os.makedirs(os.path.dirname(os.path.abspath(path_json)), exist_ok=True)
    with open(path_json, "w", encoding="utf-8") as f:
        _json.dump(report, f, indent=2, default=str)

    L = [f"# VoiceGuard retrain report: {version}", "", f"**{_DECISION_TEXT.get(decision, decision)}**", ""]
    checks = (report.get("gate") or {}).get("checks", [])
    if checks:
        L += ["## Gate", "", "| Check | Result | Limit | Detail |", "|---|---|---|---|"]
        L += [f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} ({c['value']}) | {c['limit']} | {c.get('detail', '')} |"
              for c in checks]
        L.append("")
    if report.get("non_default_config"):
        L += ["## Non-default settings", "", "```", _json.dumps(report["non_default_config"], indent=2), "```", ""]
    for title, key in (("Counts", "counts"), ("Inputs", "inputs"), ("Path remapping", "remap"),
                       ("Base vs candidate", "base_vs_cand")):
        if report.get(key):
            L += [f"## {title}", "", "```", _json.dumps(report[key], indent=2, default=str), "```", ""]
    if report.get("moved_to_heldout"):
        L += ["## Clips set aside automatically for the held-out check", ""]
        L += [f"- {r}" for r in report["moved_to_heldout"]] + [""]
    if report.get("skipped"):
        L += [f"## Skipped files ({len(report['skipped'])})", ""]
        L += [f"- {s}" for s in report["skipped"][:50]] + [""]
    if report.get("models"):
        L += [f"Models retrained this run: **{', '.join(report['models'])}** "
              "(everything else copied unchanged from production).", ""]
    for key, title in (("history", "Training: Wav2Vec2 head"), ("history_aasist", "Training: AASIST")):
        if report.get(key):
            L += [f"## {title}", "", "| epoch | train loss | val EER % |", "|---|---|---|"]
            L += [f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_eer']:.2f} |" for h in report[key]] + [""]
    if decision == "ship":
        L += ["## Next steps", "",
              f"1. Download `{version}.zip` from the notebook output and unzip it into `model_store/`.",
              "2. Run:", "", "```"] + report["next_commands"] + ["```", ""]
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ══════════════════════════════════════════════════════════════════════════
#  Pipeline
# ══════════════════════════════════════════════════════════════════════════
DRY_RUN_CAP = 50


def _log(msg):
    print(f"[voiceguard-retrain] {msg}", flush=True)


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        _json.dump(obj, f, default=str)


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return _json.load(f)


def _chunk_pairs(rows, feats):
    """Flatten to (chunk_features, label) pairs."""
    out = []
    for r in rows:
        for f in feats.get(r["path"], []):
            out.append((f, r["label"]))
    return out


def run_pipeline(cfg: Config, scorer=None, code_root: str = None) -> dict:
    """Preflight -> assemble -> extract -> finetune -> fusion -> gate -> package.
    Always writes <work_dir>/out/report.md|json. Returns the report dict."""
    if scorer is None:
        from retrain.vg_score import VgScorer
        scorer = VgScorer(code_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), cfg.work_dir)
    work, out_dir = cfg.work_dir, os.path.join(cfg.work_dir, "out")
    if cfg.force_restart and os.path.isdir(work):
        for n in os.listdir(work):
            if n.startswith("run_") or n == "out":
                _shutil.rmtree(os.path.join(work, n), ignore_errors=True)
    st = StageState(os.path.join(work, "state"), force_restart=cfg.force_restart)

    # ── preflight (cheap checks always run; detector import is cached) ──
    _log("preflight: locating inputs")
    inputs = find_inputs(cfg)
    export = load_export(inputs.export_dir)
    export, moved = auto_holdout(export)
    base_meta = _load_json(os.path.join(inputs.bundle_dir, "bundle.json"))
    rev_id = export["revision"].get("revision_id", "unknown")
    version = make_version(base_meta["version"], rev_id, cfg.version) + ("-dryrun" if cfg.dry_run else "")
    models = validate_train_models(cfg)
    if not cfg.dry_run and not scorer.has_gpu():
        raise PreflightError("No GPU. In the notebook sidebar open Settings -> Accelerator and choose "
                             "GPU T4 x2 (or GPU T4), then Run All again.")
    v8_train, v8_val, v8_stats = load_v8(inputs.v8_dir, cfg.input_root)
    fp = st.fingerprint(rev_id, sha256_file(os.path.join(inputs.bundle_dir, "bundle.json")),
                        cfg.non_defaults(), cfg.dry_run, version)
    # Every artefact of this run lives in a folder named by its input fingerprint, so
    # a different bundle/export/setting can never reuse stale features or stores.
    run = os.path.join(work, f"run_{fp[:12]}")
    os.makedirs(run, exist_ok=True)
    scorer.bind(inputs, run)
    if not st.is_done("preflight", fp):
        _log("preflight: decoding every export clip")
        bad = scorer.check_decodes(export["train"] + export["validation"] + export["heldout"])
        if bad:
            raise PreflightError("These dashboard clips cannot be decoded as audio:\n  - " + "\n  - ".join(bad)
                                 + "\nRemove or re-upload them on the dashboard, then re-export.")
        _log("preflight: loading detector.py with the production bundle")
        scorer.preflight(inputs)
        st.mark_done("preflight", fp, {})

    # ── assemble ──
    rows_path = os.path.join(run, "rows.json")
    if not st.is_done("assemble", fp):
        _log("assemble: training set + old test set")
        new_train, new_val = prefix_new(export["train"]), prefix_new(export["validation"])
        heldout = prefix_new(export["heldout"])
        all_new = export["train"] + export["validation"] + export["heldout"]
        old_cal, old_gate = split_old_test(dedupe(all_new, v8_val))
        replay = sample_replay(dedupe(all_new, v8_train), n_new=len(new_train), ratio=cfg.replay_ratio)
        if cfg.dry_run:
            replay, old_cal, old_gate = replay[:DRY_RUN_CAP], old_cal[:DRY_RUN_CAP], old_gate[:DRY_RUN_CAP]
        _save_json(rows_path, {"new_train": new_train, "new_val": new_val, "heldout": heldout,
                               "replay": replay, "old_cal": old_cal, "old_gate": old_gate})
        st.mark_done("assemble", fp, {"rows": rows_path})
    R = _load_json(rows_path)
    counts = {k: len(v) for k, v in R.items()}

    # ── extract (resumable inside the scorer too) ──
    skipped_path = os.path.join(run, "skipped.json")
    feat_rows = R["replay"] + R["new_train"] + R["new_val"] + R["old_cal"] + R["old_gate"]
    cache = os.path.join(run, "features.npz")
    skipped = _load_json(skipped_path) if os.path.isfile(skipped_path) else []
    if st.is_done("extract", fp):
        feats = None      # loaded lazily below only if a later stage needs them
    else:
        _log(f"extract: features for {len(feat_rows)} clips")
        skipped = []
        feats = scorer.extract(feat_rows, cache, skipped)
        _save_json(skipped_path, skipped)
        n_old = len(R["replay"]) + len(R["old_cal"]) + len(R["old_gate"])
        if n_old and len(skipped) > (1 - MIN_RESOLVED) * n_old:
            raise PreflightError(f"{len(skipped)} of {n_old} original training/test files could not be decoded "
                                 f"(limit {int((1 - MIN_RESOLVED) * 100)}%). First few:\n  - "
                                 + "\n  - ".join(skipped[:5]) + "\nCheck the attached v8 datasets.")
        st.mark_done("extract", fp, {"cache": cache})

    def need_feats():
        nonlocal feats
        if feats is None:
            feats = scorer.extract(feat_rows, cache, [])
        return feats

    # ── finetune ──
    cand_dir = os.path.join(run, "candidate")
    w2v_path = os.path.join(cand_dir, "wav2vec.pt")
    hist_path = os.path.join(run, "history.json")
    if "wav2vec" not in models:
        _save_json(hist_path, [])
    elif not st.is_done("finetune", fp):
        _log("finetune: Wav2Vec2 classifier head")
        F = need_feats()
        train = [(f.w2v_emb, y) for f, y in _chunk_pairs(R["replay"] + R["new_train"], F)]
        val = [(f.w2v_emb, y) for f, y in _chunk_pairs(R["new_val"] + R["old_cal"], F)]
        base_state = scorer.base_state(inputs.bundle_dir)
        state, history = scorer.finetune(base_state, train, val, cfg)
        os.makedirs(cand_dir, exist_ok=True)
        best = min(history, key=lambda h: h["val_eer"])
        scorer.save_wav2vec(state, w2v_path, {"epoch": best["epoch"], "best_eer": best["val_eer"]})
        _save_json(hist_path, history)
        st.mark_done("finetune", fp, {"wav2vec": w2v_path})
    history = _load_json(hist_path)

    # ── AASIST fine-tune (only when TRAIN includes "aasist") ──
    aasist_path = os.path.join(cand_dir, "aasist.pt")
    hist_a_path = os.path.join(run, "history_aasist.json")
    wave_dir = os.path.join(run, "waves")
    history_aasist = []
    if "aasist" in models:
        if not st.is_done("waves", fp):
            F = need_feats()
            wave_rows = [r for r in feat_rows if r["path"] in F]   # exactly the clips that have features
            _log(f"aasist: caching audio chunks for {len(wave_rows)} clips")
            miss = []
            scorer.cache_waves(wave_rows, wave_dir, miss)
            if miss:      # transient ffmpeg failure: the cache skips finished clips, so this retries only the rest
                miss = []
                scorer.cache_waves(wave_rows, wave_dir, miss)
            if miss:
                raise PreflightError(f"{len(miss)} clip(s) decoded earlier but failed while caching audio for AASIST "
                                     "(probably a temporary ffmpeg problem):\n  - " + "\n  - ".join(miss[:5])
                                     + "\nRun All again: finished stages are kept and only these are retried.")
            st.mark_done("waves", fp, {"waves": wave_dir})
        if not st.is_done("finetune_aasist", fp):
            _log("aasist: fine-tuning (front-end frozen, distilled to the production AASIST)")
            train = [(r["path"], r["label"], r["split"] == "replay") for r in R["replay"] + R["new_train"]]
            val = [(r["path"], r["label"]) for r in R["new_val"] + R["old_cal"]]
            state_a, hist_a = scorer.finetune_aasist(inputs.bundle_dir, wave_dir, train, val, cfg)
            os.makedirs(cand_dir, exist_ok=True)
            best = min(hist_a, key=lambda h: h["val_eer"])
            scorer.save_aasist(state_a, aasist_path, {"epoch": best["epoch"], "best_eer": best["val_eer"]})
            _save_json(hist_a_path, hist_a)
            st.mark_done("finetune_aasist", fp, {"aasist": aasist_path})
        history_aasist = _load_json(hist_a_path)

    # ── fusion + clip scores ──
    scores_path = os.path.join(run, "scores.json")
    if not st.is_done("fusion", fp):
        _log("fusion: refit XGBoost + calibration")
        F = need_feats()
        w2v_state = scorer.load_state(w2v_path) if "wav2vec" in models else None
        A = (scorer.aasist_scores(scorer.load_aasist_state(aasist_path), wave_dir, [r["path"] for r in feat_rows])
             if "aasist" in models else None)

        def cand_w2v(fl):
            if not fl:
                return []
            if w2v_state is None:                      # Wav2Vec2 not retrained: production head
                return [f.w2v_base for f in fl]
            return list(scorer.head_scores(w2v_state, _np.stack([f.w2v_emb for f in fl])))

        def cand_a(path, fl):
            if A is None:
                return [f.aasist for f in fl]
            a = A.get(path, [])
            if len(a) != len(fl):
                raise RuntimeError(f"AASIST chunk count mismatch for {path}: {len(a)} vs {len(fl)} "
                                   "(wave cache and feature cache disagree; re-run with FORCE_RESTART = True)")
            return a

        def xy(rows):
            X, y = [], []
            for r in rows:
                fl = F.get(r["path"], [])
                for f, s, a in zip(fl, cand_w2v(fl), cand_a(r["path"], fl)):
                    X.append([float(a), float(s), f.rawnet])
                    y.append(r["label"])
            return _np.array(X, float), _np.array(y)
        X, y = xy(R["replay"] + R["new_train"])
        Xc, yc = xy(R["old_cal"] + R["new_val"])
        xgb_path, cal_path = scorer.fit_fusion(X, y, Xc, yc, cand_dir)
        base_fusion = scorer.load_fusion(os.path.join(inputs.bundle_dir, "xgb.json"),
                                         os.path.join(inputs.bundle_dir, "cal.json"))
        cand_fusion = scorer.load_fusion(xgb_path, cal_path)
        old_base, old_cand, w2v_gate, aasist_gate = [], [], [], []
        for r in R["old_gate"]:
            fl = F.get(r["path"])
            if not fl:
                continue
            cw = cand_w2v(fl)
            w2v_gate.extend(float(s) for s in cw)
            base_s = scorer.clip_score(fl, [f.w2v_base for f in fl], base_fusion)
            if A is None:
                cand_s = scorer.clip_score(fl, cw, cand_fusion)
            else:
                ca = cand_a(r["path"], fl)
                aasist_gate.extend(float(s) for s in ca)
                cand_s = scorer.clip_score(fl, cw, cand_fusion, aasist_scores=ca)
            old_base.append({"source": r["source"], "label": r["label"], "score": base_s})
            old_cand.append({"source": r["source"], "label": r["label"], "score": cand_s})
        scores = {"old_base": old_base, "old_cand": old_cand, "w2v_gate": w2v_gate,
                  "w2v_gate_base": [f.w2v_base for r in R["old_gate"] for f in F.get(r["path"], [])]}
        if A is not None:
            scores["aasist_gate"] = aasist_gate
        _save_json(scores_path, scores)
        st.mark_done("fusion", fp, {"xgb": xgb_path, "cal": cal_path})
    S = _load_json(scores_path)
    # The ~2 GB audio cache is only needed up to here; don't leave it as notebook output.
    _shutil.rmtree(wave_dir, ignore_errors=True)

    # ── stage the candidate bundle (needed to score held-out through detect()) ──
    staging = os.path.join(run, "staging")
    meta_extra = {"dataset_revision": rev_id,
                  "notes": f"Kaggle retrain of {base_meta['version']} on dashboard revision {rev_id}."}
    if not st.is_done("package_candidate", fp):
        new_files = {"xgb.json": os.path.join(cand_dir, "xgb.json"), "cal.json": os.path.join(cand_dir, "cal.json")}
        if "wav2vec" in models:
            new_files["wav2vec.pt"] = w2v_path
        if "aasist" in models:
            new_files["aasist.pt"] = aasist_path
        assemble_bundle(inputs.bundle_dir, new_files, staging, version, meta_extra)
        st.mark_done("package_candidate", fp, {})
    cand_bundle = os.path.join(staging, version)

    # ── gate ──
    gate_path = os.path.join(run, "gate.json")
    if not st.is_done("gate", fp):
        _log(f"gate: scoring {len(R['heldout'])} held-out clips with the base and candidate bundles")
        held_base = scorer.score_heldout(inputs.bundle_dir, R["heldout"], "base")
        held_cand = scorer.score_heldout(cand_bundle, R["heldout"], "cand")
        to_review = float(base_meta.get("verdict_thresholds", {}).get("to_review", 0.45))
        base = {"old_gate": S["old_base"], "heldout": held_base, "to_review": to_review,
                "w2v_gate_scores": S["w2v_gate_base"]}
        cand = {"old_gate": S["old_cand"], "heldout": held_cand, "to_review": to_review,
                "w2v_gate_scores": S["w2v_gate"]}
        if "aasist_gate" in S:
            cand["aasist_gate_scores"] = S["aasist_gate"]
        res = evaluate_gate(base, cand, cfg)
        _save_json(gate_path, {"gate": res.as_dict(), "base_vs_cand": {
            "old_test_per_source": {"base": per_source_rates(S["old_base"], to_review),
                                    "candidate": per_source_rates(S["old_cand"], to_review)},
            "heldout": {"base": heldout_counts(held_base), "candidate": heldout_counts(held_cand)}}})
        st.mark_done("gate", fp, {})
    G = _load_json(gate_path)
    decision = G["gate"]["decision"]

    # ── package / report ──
    os.makedirs(out_dir, exist_ok=True)
    shipped, shipped_zip = os.path.join(out_dir, version), os.path.join(out_dir, f"{version}.zip")
    keep = {version, f"{version}.zip"} if decision == "ship" and not os.path.isdir(cand_bundle) else set()
    for n in os.listdir(out_dir):                 # drop bundles from earlier, different runs
        p = os.path.join(out_dir, n)
        if n not in keep and (n.endswith(".zip") or os.path.isdir(p)):
            (_shutil.rmtree(p) if os.path.isdir(p) else os.remove(p))
    if decision == "ship" and os.path.isdir(cand_bundle):
        _shutil.move(cand_bundle, shipped)
        finalize_bundle(shipped, decision, cfg, G["gate"])
        _zip_bundle(shipped, shipped_zip, version)
    # (a resumed run whose bundle already shipped keeps out/<version> as it is)
    # Never leave a rejected candidate lying around under a shippable name.
    _shutil.rmtree(staging, ignore_errors=True)
    report = {
        "version": version, "decision": decision, "gate": G["gate"], "base_vs_cand": G["base_vs_cand"],
        "inputs": {"export": inputs.export_dir, "bundle": inputs.bundle_dir, "base_version": base_meta["version"],
                   "v8": inputs.v8_dir, "dataset_revision": rev_id},
        "counts": counts, "remap": {k: v for k, v in v8_stats["rules"].items()},
        "skipped": skipped, "moved_to_heldout": [os.path.basename(r["path"]) for r in moved],
        "history": history, "history_aasist": history_aasist, "models": list(models),
        "non_default_config": cfg.non_defaults(), "dry_run": cfg.dry_run,
    }
    write_report(os.path.join(out_dir, "report.md"), os.path.join(out_dir, "report.json"), report)
    _log(f"done: {decision.upper()}  (report: {os.path.join(out_dir, 'report.md')})")
    return report
