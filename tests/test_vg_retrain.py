"""Fast-tier tests for retrain/vg_retrain.py (pure logic, no weights, no GPU)."""
import hashlib
import json
import os

import pytest

from retrain import vg_retrain as vr
from retrain.vg_retrain import Config, PreflightError

BUNDLE_FILES = ["aasist.pt", "wav2vec.pt", "rawnet.pt", "xgb.json",
                "cal.json", "thresholds.json", "lcnn.pt"]


def _touch(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return str(path)


def _make_bundle(d, version="v9i"):
    for name in BUNDLE_FILES:
        _touch(os.path.join(d, name), name.encode())
    with open(os.path.join(d, "bundle.json"), "w") as f:
        json.dump({"version": version, "files": {}}, f)
    return str(d)


def _make_v8(d):
    os.makedirs(d, exist_ok=True)
    for name in ("train_v8_fresh.json", "val_v8_fresh.json"):
        with open(os.path.join(d, name), "w") as f:
            json.dump([], f)
    return str(d)


def _make_export_dir(d):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "dataset_revision.json"), "w") as f:
        json.dump({"revision_id": "abc123"}, f)
    return str(d)


# ── Task 1: config, discovery, remapping ─────────────────────────────────────

def test_remap_as_is(tmp_path):
    p = _touch(tmp_path / "datasets" / "owner" / "slug" / "x.wav")
    manifest_path = "/kaggle/input/datasets/owner/slug/x.wav"
    assert vr.remap_path(manifest_path, str(tmp_path)) == (p, "as-is")


def test_remap_strips_owner_prefix(tmp_path):
    p = _touch(tmp_path / "slug" / "x.wav")
    manifest_path = "/kaggle/input/datasets/owner/slug/x.wav"
    assert vr.remap_path(manifest_path, str(tmp_path)) == (p, "strip-owner")


def test_remap_missing(tmp_path):
    assert vr.remap_path("/kaggle/input/datasets/o/s/none.wav", str(tmp_path)) == (None, "missing")


def test_find_inputs_nested_export(tmp_path):
    exp = _make_export_dir(tmp_path / "exp" / "exp")
    bun = _make_bundle(tmp_path / "bundle")
    v8 = _make_v8(tmp_path / "voiceguard-v8-artefacts")
    inp = vr.find_inputs(Config(input_root=str(tmp_path)))
    assert (inp.export_dir, inp.bundle_dir, inp.v8_dir) == (exp, bun, v8)


def test_find_inputs_two_exports_needs_name(tmp_path):
    _make_export_dir(tmp_path / "export-one")
    _make_export_dir(tmp_path / "export-two")
    _make_bundle(tmp_path / "bundle")
    _make_v8(tmp_path / "v8")
    with pytest.raises(PreflightError) as e:
        vr.find_inputs(Config(input_root=str(tmp_path)))
    assert "export-one" in str(e.value) and "export-two" in str(e.value)
    inp = vr.find_inputs(Config(input_root=str(tmp_path), export_name="export-two"))
    assert inp.export_dir.endswith("export-two")


def test_find_inputs_bundle_missing_file(tmp_path):
    _make_export_dir(tmp_path / "exp")
    bun = _make_bundle(tmp_path / "bundle")
    os.remove(os.path.join(bun, "lcnn.pt"))
    _make_v8(tmp_path / "v8")
    with pytest.raises(PreflightError) as e:
        vr.find_inputs(Config(input_root=str(tmp_path)))
    assert "lcnn.pt" in str(e.value)


def test_find_inputs_no_export_is_plain_english(tmp_path):
    _make_bundle(tmp_path / "bundle")
    _make_v8(tmp_path / "v8")
    with pytest.raises(PreflightError) as e:
        vr.find_inputs(Config(input_root=str(tmp_path)))
    assert "Add the dashboard export" in str(e.value)


def test_config_non_defaults():
    assert Config(lr=1e-4).non_defaults() == {"lr": 1e-4}
    assert Config().non_defaults() == {}


# ── Task 2: export loading, validation, auto-holdout ─────────────────────────

def _sha(b):
    return hashlib.sha256(b).hexdigest()


def make_export(d, n_train=12, n_val=2, n_heldout=0, sources=("a", "b"), corrupt=None):
    """Write a dashboard-style export. Clip i of each split alternates label/source."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "dataset_revision.json"), "w") as f:
        json.dump({"revision_id": "rev123456", "name": "t"}, f)
    for split, n in (("train", n_train), ("validation", n_val), ("heldout", n_heldout)):
        rows = []
        for i in range(n):
            data = f"{split}-{i}".encode()
            rel = f"audio/{split}/s{split}{i}_clip{i}.wav"
            _touch(os.path.join(d, rel), data)
            rows.append({"path": rel, "label": i % 2, "source": sources[i % len(sources)],
                         "sample_id": f"s{split}{i}", "sha256": _sha(data),
                         "curation_note": "", "dataset_revision": "rev123456"})
        if corrupt and corrupt[0] == split:
            corrupt[1](rows)
        with open(os.path.join(d, f"{split}.json"), "w") as f:
            json.dump(rows, f)
    return str(d)


def test_load_export_ok(tmp_path):
    exp = vr.load_export(make_export(tmp_path / "e", n_heldout=3))
    assert len(exp["train"]) == 12 and len(exp["validation"]) == 2 and len(exp["heldout"]) == 3
    r = exp["train"][0]
    assert os.path.isfile(r["path"]) and r["split"] == "train" and r["label"] in (0, 1)
    assert exp["revision"]["revision_id"] == "rev123456"


def test_load_export_sha_mismatch_names_file(tmp_path):
    def bad(rows): rows[3]["sha256"] = "0" * 64
    d = make_export(tmp_path / "e", corrupt=("train", bad))
    with pytest.raises(PreflightError) as e:
        vr.load_export(d)
    assert "clip3.wav" in str(e.value)


def test_load_export_null_path(tmp_path):
    def bad(rows): rows[0]["path"] = None
    d = make_export(tmp_path / "e", corrupt=("train", bad))
    with pytest.raises(PreflightError) as e:
        vr.load_export(d)
    assert "strain0" in str(e.value)


def test_load_export_bad_label(tmp_path):
    def bad(rows): rows[1]["label"] = 2
    d = make_export(tmp_path / "e", corrupt=("train", bad))
    with pytest.raises(PreflightError):
        vr.load_export(d)


def test_load_export_too_few_train(tmp_path):
    with pytest.raises(PreflightError) as e:
        vr.load_export(make_export(tmp_path / "e", n_train=9))
    assert "10" in str(e.value)


def test_auto_holdout_noop_when_enough(tmp_path):
    exp = vr.load_export(make_export(tmp_path / "e", n_heldout=10))
    out, moved = vr.auto_holdout(exp)
    assert moved == [] and len(out["heldout"]) == 10 and len(out["train"]) == 12


def test_auto_holdout_moves_20pct_stratified(tmp_path):
    exp = vr.load_export(make_export(tmp_path / "e", n_train=30, sources=("a", "b", "c")))
    out, moved = vr.auto_holdout(exp)
    assert len(moved) == 6
    assert {r["source"] for r in moved} == {"a", "b", "c"}
    assert all(r["split"] == "heldout" for r in moved)
    assert len(out["train"]) == 24 and len(out["heldout"]) == 6
    moved_paths = {r["path"] for r in moved}
    assert not moved_paths & {r["path"] for r in out["train"]}


def test_auto_holdout_deterministic(tmp_path):
    d = make_export(tmp_path / "e", n_train=30, sources=("a", "b", "c"))
    m1 = [r["sha256"] for r in vr.auto_holdout(vr.load_export(d))[1]]
    m2 = [r["sha256"] for r in vr.auto_holdout(vr.load_export(d))[1]]
    assert m1 == m2


def test_auto_holdout_no_fakes_raises(tmp_path):
    def all_real(rows):
        for r in rows: r["label"] = 0
    d = make_export(tmp_path / "e", corrupt=("train", all_real))
    with pytest.raises(PreflightError) as e:
        vr.auto_holdout(vr.load_export(d))
    assert "fake" in str(e.value)


# ── Task 3: training-set and old-test assembly ───────────────────────────────

def _make_v8_manifests(root, n_train=40, n_val=20, missing=0):
    """v8 manifests with /kaggle/input/datasets/<owner>/<slug> paths; files mounted
    at <root>/<slug>/ (the strip-owner layout). `missing` train files are not created."""
    v8 = os.path.join(root, "voiceguard-v8-artefacts")
    os.makedirs(v8, exist_ok=True)
    for name, n, skip in (("train_v8_fresh.json", n_train, missing), ("val_v8_fresh.json", n_val, 0)):
        rows = []
        for i in range(n):
            src = ["real_common_voice", "fake_in_the_wild", "fake_edge_tts"][i % 3]
            rel = f"slug/{name[:3]}_{i}.wav"
            if i >= skip:
                _touch(os.path.join(root, rel), f"{name}{i}".encode())
            rows.append({"path": f"/kaggle/input/datasets/owner/{rel}", "label": 0 if src.startswith("real") else 1,
                         "source": src, "weight": 1.0})
        with open(os.path.join(v8, name), "w") as f:
            json.dump(rows, f)
    return v8


def test_load_v8_resolves_and_counts(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path))
    train, val, stats = vr.load_v8(v8, str(tmp_path))
    assert len(train) == 40 and len(val) == 20
    assert stats["resolved"] == 60 and stats["missing"] == 0
    assert stats["rules"]["strip-owner"] == 60
    assert all(os.path.isfile(r["path"]) for r in train)


def test_load_v8_below_90pct_raises(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path), missing=5)   # 35/40 = 87.5%
    with pytest.raises(PreflightError) as e:
        vr.load_v8(v8, str(tmp_path))
    assert "datasets/owner/slug" in str(e.value)


def test_load_v8_skips_missing_above_90pct(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path), missing=2)   # 38/40 = 95%
    train, _, stats = vr.load_v8(v8, str(tmp_path))
    assert len(train) == 38 and stats["missing"] == 2


def test_split_old_test_disjoint_and_stable(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path), n_val=200)
    _, val, _ = vr.load_v8(v8, str(tmp_path))
    cal, gate = vr.split_old_test(val)
    assert len(cal) + len(gate) == 200 and 60 < len(cal) < 140
    assert not {r["path"] for r in cal} & {r["path"] for r in gate}
    assert all(r["split"] == "old_cal" for r in cal) and all(r["split"] == "old_gate" for r in gate)
    cal2, _ = vr.split_old_test(val)
    assert [r["path"] for r in cal] == [r["path"] for r in cal2]


def test_dedupe_drops_shared_sha():
    new = [{"path": "n1", "sha256": "A"}, {"path": "n2", "sha256": "B"}]
    other = [{"path": "o1"}, {"path": "o2"}, {"path": "o3"}]
    shas = {"o1": "A", "o2": "Z", "o3": "B"}
    kept = vr.dedupe(new, other, sha_fn=shas.__getitem__)
    assert [r["path"] for r in kept] == ["o2"]


def test_sample_replay_ratio_and_cap(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path), n_train=120)
    train, _, _ = vr.load_v8(v8, str(tmp_path))
    assert len(vr.sample_replay(train, n_new=10, ratio=4)) == 40
    assert len(vr.sample_replay(train, n_new=10000, ratio=4)) == 120


def test_sample_replay_stratified_and_deterministic(tmp_path):
    v8 = _make_v8_manifests(str(tmp_path), n_train=120)
    train, _, _ = vr.load_v8(v8, str(tmp_path))
    rep = vr.sample_replay(train, n_new=1, ratio=4)
    assert {r["source"] for r in rep} == {"real_common_voice", "fake_in_the_wild", "fake_edge_tts"}
    assert all(r["split"] == "replay" for r in rep)
    assert [r["path"] for r in rep] == [r["path"] for r in vr.sample_replay(train, n_new=1, ratio=4)]


def test_new_rows_prefixed():
    rows = vr.prefix_new([{"source": "elevenlabs", "label": 1}])
    assert rows[0]["source"] == "new_elevenlabs"


# ── Task 4: stage state ──────────────────────────────────────────────────────

def test_stage_skipped_when_inputs_unchanged(tmp_path):
    st = vr.StageState(str(tmp_path / "state"))
    fp = st.fingerprint({"a": 1}, ["x"])
    assert not st.is_done("extract", fp)
    st.mark_done("extract", fp, {"cache": "c.npz"})
    st2 = vr.StageState(str(tmp_path / "state"))       # new session, same disk
    assert st2.is_done("extract", st2.fingerprint({"a": 1}, ["x"]))
    assert st2.outputs("extract") == {"cache": "c.npz"}


def test_stage_rerun_when_fp_changes(tmp_path):
    st = vr.StageState(str(tmp_path / "state"))
    st.mark_done("extract", st.fingerprint({"a": 1}), {})
    assert not st.is_done("extract", st.fingerprint({"a": 2}))


def test_force_restart_clears(tmp_path):
    st = vr.StageState(str(tmp_path / "state"))
    fp = st.fingerprint(1)
    st.mark_done("extract", fp, {})
    st2 = vr.StageState(str(tmp_path / "state"), force_restart=True)
    assert not st2.is_done("extract", fp)


# ── Task 5: metrics and the gate ─────────────────────────────────────────────

def _old_rows(fake_scores, real_scores, fake_src="fake_edge_tts", real_src="real_common_voice"):
    return ([{"source": fake_src, "label": 1, "score": s} for s in fake_scores]
            + [{"source": real_src, "label": 0, "score": s} for s in real_scores])


def _held(fake_caught, fake_n=10, real_fp=0, real_n=10):
    rows = []
    for i in range(fake_n):
        c = i < fake_caught
        rows.append({"label": 1, "caught": c, "score": 0.9 if c else 0.1})
    for i in range(real_n):
        c = i < real_fp
        rows.append({"label": 0, "caught": c, "score": 0.6 if c else 0.05})
    return rows


def _side(old, held, w2v=None):
    import numpy as np
    return {"old_gate": old, "heldout": held, "to_review": 0.45,
            "w2v_gate_scores": w2v if w2v is not None else list(np.linspace(0, 1, 50))}


GOOD_OLD = _old_rows([0.9] * 18 + [0.2] * 2, [0.1] * 18 + [0.6] * 2)   # 90% catch, 10% FP


def _check(res, name):
    return next(c for c in res.checks if c["name"] == name)


def test_compute_eer_perfect_and_random():
    assert vr.compute_eer([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert vr.compute_eer([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(50.0)


def test_per_source_rates():
    rates = vr.per_source_rates(GOOD_OLD, 0.45)
    assert rates["fake_edge_tts"] == {"kind": "fake", "n": 20, "catch": pytest.approx(90.0)}
    assert rates["real_common_voice"] == {"kind": "real", "n": 20, "fp": pytest.approx(10.0)}


def test_gate_ship():
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5)), _side(GOOD_OLD, _held(6)), Config())
    assert res.passed and res.improved and res.decision == "ship"


def test_gate_rejects_eer_regression():
    # cand: two more fakes slip below the reals -> EER up 10 pp
    worse = _old_rows([0.9] * 16 + [0.05] * 4, [0.1] * 18 + [0.6] * 2)
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5)), _side(worse, _held(6)), Config())
    assert res.decision == "reject" and not _check(res, "old_gate_eer")["ok"]


def test_gate_rejects_source_catch_drop():
    old = GOOD_OLD + _old_rows([0.9] * 50, [], fake_src="fake_openai_tts")
    cand = GOOD_OLD + _old_rows([0.9] * 46 + [0.3] * 4, [], fake_src="fake_openai_tts")  # -8 pp
    res = vr.evaluate_gate(_side(old, _held(5)), _side(cand, _held(6)), Config(gate={**vr.GATE_DEFAULTS, "eer_pp": 100}))
    assert res.decision == "reject" and not _check(res, "source:fake_openai_tts")["ok"]


def test_gate_rejects_real_fp_rise():
    cand = _old_rows([0.9] * 18 + [0.2] * 2, [0.1] * 16 + [0.6] * 4)   # FP 10% -> 20%
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5)), _side(cand, _held(6)), Config(gate={**vr.GATE_DEFAULTS, "eer_pp": 100}))
    assert res.decision == "reject" and not _check(res, "source:real_common_voice")["ok"]


def test_gate_rejects_heldout_catch_drop():
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(6)), _side(GOOD_OLD, _held(5)), Config())
    assert res.decision == "reject" and not _check(res, "heldout_fake_catch")["ok"]


def test_gate_rejects_heldout_fp_rise():
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5, real_fp=0)), _side(GOOD_OLD, _held(7, real_fp=1)), Config())
    assert res.decision == "reject" and not _check(res, "heldout_real_fp")["ok"]


def test_gate_no_improvement():
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5)), _side(GOOD_OLD, _held(5)), Config())
    assert res.passed and not res.improved and res.decision == "no_improvement"


def test_gate_rejects_collapsed_w2v():
    res = vr.evaluate_gate(_side(GOOD_OLD, _held(5)), _side(GOOD_OLD, _held(6), w2v=[0.99] * 50), Config())
    assert res.decision == "reject" and not _check(res, "w2v_spread")["ok"]


def test_gate_uses_cfg_overrides():
    # 3 of 100 caught fakes drop below the reals: EER 10.0 -> 11.5 (+1.5 pp),
    # catch 90% -> 87% (-3 pp, inside the 5 pp source limit).
    base_old = _old_rows([0.9] * 90 + [0.2] * 10, [0.1] * 90 + [0.6] * 10)
    cand_old = _old_rows([0.9] * 87 + [0.05] * 3 + [0.2] * 10, [0.1] * 90 + [0.6] * 10)
    base, cand = _side(base_old, _held(5)), _side(cand_old, _held(6))
    strict = vr.evaluate_gate(base, cand, Config())
    assert strict.decision == "reject" and not _check(strict, "old_gate_eer")["ok"]
    loose = Config(gate={**vr.GATE_DEFAULTS, "eer_pp": 2.0})
    assert vr.evaluate_gate(base, cand, loose).decision == "ship"


# ── Task 6: bundle assembly and report ───────────────────────────────────────

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _real_base_bundle(d):
    """Fake weights, but the real v9i bundle.json structure (cascade, smoke_check...)."""
    os.makedirs(d, exist_ok=True)
    for name in BUNDLE_FILES:
        _touch(os.path.join(d, name), b"base-" + name.encode())
    with open(os.path.join(REPO, "model_store", "v9i", "bundle.json"), encoding="utf-8") as f:
        meta = json.load(f)
    import bundle_registry
    meta.pop("files", None)
    bundle_registry.write_manifest(d, meta)
    return str(d), meta


def _new_files(d):
    return {n: _touch(os.path.join(d, n), b"new-" + n.encode()) for n in ("wav2vec.pt", "xgb.json", "cal.json")}


def test_assemble_bundle_registers_clean(tmp_path):
    import bundle_registry, zipfile
    base, meta = _real_base_bundle(tmp_path / "base")
    out = vr.assemble_bundle(base, _new_files(tmp_path / "new"), str(tmp_path / "out"), "v9i-rabc123",
                             {"dataset_revision": "abc123", "notes": "gate passed"})
    store = tmp_path / "store"
    os.makedirs(store)
    reg = bundle_registry.Registry(str(store))
    assert reg.register_bundle(out) == "v9i-rabc123"
    assert reg.integrity_problems("v9i-rabc123") == []
    m = json.load(open(os.path.join(out, "bundle.json")))
    for key in ("cascade", "smoke_check", "verdict_thresholds"):
        assert m[key] == meta[key]
    assert m["parent_version"] == "v9i" and m["dataset_revision"] == "abc123"
    with zipfile.ZipFile(os.path.join(tmp_path, "out", "v9i-rabc123.zip")) as z:
        assert sorted(os.path.basename(n) for n in z.namelist()) == sorted(BUNDLE_FILES + ["bundle.json"])


def test_assemble_bundle_base_files_byte_identical(tmp_path):
    base, _ = _real_base_bundle(tmp_path / "base")
    out = vr.assemble_bundle(base, _new_files(tmp_path / "new"), str(tmp_path / "out"), "v9i-r1", {})
    for n in ("aasist.pt", "rawnet.pt", "lcnn.pt", "thresholds.json"):
        assert open(os.path.join(out, n), "rb").read() == open(os.path.join(base, n), "rb").read()
    assert open(os.path.join(out, "wav2vec.pt"), "rb").read() == b"new-wav2vec.pt"


def test_assemble_bundle_rejects_wrong_new_files(tmp_path):
    base, _ = _real_base_bundle(tmp_path / "base")
    files = _new_files(tmp_path / "new")
    files["aasist.pt"] = files.pop("cal.json")
    with pytest.raises(ValueError):
        vr.assemble_bundle(base, files, str(tmp_path / "out"), "v9i-r1", {})


def test_make_version_default_and_override():
    assert vr.make_version("v9i", "3f9a1c77", None) == "v9i-r3f9a1c77"
    assert vr.make_version("v9i", "3f9a1c77", "v9j") == "v9j"
    with pytest.raises(PreflightError):
        vr.make_version("v9i", "x", "v9i")


def _report(decision):
    return {"inputs": {}, "counts": {}, "remap": {}, "skipped": [], "moved_to_heldout": [],
            "history": [], "base_vs_cand": {}, "gate": {"checks": [], "decision": decision},
            "decision": decision, "non_default_config": {"lr": 0.0001}, "version": "v9i-r1"}


def test_report_ship_has_next_commands(tmp_path):
    r = _report("ship")
    vr.write_report(str(tmp_path / "r.md"), str(tmp_path / "r.json"), r)
    md = open(tmp_path / "r.md", encoding="utf-8").read()
    assert "python bundle_registry.py register" in md and "promote v9i-r1" in md
    assert json.load(open(tmp_path / "r.json"))["decision"] == "ship"


def test_report_reject_has_no_next_commands(tmp_path):
    vr.write_report(str(tmp_path / "r.md"), str(tmp_path / "r.json"), _report("reject"))
    md = open(tmp_path / "r.md", encoding="utf-8").read()
    assert "bundle_registry.py register" not in md and "keep the current model" in md.lower()


def test_report_lists_non_defaults(tmp_path):
    vr.write_report(str(tmp_path / "r.md"), str(tmp_path / "r.json"), _report("ship"))
    assert "lr" in open(tmp_path / "r.md", encoding="utf-8").read()


# ── Task 9: pipeline orchestration ───────────────────────────────────────────
import zlib
import numpy as np
from types import SimpleNamespace


class FakeScorer:
    """Same interface as vg_score.VgScorer. Candidate == base on the old test set;
    held-out results are chosen per test via `held` = {tag: caught_fakes}."""

    def __init__(self, held=None, gpu=True):
        self.held = held or {"base": 2, "cand": 3}
        self.gpu = gpu
        self.calls = {"extract": 0, "finetune": 0, "preflight": 0}
        self.bad, self.skip_frac, self.cache_paths = set(), 0.0, []

    def has_gpu(self):
        return self.gpu

    def bind(self, inputs, run_dir):
        self.bound, self.run_dir = inputs, run_dir

    def check_decodes(self, rows):
        return [f"cannot decode {r['path']}" for r in rows if any(r["path"].endswith(b) for b in self.bad)]

    def preflight(self, inputs):
        self.calls["preflight"] += 1

    def extract(self, rows, cache_path, skipped):
        self.calls["extract"] += 1
        self.cache_paths.append(cache_path)
        out = {}
        old = [r for r in rows if r["split"] in ("replay", "old_cal", "old_gate")]
        drop = {r["path"] for r in old[: int(len(old) * self.skip_frac)]}
        for r in rows:
            if r["path"] in drop:
                skipped.append(f"cannot decode {r['path']}")
                continue
            v = 0.9 if r["label"] == 1 else 0.1
            v = v if zlib.crc32(r["path"].encode()) % 10 else 1 - v   # ~10% hard clips
            out[r["path"]] = [SimpleNamespace(aasist=0.5, rawnet=0.5, w2v_emb=np.full(768, v, np.float32), w2v_base=v)]
        return out

    def base_state(self, bundle_dir):
        return {"classifier.6.bias": 0}

    def load_state(self, path):
        assert open(path, "rb").read() == b"w2v-candidate"
        return {"classifier.6.bias": 0}

    def finetune(self, base_state, train, val, cfg):
        self.calls["finetune"] += 1
        self.last_epochs = 1 if cfg.dry_run else cfg.max_epochs
        self.last_train_n = len(train)
        return dict(base_state), [{"epoch": 1, "train_loss": 0.5, "val_eer": 10.0}]

    def head_scores(self, state, embs):
        return np.asarray(embs)[:, 0]

    def save_wav2vec(self, state, path, meta):
        with open(path, "wb") as f:
            f.write(b"w2v-candidate")

    def fit_fusion(self, X, y, Xc, yc, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        for n in ("xgb.json", "cal.json"):
            with open(os.path.join(out_dir, n), "w") as f:
                f.write("{}")
        return os.path.join(out_dir, "xgb.json"), os.path.join(out_dir, "cal.json")

    def load_fusion(self, xgb_path, cal_path):
        return None

    def clip_score(self, feats, w2v_scores, fusion):
        return float(np.mean(w2v_scores))

    def score_heldout(self, bundle_dir, rows, tag):
        n_caught = self.held["base" if tag == "base" else "cand"]
        out, k = [], 0
        for r in rows:
            caught = r["label"] == 1 and k < n_caught
            k += r["label"] == 1
            out.append({"path": r["path"], "label": r["label"], "source": r["source"],
                        "score": 0.9 if caught else 0.1, "caught": caught})
        return out


def _pipeline_inputs(tmp_path):
    root = tmp_path / "input"
    make_export(root / "my-export", n_train=30, n_val=6, n_heldout=0)
    _real_base_bundle(root / "bundle")
    _make_v8_manifests(str(root), n_train=120, n_val=80)
    return Config(input_root=str(root), work_dir=str(tmp_path / "work"))


def test_pipeline_ship_end_to_end(tmp_path):
    import bundle_registry
    cfg = _pipeline_inputs(tmp_path)
    rep = vr.run_pipeline(cfg, scorer=FakeScorer())
    assert rep["decision"] == "ship", rep["gate"]
    out = os.path.join(cfg.work_dir, "out", rep["version"])
    assert os.path.isfile(out + ".zip") and rep["version"] == "v9i-rrev12345"
    store = tmp_path / "store"
    store.mkdir()
    assert bundle_registry.Registry(str(store)).register_bundle(out) == rep["version"]
    assert os.path.isfile(os.path.join(cfg.work_dir, "out", "report.md"))
    assert rep["moved_to_heldout"]                       # export had no heldout -> auto
    assert rep["counts"]["replay"] == 4 * rep["counts"]["new_train"]


def test_pipeline_reject_writes_report_no_bundle(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    rep = vr.run_pipeline(cfg, scorer=FakeScorer(held={"base": 3, "cand": 2}))
    assert rep["decision"] == "reject"
    out_dir = os.path.join(cfg.work_dir, "out")
    assert os.path.isfile(os.path.join(out_dir, "report.md"))
    assert not [n for n in os.listdir(out_dir) if n.endswith(".zip")]


def test_pipeline_resume_skips_done_stages(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    first = vr.run_pipeline(cfg, scorer=FakeScorer())
    again = FakeScorer()
    second = vr.run_pipeline(cfg, scorer=again)
    assert again.calls["extract"] == 0 and again.calls["finetune"] == 0
    assert [c["ok"] for c in second["gate"]["checks"]] == [c["ok"] for c in first["gate"]["checks"]]
    assert second["decision"] == first["decision"] == "ship"
    out = os.path.join(cfg.work_dir, "out", second["version"])
    assert os.path.isfile(out + ".zip") and os.path.isfile(os.path.join(out, "bundle.json"))


def test_pipeline_force_restart_reruns(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    vr.run_pipeline(cfg, scorer=FakeScorer())
    again = FakeScorer()
    vr.run_pipeline(dataclasses_replace(cfg, force_restart=True), scorer=again)
    assert again.calls["extract"] == 1


def dataclasses_replace(cfg, **kw):
    import dataclasses
    return dataclasses.replace(cfg, **kw)


def test_pipeline_preflight_error_is_plain_english(tmp_path):
    root = tmp_path / "input"
    _real_base_bundle(root / "bundle")
    _make_v8_manifests(str(root))
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(Config(input_root=str(root), work_dir=str(tmp_path / "w")), scorer=FakeScorer())
    assert "Add the dashboard export" in str(e.value)


def test_pipeline_dry_run_caps(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), dry_run=True, replay_ratio=10)
    sc = FakeScorer()
    rep = vr.run_pipeline(cfg, scorer=sc)
    assert rep["counts"]["replay"] <= 50 and rep["counts"]["old_gate"] <= 50 and rep["counts"]["old_cal"] <= 50
    assert sc.last_epochs == 1 and rep["version"].endswith("-dryrun")


def test_pipeline_no_gpu_stops(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(cfg, scorer=FakeScorer(gpu=False))
    assert "Accelerator" in str(e.value) and "GPU T4" in str(e.value)
    rep = vr.run_pipeline(dataclasses_replace(cfg, dry_run=True), scorer=FakeScorer(gpu=False))
    assert rep["decision"] in ("ship", "reject", "no_improvement")


# ── Task 10: notebook + code dataset ─────────────────────────────────────────

def test_notebook_cells_are_thin():
    nb = json.load(open(os.path.join(REPO, "retrain", "voiceguard_retrain.ipynb"), encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(len(src.splitlines()) <= 25 for src in code)
    import re
    assert sum(bool(re.search(r"^EXPORT_NAME\s*=", src, re.M)) for src in code) == 1
    assert any("run_pipeline" in src for src in code)
    md = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "voiceguard-code" in md and "GPU" in md


def test_build_code_dataset_excludes_weights(tmp_path):
    import subprocess, sys, zipfile
    out = tmp_path / "voiceguard-code.zip"
    r = subprocess.run([sys.executable, os.path.join(REPO, "retrain", "build_code_dataset.py"), "--out", str(out)],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    names = zipfile.ZipFile(out).namelist()
    for must in ("detector.py", "bundle_registry.py", "evaluations.py", "retrain/vg_retrain.py",
                 "retrain/vg_score.py", "retrain/heldout_worker.py", "retrain/wav2vec2-base-config.json",
                 "VOICEGUARD_CODE_VERSION.txt"):
        assert must in names, must
    assert not [n for n in names if n.endswith(".pt") or n.startswith(("model_store/", "models/"))]
    assert not [n for n in names if n.startswith("tests/") and not n.startswith("tests/golden_clips/")]


# ── Final-review fixes ───────────────────────────────────────────────────────

def test_notebook_cells_compile():
    nb = json.load(open(os.path.join(REPO, "retrain", "voiceguard_retrain.ipynb"), encoding="utf-8"))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")


def test_make_version_strips_ds_prefix():
    assert vr.make_version("v9i", "ds_3f9a1c77e0b1d2c4", None) == "v9i-r3f9a1c77"


def test_pipeline_bad_export_clip_stops_at_preflight(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    sc = FakeScorer()
    sc.bad = {"clip5.wav"}
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(cfg, scorer=sc)
    assert "clip5.wav" in str(e.value) and sc.calls["extract"] == 0


def test_pipeline_too_many_undecodable_replay_files_stops(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    sc = FakeScorer()
    sc.skip_frac = 0.2
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(cfg, scorer=sc)
    assert "could not be decoded" in str(e.value)


def test_pipeline_new_bundle_gets_fresh_cache(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    s1 = FakeScorer()
    vr.run_pipeline(cfg, scorer=s1)
    bpath = os.path.join(cfg.input_root, "bundle", "bundle.json")
    meta = json.load(open(bpath))
    meta["notes"] = "re-uploaded after a promotion"
    json.dump(meta, open(bpath, "w"))
    s2 = FakeScorer()
    vr.run_pipeline(cfg, scorer=s2)
    assert s2.calls["extract"] == 1 and s2.cache_paths[0] != s1.cache_paths[0]


def test_force_restart_clears_run_dirs(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    s1 = FakeScorer()
    vr.run_pipeline(cfg, scorer=s1)
    run_dir = os.path.dirname(s1.cache_paths[0])
    open(os.path.join(run_dir, "marker"), "w").close()
    vr.run_pipeline(dataclasses_replace(cfg, force_restart=True), scorer=FakeScorer())
    assert not os.path.exists(os.path.join(run_dir, "marker"))


def test_shipped_bundle_records_gate_and_overrides(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), gate={**vr.GATE_DEFAULTS, "eer_pp": 3.0})
    rep = vr.run_pipeline(cfg, scorer=FakeScorer())
    assert rep["decision"] == "ship"
    m = json.load(open(os.path.join(cfg.work_dir, "out", rep["version"], "bundle.json")))
    assert m["retrain"]["gate_overrides"] == {"gate": {"eer_pp": 3.0}}
    assert m["retrain"]["decision"] == "ship" and "eer_pp" in m["notes"]
    import bundle_registry
    store = tmp_path / "s"
    store.mkdir()
    reg = bundle_registry.Registry(str(store))
    reg.register_bundle(os.path.join(cfg.work_dir, "out", rep["version"]))
    assert reg.integrity_problems(rep["version"]) == []


def test_rejected_run_leaves_no_bundle_anywhere(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    vr.run_pipeline(cfg, scorer=FakeScorer(held={"base": 3, "cand": 2}))
    found = [os.path.join(d, f) for d, _, fs in os.walk(cfg.work_dir) for f in fs
             if f.endswith(".zip") or f == "bundle.json"]
    assert found == []


# ── AASIST addendum, Task 1: switch, gate check, flexible bundle files ───────

def test_validate_train_models():
    assert vr.validate_train_models(Config()) == ("wav2vec",)
    assert vr.validate_train_models(Config(train_models=("aasist", "wav2vec"))) == ("aasist", "wav2vec")
    for bad in ((), ("rawnet",), ("aasist", "aasist")):
        with pytest.raises(PreflightError) as e:
            vr.validate_train_models(Config(train_models=bad))
        assert "TRAIN" in str(e.value)


def test_gate_aasist_spread_only_when_trained():
    base, cand = _side(GOOD_OLD, _held(5)), _side(GOOD_OLD, _held(6))
    res = vr.evaluate_gate(base, cand, Config())
    assert not [c for c in res.checks if c["name"] == "aasist_spread"]
    cand["aasist_gate_scores"] = [0.97] * 40
    res = vr.evaluate_gate(base, cand, Config())
    assert res.decision == "reject" and not _check(res, "aasist_spread")["ok"]


def test_assemble_bundle_aasist_only(tmp_path):
    base, _ = _real_base_bundle(tmp_path / "base")
    new = {n: _touch(os.path.join(tmp_path, "new", n), b"new-" + n.encode()) for n in ("aasist.pt", "xgb.json", "cal.json")}
    out = vr.assemble_bundle(base, new, str(tmp_path / "out"), "v9i-r1", {})
    assert open(os.path.join(out, "wav2vec.pt"), "rb").read() == open(os.path.join(base, "wav2vec.pt"), "rb").read()
    assert open(os.path.join(out, "aasist.pt"), "rb").read() == b"new-aasist.pt"


def test_assemble_bundle_rejects_no_member(tmp_path):
    base, _ = _real_base_bundle(tmp_path / "base")
    new = {n: _touch(os.path.join(tmp_path, "new", n)) for n in ("xgb.json", "cal.json")}
    with pytest.raises(ValueError):
        vr.assemble_bundle(base, new, str(tmp_path / "out"), "v9i-r1", {})


def test_finalize_records_models(tmp_path):
    base, _ = _real_base_bundle(tmp_path / "base")
    out = vr.assemble_bundle(base, _new_files(tmp_path / "new"), str(tmp_path / "out"), "v9i-r1", {})
    vr.finalize_bundle(out, "ship", Config(train_models=("wav2vec", "aasist")), {"checks": []})
    m = json.load(open(os.path.join(out, "bundle.json")))
    assert m["retrain"]["models"] == ["wav2vec", "aasist"]


# ── AASIST addendum, Task 3: pipeline wiring ─────────────────────────────────

class AasistFakeScorer(FakeScorer):
    def __init__(self, *a, aasist_constant=False, **k):
        super().__init__(*a, **k)
        self.aasist_constant = aasist_constant
        self.calls.update({"waves": 0, "finetune_aasist": 0})

    def cache_waves(self, rows, wave_dir, skipped):
        self.calls["waves"] += 1
        os.makedirs(wave_dir, exist_ok=True)

    def finetune_aasist(self, bundle_dir, wave_dir, train, val, cfg):
        self.calls["finetune_aasist"] += 1
        assert train and all(len(t) == 3 for t in train) and any(t[2] for t in train)
        return {"aasist": 1}, [{"epoch": 1, "train_loss": 0.4, "val_eer": 9.0}]

    def aasist_scores(self, state, wave_dir, paths):
        return {p: [0.97 if self.aasist_constant else (zlib.crc32(p.encode()) % 100) / 100.0] for p in paths}

    def save_aasist(self, state, path, meta):
        with open(path, "wb") as f:
            f.write(b"aasist-candidate")

    def load_aasist_state(self, path):
        return {"aasist": 1}

    def clip_score(self, feats, w2v_scores, fusion, aasist_scores=None):
        return float(np.mean(w2v_scores))


def _bundle_file(cfg, rep, name):
    return open(os.path.join(cfg.work_dir, "out", rep["version"], name), "rb").read()


def test_pipeline_aasist_only_keeps_base_wav2vec(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("aasist",))
    sc = AasistFakeScorer()
    rep = vr.run_pipeline(cfg, scorer=sc)
    assert rep["decision"] == "ship", rep["gate"]
    assert sc.calls["finetune"] == 0 and sc.calls["finetune_aasist"] == 1 and sc.calls["waves"] == 1
    base = os.path.join(cfg.input_root, "bundle")
    assert _bundle_file(cfg, rep, "wav2vec.pt") == open(os.path.join(base, "wav2vec.pt"), "rb").read()
    assert _bundle_file(cfg, rep, "aasist.pt") == b"aasist-candidate"
    assert [c["name"] for c in rep["gate"]["checks"]].count("aasist_spread") == 1
    assert rep["models"] == ["aasist"] and rep["history_aasist"]


def test_pipeline_both_models_replaces_both(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("wav2vec", "aasist"))
    rep = vr.run_pipeline(cfg, scorer=AasistFakeScorer())
    assert rep["decision"] == "ship"
    assert _bundle_file(cfg, rep, "wav2vec.pt") == b"w2v-candidate"
    assert _bundle_file(cfg, rep, "aasist.pt") == b"aasist-candidate"
    m = json.loads(_bundle_file(cfg, rep, "bundle.json"))
    assert m["retrain"]["models"] == ["wav2vec", "aasist"]


def test_pipeline_default_never_touches_aasist(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    sc = AasistFakeScorer()
    rep = vr.run_pipeline(cfg, scorer=sc)
    assert sc.calls["waves"] == 0 and sc.calls["finetune_aasist"] == 0
    base = os.path.join(cfg.input_root, "bundle")
    assert _bundle_file(cfg, rep, "aasist.pt") == open(os.path.join(base, "aasist.pt"), "rb").read()
    assert "aasist_spread" not in [c["name"] for c in rep["gate"]["checks"]]


def test_pipeline_switching_train_models_reruns(tmp_path):
    cfg = _pipeline_inputs(tmp_path)
    vr.run_pipeline(cfg, scorer=AasistFakeScorer())
    sc = AasistFakeScorer()
    vr.run_pipeline(dataclasses_replace(cfg, train_models=("aasist",)), scorer=sc)
    assert sc.calls["extract"] == 1 and sc.calls["finetune_aasist"] == 1


def test_pipeline_invalid_train_models_stops(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("rawnet",))
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(cfg, scorer=AasistFakeScorer())
    assert "TRAIN" in str(e.value)


def test_pipeline_aasist_collapse_rejects(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("aasist",))
    rep = vr.run_pipeline(cfg, scorer=AasistFakeScorer(aasist_constant=True))
    assert rep["decision"] == "reject"
    assert not next(c for c in rep["gate"]["checks"] if c["name"] == "aasist_spread")["ok"]


def test_report_shows_both_training_tables(tmp_path):
    r = _report("ship")
    r["history"] = [{"epoch": 1, "train_loss": 0.5, "val_eer": 10.0}]
    r["history_aasist"] = [{"epoch": 1, "train_loss": 0.4, "val_eer": 9.0}]
    r["models"] = ["wav2vec", "aasist"]
    vr.write_report(str(tmp_path / "r.md"), str(tmp_path / "r.json"), r)
    md = open(tmp_path / "r.md", encoding="utf-8").read()
    assert "Training: Wav2Vec2 head" in md and "Training: AASIST" in md and "wav2vec, aasist" in md


def test_notebook_has_train_switch():
    import re
    nb = json.load(open(os.path.join(REPO, "retrain", "voiceguard_retrain.ipynb"), encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert sum(bool(re.search(r'^TRAIN\s*=\s*\["wav2vec"\]', s, re.M)) for s in code) == 1
    assert any("train_models=tuple(TRAIN)" in s for s in code)
    for s in code:
        compile(s, "cell", "exec")


def test_pipeline_wave_cache_retries_then_succeeds(tmp_path):
    class Flaky(AasistFakeScorer):
        def cache_waves(self, rows, wave_dir, skipped):
            super().cache_waves(rows, wave_dir, skipped)
            if self.calls["waves"] == 1:
                skipped.append(f"cannot decode {rows[0]['path']}")
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("aasist",))
    sc = Flaky()
    assert vr.run_pipeline(cfg, scorer=sc)["decision"] == "ship" and sc.calls["waves"] == 2


def test_pipeline_wave_cache_persistent_failure_is_resumable(tmp_path):
    class Broken(AasistFakeScorer):
        def cache_waves(self, rows, wave_dir, skipped):
            super().cache_waves(rows, wave_dir, skipped)
            skipped.append(f"cannot decode {rows[0]['path']}")
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("aasist",))
    with pytest.raises(PreflightError) as e:
        vr.run_pipeline(cfg, scorer=Broken())
    assert "Run All again" in str(e.value)
    sc = AasistFakeScorer()
    assert vr.run_pipeline(cfg, scorer=sc)["decision"] == "ship"
    # resumed, not restarted: cached stages are skipped (extract() here is only the lazy cache reload)
    assert sc.calls["preflight"] == 0 and sc.calls["waves"] == 1


def test_pipeline_deletes_wave_cache_after_use(tmp_path):
    cfg = dataclasses_replace(_pipeline_inputs(tmp_path), train_models=("aasist",))
    vr.run_pipeline(cfg, scorer=AasistFakeScorer())
    assert not [d for d, _, _ in os.walk(cfg.work_dir) if os.path.basename(d) == "waves"]


# ── Stress-set families: variants of one original never straddle the split ──

def _family_rows(n_fam=10, variants=("whatsapp", "phone_gsm", "social_aac"), label_of=lambda i: i % 2):
    rows = []
    for i in range(n_fam):
        fam = f"fam-{i:08x}"
        for v in variants:
            rows.append({"path": f"/x/audio/train/s{i}{v}_clip{i}__{v}__{fam}.wav", "label": label_of(i),
                         "source": f"{'fake' if label_of(i) else 'real'}_set__{v}",
                         "sha256": hashlib.sha256(f"{i}{v}".encode()).hexdigest(), "split": "train"})
    return rows


def test_family_of_parses_token_or_falls_back_to_sha():
    assert vr.family_of({"path": "/a/s1_x__whatsapp__fam-0a1b2c3d.ogg", "sha256": "z"}) == "fam-0a1b2c3d"
    assert vr.family_of({"path": "/a/plain.wav", "sha256": "abcdef0123456789"}) == "fam-abcdef01"


def test_auto_holdout_keeps_families_together():
    exp = {"revision": {}, "train": _family_rows(), "validation": [], "heldout": []}
    out, moved = vr.auto_holdout(exp)
    held = {vr.family_of(r) for r in out["heldout"]}
    train = {vr.family_of(r) for r in out["train"]}
    assert held and not held & train
    assert all(len([r for r in out["heldout"] if vr.family_of(r) == f]) == 3 for f in held)
    assert any(r["label"] == 1 for r in out["heldout"])


def test_manual_heldout_pulls_family_members_out_of_training():
    rows = _family_rows()
    manual = [dict(r, split="heldout") for r in rows if "fam-00000003" in r["path"] and "whatsapp" in r["path"]]
    rest = [r for r in rows if not ("fam-00000003" in r["path"] and "whatsapp" in r["path"])]
    exp = {"revision": {}, "train": rest, "validation": [], "heldout": manual}
    out, moved = vr.auto_holdout(exp, min_heldout=1)               # enough heldout: no auto-selection
    assert not [r for r in out["train"] + out["validation"] if vr.family_of(r) == "fam-00000003"]
    assert len([r for r in out["heldout"] if vr.family_of(r) == "fam-00000003"]) == 3
    assert {vr.family_of(r) for r in moved} == {"fam-00000003"}


# ── Stress-set review fixes ──────────────────────────────────────────────────

def test_original_and_its_variants_share_a_family():
    sha = hashlib.sha256(b"original").hexdigest()
    original = {"path": "/x/audio/heldout/s1_clip.wav", "sha256": sha, "label": 1, "source": "fake_el"}
    variant = {"path": f"/x/audio/train/s2_clip__whatsapp__fam-{sha[:8]}.ogg", "sha256": "f" * 64,
               "label": 1, "source": "fake_el__whatsapp"}
    assert vr.family_of(original) == vr.family_of(variant)
    out, moved = vr.auto_holdout({"revision": {}, "train": [variant] + _family_rows(), "validation": [],
                                  "heldout": [dict(original, split="heldout")]}, min_heldout=1)
    assert variant["path"] in {r["path"] for r in out["heldout"]}
    assert variant["path"] not in {r["path"] for r in out["train"]}


def test_dedupe_drops_v8_clips_whose_variants_are_new():
    v8sha = hashlib.sha256(b"v8 clip").hexdigest()
    new = [{"path": f"/e/s_x__phone_gsm__fam-{v8sha[:8]}.wav", "sha256": "a" * 64}]
    other = [{"path": "v8a"}, {"path": "v8b"}]
    kept = vr.dedupe(new, other, sha_fn={"v8a": v8sha, "v8b": "b" * 64}.__getitem__)
    assert [r["path"] for r in kept] == ["v8b"]


def test_auto_holdout_too_few_training_clips_left_stops():
    rows = _family_rows(n_fam=4)                      # 12 rows, 4 families
    held = [dict(r, split="heldout") for r in rows if "__whatsapp__" in r["path"]]
    train = [r for r in rows if "__whatsapp__" not in r["path"]]
    with pytest.raises(PreflightError) as e:
        vr.auto_holdout({"revision": {}, "train": train, "validation": [], "heldout": held}, min_heldout=1)
    assert "family" in str(e.value) and "training" in str(e.value)
