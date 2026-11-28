"""Fast-tier tests for retrain/vg_score.py. Never imports detector (no weights):
the detector is replaced by a tiny fake with the same attribute names."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from retrain import vg_score as vs

CHUNK = 64000


class _Recorder(nn.Module):
    """Stands in for AASIST/RawNet: returns logits favouring 'fake' by input peak."""
    def __init__(self):
        super().__init__()
        self.peaks, self.calls = [], 0

    def forward(self, x):
        self.calls += 1
        self.peaks.append(float(x.abs().max()))
        return torch.tensor([[0.0, 1.0]])


class _FakeW2VBase(nn.Module):
    def forward(self, x):
        return SimpleNamespace(last_hidden_state=torch.ones(x.shape[0], 5, 768) * x.abs().max())


def fake_detector():
    w2v = nn.Module()
    w2v.wav2vec = _FakeW2VBase()
    w2v.classifier = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.15), nn.Linear(64, 2))
    return SimpleNamespace(CHUNK=CHUNK, DEVICE=torch.device("cpu"), aasist=_Recorder(),
                           rawnet=_Recorder(), wav2vec=w2v.eval())


# ── Task 7 ───────────────────────────────────────────────────────────────────

def test_chunks_count_and_padding():
    # matches detector.detect: 4 s windows, 50% overlap, last padded, capped
    assert len(vs.chunks(torch.zeros(CHUNK // 2), CHUNK)) == 1
    assert vs.chunks(torch.zeros(CHUNK // 2), CHUNK)[0].shape == (CHUNK,)
    assert len(vs.chunks(torch.zeros(CHUNK * 2), CHUNK)) == 3          # starts 0, 2 s, 4 s
    assert len(vs.chunks(torch.zeros(CHUNK * 10), CHUNK, max_chunks=3)) == 3
    assert all(c.shape == (CHUNK,) for c in vs.chunks(torch.zeros(CHUNK * 2 + 7), CHUNK))


def test_extract_peak_normalises():
    det = fake_detector()
    f = vs.extract(det, torch.ones(CHUNK) * 0.25)
    assert det.aasist.peaks == [pytest.approx(1.0)] and det.rawnet.peaks == [pytest.approx(1.0)]
    assert f.w2v_emb.shape == (768,) and np.allclose(f.w2v_emb, 1.0)
    assert 0.0 <= f.w2v_base <= 1.0 and f.aasist == pytest.approx(torch.softmax(torch.tensor([0., 1.]), 0)[1].item())


def test_extract_rows_resumes_from_cache(tmp_path, monkeypatch):
    det = fake_detector()
    monkeypatch.setattr(vs, "load_wav", lambda p: torch.ones(CHUNK) * 0.5)
    rows = [{"path": f"r{i}.wav", "split": "replay"} for i in range(5)]
    cache = str(tmp_path / "feats.npz")
    first = vs.extract_rows(det, rows, cache)
    assert set(first) == {r["path"] for r in rows} and det.aasist.calls == 5
    det2 = fake_detector()
    second = vs.extract_rows(det2, rows, cache)
    assert det2.aasist.calls == 0
    assert np.allclose(second["r3.wav"][0].w2v_emb, first["r3.wav"][0].w2v_emb)


def test_extract_rows_skips_bad_replay_but_raises_on_export(tmp_path, monkeypatch):
    det = fake_detector()

    def load(p):
        if "bad" in p:
            raise ValueError(f"cannot decode {p}")
        return torch.ones(CHUNK)
    monkeypatch.setattr(vs, "load_wav", load)
    skipped = []
    out = vs.extract_rows(det, [{"path": "bad.wav", "split": "replay"}, {"path": "ok.wav", "split": "replay"}],
                          str(tmp_path / "a.npz"), skipped=skipped)
    assert list(out) == ["ok.wav"] and skipped and "bad.wav" in skipped[0]
    with pytest.raises(ValueError):
        vs.extract_rows(det, [{"path": "bad.wav", "split": "train"}], str(tmp_path / "b.npz"))


def test_load_wav_raises_on_undecodable(tmp_path):
    p = tmp_path / "garbage.wav"
    p.write_bytes(b"not audio at all" * 10)
    with pytest.raises(ValueError, match="cannot decode"):
        vs.load_wav(str(p))


@pytest.mark.skipif(__import__("shutil").which(vs.FFMPEG) is None, reason="ffmpeg not installed (fast CI tier)")
def test_load_wav_decodes_16k_mono(tmp_path):
    from scipy.io import wavfile
    p = str(tmp_path / "s.wav")
    wavfile.write(p, 8000, (np.sin(np.arange(8000) / 5) * 10000).astype(np.int16))
    w = vs.load_wav(p)
    assert w.dim() == 1 and abs(len(w) - 16000) < 50 and float(w.abs().max()) <= 1.0


def test_patch_offline_wav2vec_builds_from_config(monkeypatch):
    import transformers

    def boom(*a, **k):
        raise OSError("no internet")
    monkeypatch.setattr(transformers.Wav2Vec2Model, "from_pretrained", classmethod(lambda cls, *a, **k: boom()))
    vs.patch_offline_wav2vec(vs.WAV2VEC_CONFIG)
    m = transformers.Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    assert m.config.hidden_size == 768


def test_prepare_bundle_store_registers(tmp_path):
    import bundle_registry
    d = tmp_path / "bundle"
    d.mkdir()
    for n in bundle_registry.BUNDLE_FILES:
        (d / n).write_bytes(n.encode())
    bundle_registry.write_manifest(str(d), {"version": "v9i"})
    store = vs.prepare_bundle_store(str(d), str(tmp_path / "work"))
    reg = bundle_registry.Registry(store)
    assert reg.integrity_problems("v9i") == []
    assert vs.prepare_bundle_store(str(d), str(tmp_path / "work")) == store   # idempotent


# ── Task 8: head fine-tune, fusion, preflight, held-out worker ───────────────

def _separable(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(0, 1, (n, 768)).astype(np.float32)
    x[:, :8] += (y[:, None] * 2 - 1) * 1.5
    return list(zip(x, y.tolist()))


def _base_state():
    det = fake_detector()
    sd = {f"classifier.{k}": v.clone() for k, v in det.wav2vec.classifier.state_dict().items()}
    sd["wav2vec.masked_spec_embed"] = torch.arange(768, dtype=torch.float32)
    return sd


def test_finetune_head_learns_separable():
    from retrain.vg_retrain import Config, compute_eer
    base = _base_state()
    train, val = _separable(400, 0), _separable(200, 1)
    xs, ys = np.stack([x for x, _ in val]), [y for _, y in val]
    before = compute_eer(vs.head_scores(base, xs), ys)
    state, hist = vs.finetune_head(base, train, val, Config(lr=1e-3, max_epochs=10))
    after = compute_eer(vs.head_scores(state, xs), ys)
    assert after < before and after < 15 and 1 <= len(hist) <= 10
    assert {"epoch", "train_loss", "val_eer"} <= set(hist[0])


def test_finetune_head_preserves_base_keys():
    from retrain.vg_retrain import Config
    base = _base_state()
    state, _ = vs.finetune_head(base, _separable(64, 0), _separable(32, 1), Config(max_epochs=1))
    assert set(state) == set(base)
    assert torch.equal(state["wav2vec.masked_spec_embed"], base["wav2vec.masked_spec_embed"])


def test_finetune_head_dry_run_one_epoch():
    from retrain.vg_retrain import Config
    _, hist = vs.finetune_head(_base_state(), _separable(64, 0), _separable(32, 1), Config(dry_run=True))
    assert [h["epoch"] for h in hist] == [0, 1]          # epoch 0 = production weights


def _fusion_data(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.clip(np.stack([rng.random(n), y * 0.6 + rng.random(n) * 0.4, rng.random(n)], 1), 0, 1)
    return X.astype(np.float32), y


def test_fit_fusion_roundtrip(tmp_path):
    import xgboost as xgb
    X, y = _fusion_data(300, 0)
    Xc, yc = _fusion_data(150, 1)
    xgb_path, cal_path = vs.fit_fusion(X, y, Xc, yc, str(tmp_path))
    m = xgb.XGBClassifier()
    m.load_model(xgb_path)                      # exactly how detector.py loads it
    assert m.get_booster().feature_names == ["aasist", "wav2vec2", "rawnet3"]
    p = m.predict_proba(np.array([[0.5, 0.95, 0.5]]))[0, 1]
    assert p > 0.5
    cal = json.load(open(cal_path))
    assert set(cal) == {"coef", "intercept"} and cal["coef"] > 0


def test_ensemble_clip_score_matches_cw_score(tmp_path):
    X, y = _fusion_data(300, 0)
    xgb_path, cal_path = vs.fit_fusion(X, y, *_fusion_data(150, 1), str(tmp_path))
    cal = json.load(open(cal_path))
    feats = [vs.ChunkFeats(0.5, 0.5, np.zeros(768, np.float32), 0.5) for _ in range(3)]
    w2v = [0.95, 0.1, 0.9]
    import xgboost as xgb
    m = xgb.XGBClassifier()
    m.load_model(xgb_path)
    probs = [1 / (1 + np.exp(-(cal["coef"] * m.predict_proba(np.array([[0.5, s, 0.5]]))[0, 1] + cal["intercept"])))
             for s in w2v]
    w = np.abs(np.array(probs) - 0.5) * 2 + 0.1
    expected = float(np.average(probs, weights=w))
    assert vs.ensemble_clip_score(feats, w2v, vs.load_fusion(xgb_path, cal_path)) == pytest.approx(expected, rel=1e-5)


def test_detector_preflight_reports_missing_module(tmp_path):
    from retrain.vg_retrain import PreflightError
    stub = tmp_path / "code" / "retrain"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("")
    (stub / "vg_score.py").write_text("import nonexistent_pkg_xyz\n")
    with pytest.raises(PreflightError) as e:
        vs.detector_preflight(str(tmp_path / "code"), str(tmp_path / "b"), str(tmp_path / "w"))
    assert "'nonexistent_pkg_xyz'" in str(e.value)


def test_heldout_worker_scores_rows(tmp_path):
    from retrain import heldout_worker
    from evaluations import sample_outcome
    results = {"f.wav": {"score": 0.9, "verdict": "AUTO_FAKE"}, "r.wav": {"score": 0.5, "verdict": "REVIEW"}}
    for n in results:
        (tmp_path / n).write_bytes(b"a")
    det = SimpleNamespace(detect=lambda path, audit=True: dict(results[os.path.basename(path).split("_", 1)[1]]))
    rows = [{"path": str(tmp_path / "f.wav"), "label": 1, "source": "new_x"},
            {"path": str(tmp_path / "r.wav"), "label": 0, "source": "new_y"}]
    out = heldout_worker.score_rows(det, rows, sample_outcome, scratch_dir=str(tmp_path / "s"))
    assert [o["caught"] for o in out] == [True, True]        # REVIEW counts as flagged
    assert out[0]["verdict"] == "AUTO_FAKE" and out[1]["score"] == 0.5


# ── Task 9: the real scorer adapter used by run_pipeline ─────────────────────
PIPELINE_INTERFACE = ["has_gpu", "bind", "check_decodes", "preflight", "extract", "base_state", "load_state", "finetune",
                      "head_scores", "save_wav2vec", "fit_fusion", "load_fusion", "clip_score", "score_heldout"]


def test_vgscorer_has_pipeline_interface(tmp_path):
    sc = vs.VgScorer(str(tmp_path), str(tmp_path / "w"))
    assert all(callable(getattr(sc, m, None)) for m in PIPELINE_INTERFACE)


def test_vgscorer_wav2vec_roundtrip(tmp_path):
    sc = vs.VgScorer(str(tmp_path), str(tmp_path / "w"))
    state = _base_state()
    p = str(tmp_path / "wav2vec.pt")
    sc.save_wav2vec(state, p, {"epoch": 3, "best_eer": 4.5})
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert set(ck) == {"model", "epoch", "best_eer", "val_auc"} and ck["epoch"] == 3   # detector reads ck["model"]
    loaded = sc.load_state(p)
    assert all(torch.equal(loaded[k], state[k]) for k in state)


def test_vgscorer_extract_works_without_preflight(tmp_path, monkeypatch):
    # A resumed run skips the cached preflight stage; extract must still know the bundle.
    from retrain.vg_retrain import Inputs
    seen = {}
    monkeypatch.setattr(vs, "import_detector_with_bundle", lambda b, w: seen.setdefault("bundle", b) and fake_detector())
    monkeypatch.setattr(vs, "load_wav", lambda p: torch.ones(CHUNK))
    sc = vs.VgScorer(str(tmp_path), str(tmp_path / "w"))
    sc.bind(Inputs(export_dir="e", bundle_dir="BUNDLE", v8_dir="v"), str(tmp_path / "run"))
    sc.extract([{"path": "a.wav", "split": "replay"}], str(tmp_path / "c.npz"), [])
    assert seen["bundle"] == "BUNDLE"


def test_heldout_worker_detects_from_writable_copy(tmp_path):
    # detector.detect writes <input>_converted.wav beside its input; /kaggle/input is read-only.
    from retrain import heldout_worker
    from evaluations import sample_outcome
    src = tmp_path / "readonly" / "clip.wav"
    src.parent.mkdir()
    src.write_bytes(b"audio")
    seen = []

    def detect(path, audit=True):
        seen.append(path)
        assert open(path, "rb").read() == b"audio"
        open(path + "_converted.wav", "wb").close()          # what detector does
        return {"score": 0.9, "verdict": "AUTO_FAKE"}
    out = heldout_worker.score_rows(SimpleNamespace(detect=detect), [{"path": str(src), "label": 1}],
                                    sample_outcome, scratch_dir=str(tmp_path / "scratch"))
    assert seen[0] != str(src) and seen[0].startswith(str(tmp_path / "scratch"))
    assert out[0]["path"] == str(src)                          # report keeps the original path
    assert not os.path.exists(str(src) + "_converted.wav")


def test_detector_env_uses_gpu_when_available(tmp_path, monkeypatch):
    import bundle_registry
    d = tmp_path / "b"
    d.mkdir()
    for n in bundle_registry.BUNDLE_FILES:
        (d / n).write_bytes(n.encode())
    bundle_registry.write_manifest(str(d), {"version": "v9i"})
    monkeypatch.delenv("VOICEGUARD_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    env = vs.detector_env(str(d), str(tmp_path / "w"))
    assert env["VOICEGUARD_DEVICE"] == "cuda" and env["VOICEGUARD_FORCE_BUNDLE"] == "v9i"
    monkeypatch.setenv("VOICEGUARD_DEVICE", "cpu")
    assert vs.detector_env(str(d), str(tmp_path / "w"))["VOICEGUARD_DEVICE"] == "cpu"


def test_prepare_bundle_store_reregisters_changed_bundle(tmp_path):
    import bundle_registry
    d = tmp_path / "bundle"
    d.mkdir()
    for n in bundle_registry.BUNDLE_FILES:
        (d / n).write_bytes(n.encode())
    bundle_registry.write_manifest(str(d), {"version": "v9i-r1"})
    vs.prepare_bundle_store(str(d), str(tmp_path / "work"))
    (d / "xgb.json").write_bytes(b"retrained")                 # same version, new contents
    bundle_registry.write_manifest(str(d), {"version": "v9i-r1"})
    store = vs.prepare_bundle_store(str(d), str(tmp_path / "work"))
    assert bundle_registry.Registry(store).integrity_problems("v9i-r1") == []


# ── AASIST addendum, Task 2: training primitives ─────────────────────────────
SMALL = 400          # tiny chunk length for fast tests


class TinyAASIST(nn.Module):
    """Same attribute names as detector.AASIST, a few hundred parameters."""
    def __init__(self):
        super().__init__()
        self.sinc = nn.Conv1d(1, 4, 9, padding=4)
        self.sinc_bn = nn.BatchNorm1d(4)
        self.res_blocks = nn.Sequential(*[nn.Sequential(nn.Conv1d(4, 4, 3, padding=1), nn.BatchNorm1d(4), nn.ReLU())
                                          for _ in range(6)])
        self.gat1, self.gat2 = nn.Linear(4, 4), nn.Linear(4, 4)
        self.classifier = nn.Linear(4, 2)

    def forward(self, x):
        h = torch.relu(self.sinc_bn(self.sinc(x)))
        h = self.res_blocks(h).abs().mean(dim=2)
        return self.classifier(torch.relu(self.gat2(torch.relu(self.gat1(h)))))


def _wave(label, seed, n=SMALL * 2):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    f = 0.23 if label else 0.02
    return torch.tensor(np.sin(2 * np.pi * f * t) * 0.3 + rng.normal(0, 0.02, n), dtype=torch.float32)


def _filled_cache(tmp_path, n=40, seed=0):
    cache = vs.WaveCache(str(tmp_path / "waves"), SMALL)
    items = []
    for i in range(n):
        y = i % 2
        cache.add(f"c{seed}_{i}.wav", np.stack([c.numpy() for c in vs.normalise_chunks(vs.chunks(_wave(y, seed * 1000 + i), SMALL))]))
        items.append((f"c{seed}_{i}.wav", y))
    return cache, items


def test_freeze_for_adaptation_trainable_set():
    m = TinyAASIST()
    vs.freeze_for_adaptation(m)
    trainable = {n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("res_blocks") else "")
                 for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"res_blocks.4", "res_blocks.5", "gat1", "gat2", "classifier"}


def test_freeze_keeps_frozen_bn_stats(tmp_path):
    from retrain.vg_retrain import Config
    m = TinyAASIST()
    before = m.sinc_bn.running_mean.clone(), m.res_blocks[0][1].running_mean.clone()
    cache, items = _filled_cache(tmp_path, n=16)
    train = [(p, y, i % 2 == 0) for i, (p, y) in enumerate(items)]
    vs.finetune_aasist(m, cache, train, items[:8], Config(dry_run=True, aasist_lr=1e-2), torch.device("cpu"))
    assert torch.equal(m.sinc_bn.running_mean, before[0]) and torch.equal(m.res_blocks[0][1].running_mean, before[1])


def test_wave_cache_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "load_wav", lambda p: _wave(int(p[1]), 7))
    rows = [{"path": f"x{i % 2}_{i}.wav", "split": "replay"} for i in range(5)]
    c1 = vs.WaveCache(str(tmp_path / "w"), SMALL)
    vs.cache_waves(rows[:3], c1, SMALL, [])
    c2 = vs.WaveCache(str(tmp_path / "w"), SMALL)          # new session
    calls = []
    monkeypatch.setattr(vs, "load_wav", lambda p: calls.append(p) or _wave(int(p[1]), 7))
    vs.cache_waves(rows, c2, SMALL, [])
    assert calls == [r["path"] for r in rows[3:]]
    assert set(c2.index) == {r["path"] for r in rows}
    assert np.allclose(c2.get(rows[0]["path"]), c1.get(rows[0]["path"]), atol=1e-3)


def test_wave_cache_chunks_match_feature_chunks(tmp_path, monkeypatch):
    wav = _wave(1, 3, n=SMALL * 3 + 17)
    monkeypatch.setattr(vs, "load_wav", lambda p: wav)
    c = vs.WaveCache(str(tmp_path / "w"), SMALL)
    vs.cache_waves([{"path": "a.wav", "split": "train"}], c, SMALL, [])
    got, ref = c.get("a.wav"), vs.chunks(wav, SMALL)
    assert got.shape == (len(ref), SMALL)
    for g, r in zip(got, ref):
        assert abs(float(np.abs(g).max()) - 1.0) < 1e-3
        assert np.allclose(g, (r / r.abs().max()).numpy(), atol=2e-3)


def test_finetune_aasist_learns_separable(tmp_path):
    from retrain.vg_retrain import Config, compute_eer
    torch.manual_seed(0)
    m = TinyAASIST()
    cache, items = _filled_cache(tmp_path, n=48)
    val_cache_items = items[:16]
    train = [(p, y, i % 3 == 0) for i, (p, y) in enumerate(items[16:])]

    def eer(model):
        s = vs.aasist_chunk_scores(model, cache, [p for p, _ in val_cache_items], torch.device("cpu"))
        return compute_eer([v for p, _ in val_cache_items for v in s[p]],
                           [y for p, y in val_cache_items for _ in s[p]])
    before = eer(m)
    state, hist = vs.finetune_aasist(m, cache, train, val_cache_items, Config(aasist_lr=3e-2, aasist_max_epochs=8),
                                     torch.device("cpu"))
    m.load_state_dict(state)
    assert eer(m) < before and 1 <= len(hist) <= 8 and {"epoch", "train_loss", "val_eer"} <= set(hist[0])


def test_finetune_aasist_dry_run_one_epoch(tmp_path):
    from retrain.vg_retrain import Config
    cache, items = _filled_cache(tmp_path, n=8)
    _, hist = vs.finetune_aasist(TinyAASIST(), cache, [(p, y, True) for p, y in items], items,
                                 Config(dry_run=True), torch.device("cpu"))
    assert [h["epoch"] for h in hist] == [0, 1]          # epoch 0 = production weights


def test_clip_score_uses_candidate_aasist(tmp_path):
    X, y = _fusion_data(300, 0)
    fusion = vs.load_fusion(*vs.fit_fusion(X, y, *_fusion_data(150, 1), str(tmp_path)))
    feats = [vs.ChunkFeats(0.5, 0.5, np.zeros(768, np.float32), 0.5)]
    a = vs.ensemble_clip_score(feats, [0.6], fusion)
    b = vs.ensemble_clip_score(feats, [0.6], fusion, aasist_scores=[0.5])
    assert a == pytest.approx(b)
    m, coef, icpt = fusion
    expect = 1 / (1 + np.exp(-(coef * m.predict_proba(np.array([[0.9, 0.6, 0.5]]))[0, 1] + icpt)))
    assert vs.chunk_probs(feats, [0.6], fusion, aasist_scores=[0.9])[0] == pytest.approx(expect)


# ── AASIST review fixes ──────────────────────────────────────────────────────

def test_wave_cache_is_bit_exact_with_extract(tmp_path, monkeypatch):
    # load_wav yields int16/32768 samples; the cache must reproduce extract()'s float32
    # peak-normalised chunk exactly (float16 storage rounded it).
    rng = np.random.default_rng(1)
    pcm = rng.integers(-20000, 20000, SMALL * 2).astype(np.int16)
    wav = torch.from_numpy(pcm.astype(np.float32) / 32768.0)
    monkeypatch.setattr(vs, "load_wav", lambda p: wav)
    c = vs.WaveCache(str(tmp_path / "w"), SMALL)
    vs.cache_waves([{"path": "a.wav", "split": "train"}], c, SMALL, [])
    for g, r in zip(c.get("a.wav"), vs.chunks(wav, SMALL)):
        assert np.array_equal(g, (r / r.abs().max()).numpy())


def test_wave_cache_resets_when_data_file_missing(tmp_path):
    c = vs.WaveCache(str(tmp_path / "w"), SMALL)
    c.add("a.wav", np.zeros((2, SMALL), np.float32) + 0.5)
    os.remove(c.data_path)
    c2 = vs.WaveCache(str(tmp_path / "w"), SMALL)
    assert c2.index == {}
    c2.add("b.wav", np.ones((1, SMALL), np.float32) * 0.25)
    assert c2.get("b.wav").shape == (1, SMALL)


def test_cache_waves_returns_skipped(tmp_path, monkeypatch):
    def load(p):
        if "bad" in p:
            raise ValueError(f"cannot decode {p}")
        return _wave(1, 0)
    monkeypatch.setattr(vs, "load_wav", load)
    skipped = []
    c = vs.WaveCache(str(tmp_path / "w"), SMALL)
    vs.cache_waves([{"path": "bad.wav", "split": "replay"}, {"path": "ok.wav", "split": "replay"}], c, SMALL, skipped)
    assert c.has("ok.wav") and not c.has("bad.wav") and "bad.wav" in skipped[0]


def test_finetune_aasist_keeps_production_when_no_epoch_beats_it(tmp_path):
    from retrain.vg_retrain import Config
    m = TinyAASIST()
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    cache, items = _filled_cache(tmp_path, n=16)
    state, hist = vs.finetune_aasist(m, cache, [(p, y, True) for p, y in items], items,
                                     Config(aasist_lr=0.0, aasist_max_epochs=2), torch.device("cpu"))
    assert all(torch.equal(state[k], orig[k]) for k in orig if not k.endswith("num_batches_tracked"))
    assert hist[0]["epoch"] == 0


def test_finetune_head_keeps_production_when_no_epoch_beats_it():
    from retrain.vg_retrain import Config
    base = _base_state()
    state, hist = vs.finetune_head(base, _separable(64, 0), _separable(32, 1), Config(lr=0.0, max_epochs=2))
    assert all(torch.equal(state[k], base[k]) for k in base) and hist[0]["epoch"] == 0
