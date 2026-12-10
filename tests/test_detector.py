# tests/test_detector.py
import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import detector

pytestmark = pytest.mark.weights

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _StubRegistry:
    """Stands in for bundle_registry.Registry so the load-time gate can be driven
    through each outcome without touching the real 386 MB bundle."""
    def __init__(self, problems):
        self._problems = problems
        import bundle_registry
        self.store_dir = bundle_registry.STORE_DIR

    def __call__(self):
        return self

    def integrity_problems(self, version):
        return self._problems


def test_verify_bundle_refuses_a_tampered_bundle(monkeypatch):
    # The gate must raise BEFORE torch.load unpickles a modified checkpoint.
    monkeypatch.setattr(detector, "_Registry",
                        _StubRegistry(["aasist.pt: sha256 deadbeef != registered cafe1234"]))
    with pytest.raises(RuntimeError, match="failed integrity verification"):
        detector._verify_bundle_before_load("v9h", {"files": {}})


def test_verify_bundle_refuses_an_unregistered_bundle(monkeypatch):
    monkeypatch.setattr(detector, "_Registry", _StubRegistry(None))
    with pytest.raises(RuntimeError, match="not in the registry"):
        detector._verify_bundle_before_load("v9h", {"files": {}})


def test_verify_bundle_accepts_an_intact_bundle(monkeypatch):
    monkeypatch.setattr(detector, "_Registry", _StubRegistry([]))
    detector._verify_bundle_before_load("v9h", {"files": {}})   # must not raise


def test_verify_bundle_warns_but_allows_the_legacy_fallback(capsys):
    # No manifest = the pre-registry models/ layout; nothing to verify against.
    detector._verify_bundle_before_load("v9-hybrid-legacy", None)
    assert "UNVERIFIED" in capsys.readouterr().out


def test_active_bundle_passes_integrity_verification():
    # The bundle this process actually loaded must be exactly what was registered.
    assert detector._Registry().integrity_problems(detector.ACTIVE_VERSION) == []


def test_detect_writes_verifiable_audit_entry(tmp_path, monkeypatch):
    # H6: a live detection must emit a tamper-evident, chain-verifiable audit entry.
    monkeypatch.setenv("VOICEGUARD_GOVERNANCE_DIR", str(tmp_path / "gov"))
    import importlib, governance
    governance = importlib.reload(governance)      # pick up the redirected dir

    r = detector.detect(os.path.join(REPO, "tests/golden_clips/fake_noizai_a4cd.mp3"))

    entries = governance.AuditLog().read_all()
    assert len(entries) == 1
    e = entries[0]
    assert e["audit_id"] == r["audit_id"]
    assert r["audit_status"] == "recorded"
    assert r["audit_entry_hash"] == e["entry_hash"]
    assert r["sha256"] == e["intake_sha256"]
    assert r["bundle_version"] == detector.ACTIVE_VERSION
    assert len(r["bundle_sha256"]) == 64
    assert e["extra"]["bundle_sha256"] == r["bundle_sha256"]
    assert e["verdict"] == r["verdict"]
    assert len(e["intake_sha256"]) == 64           # full hash, not the truncated display
    assert e["model_versions"]["bundle"] == detector.ACTIVE_VERSION
    ok, details = governance.AuditLog().verify_chain()
    assert ok, details


def test_startup_check_does_not_write_audit_entry(tmp_path, monkeypatch):
    # The internal smoke-check must not pollute the chain-of-custody log.
    monkeypatch.setenv("VOICEGUARD_GOVERNANCE_DIR", str(tmp_path / "gov"))
    import importlib, governance
    governance = importlib.reload(governance)

    detector.startup_check()
    assert not governance.AUDIT_LOG_PATH.exists() or governance.AuditLog().read_all() == []

def test_core_exposes_expected_surface():
    for name in ["detect", "cascade_score_chunk", "lcnn_score",
                 "ensemble_score_variants", "verdict_from_score", "startup_check",
                 "CHUNK", "CASCADE_LOW", "CASCADE_HIGH", "thresholds", "ACTIVE_VERSION"]:
        assert hasattr(detector, name), f"detector missing {name}"

def test_detect_parity_on_golden_clips():
    """Read the expectation from the golden manifest, never hardcode it here.

    These values were hardcoded and went stale: they still held V9-era numbers
    (fake_noizai_a4cd LIKELY_FAKE/0.8167) after the deployed bundle became v9h
    with CASCADE_LOW retuned to 0.10, so this test failed against a bundle that
    was behaving exactly as its own baseline says it should. The manifest is the
    single source of truth, regenerated deliberately via
    `python tests/test_golden.py --update`."""
    import json
    with open(os.path.join(REPO, "tests/golden_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    tol = manifest.get("score_tol", 1e-3)

    for fname in ("fake_noizai_a4cd.mp3", "real_studio_037.mp3"):
        exp = manifest["clips"][fname]
        r = detector.detect(os.path.join(REPO, "tests/golden_clips", fname))
        assert r["verdict"] == exp["verdict"], f"{fname}: {r['verdict']} != {exp['verdict']}"
        assert abs(r["score"] - exp["score"]) < tol, f"{fname}: {r['score']} != {exp['score']}"
        assert r["model_version"] == exp["model_version"]

def test_import_does_not_exit():
    # startup_check must be a function, not auto-run at import (importing above
    # already succeeded — a sys.exit at import would have aborted this module).
    assert callable(detector.startup_check)

def test_detect_has_explainability_fields():
    r = detector.detect("tests/golden_clips/fake_noizai_a4cd.mp3")
    # additive fields present
    assert r["audit_id"].startswith("aud_")
    assert 0.0 <= r["confidence"] <= 1.0
    assert r["heatmap"]["target"] == "lcnn"
    assert len(r["heatmap"]["values"]) == detector.N_MELS
    assert len(r["heatmap"]["freq_hz"]) == detector.N_MELS
    # shap is present (this clip escalates) or explicitly null; if present, has the 4 keys
    if r["shap"] is not None:
        assert {"aasist", "wav2vec", "rawnet", "base"} <= set(r["shap"].keys())
    # whole response is JSON-serializable
    import json
    json.dumps(r)


def test_wav_to_mel_follows_the_input_device():
    # Kaggle held-out scoring runs with VOICEGUARD_DEVICE=cuda: the audio is on the
    # GPU while the module-level mel window/filterbank were built on the CPU, and
    # torch.stft refused ("input and window must be on the same device").
    # The 'meta' device reproduces the mismatch without a GPU.
    # Meta tensors hold no values, so the top_db floor's float() stops it later
    # ("cannot be called on meta tensors"); on a real GPU that line works. What
    # must not happen is the stft/filterbank device mismatch.
    import torch
    with pytest.raises(RuntimeError) as exc:
        detector.wav_to_mel(torch.zeros(detector.CHUNK, device="meta"))
    assert "meta tensors" in str(exc.value)
    assert "same device" not in str(exc.value)


def test_wav_to_mel_cpu_output_unchanged():
    import torch
    g = torch.Generator().manual_seed(0)
    wav = torch.randn(detector.CHUNK, generator=g)
    window = torch.hann_window(detector.WIN_LENGTH)
    spec = torch.stft(wav, n_fft=detector.N_FFT, hop_length=detector.HOP_LENGTH,
                      win_length=detector.WIN_LENGTH, window=window, center=True,
                      pad_mode="reflect", return_complex=True)
    mel = torch.matmul((spec.abs() ** 2).transpose(0, 1), detector._MEL_FB).transpose(0, 1)
    db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
    db = torch.clamp(db, min=float(db.max()) - 80.0)
    expected = ((db - db.mean()) / (db.std() + 1e-8)).unsqueeze(0).unsqueeze(0)
    assert torch.equal(detector.wav_to_mel(wav), expected)
