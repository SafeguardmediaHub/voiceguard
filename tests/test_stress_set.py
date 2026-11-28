"""Tests for scripts/make_stress_set.py (channel stress-test generator). Fast tier:
no model weights. Tasks 3+ need ffmpeg and skip without it."""
import os
import shutil
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_stress_set as S          # noqa: E402

SR = 16000


def _wav(path, seconds=4.0, freq=220.0, amp=0.3, sr=SR, seed=0):
    from scipy.io import wavfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    rng = np.random.default_rng(seed)
    x = amp * np.sin(2 * np.pi * freq * t) + 0.01 * rng.normal(size=t.size)
    wavfile.write(path, sr, (x * 32767).astype(np.int16))
    return str(path)


# ── Task 1: naming, discovery, selection, families ───────────────────────────

def test_source_name_slugifies():
    assert S.source_name(1, "ElevenLabs V3 (Rachel)", "whatsapp") == "fake_elevenlabs_v3_rachel__whatsapp"
    assert S.source_name(0, "Studio Podcast", "phone_amrnb") == "real_studio_podcast__phone_amrnb"
    assert S.source_name(0, "voix française", "mp3_low") == "real_voix_francaise__mp3_low"


def test_source_name_too_long_raises():
    with pytest.raises(ValueError):
        S.source_name(1, "x" * 90, "whatsapp")


def test_set_name_uses_parent_for_real_fake(tmp_path):
    assert S.set_name(str(tmp_path / "bias_audit_fakes" / "hausa" / "fake")) == "hausa"
    assert S.set_name(str(tmp_path / "fakes_raw" / "xtts_v2")) == "xtts_v2"


def test_discover_finds_audio_recursively(tmp_path):
    _wav(tmp_path / "eng" / "a.wav")
    _wav(tmp_path / "eng" / "sub" / "b.wav")
    (tmp_path / "eng" / "notes.txt").write_text("x")
    clips = S.discover([str(tmp_path / "eng")], 1)
    assert sorted(os.path.basename(c.path) for c in clips) == ["a.wav", "b.wav"]
    assert all(c.label == 1 and c.set == "eng" and len(c.sha256) == 64 for c in clips)


def test_select_deterministic_and_capped(tmp_path):
    for i in range(10):
        _wav(tmp_path / "s" / f"{i}.wav", seed=i)
    clips = S.discover([str(tmp_path / "s")], 0)
    a, b = S.select(clips, 4, 42), S.select(list(reversed(clips)), 4, 42)
    assert len(a) == 4 and [c.path for c in a] == [c.path for c in b]
    assert len(S.select(clips, 50, 42)) == 10


def test_out_name_has_family(tmp_path):
    clip = S.discover([os.path.dirname(_wav(tmp_path / "s" / "My Clip 1.wav"))], 1)[0]
    name = S.out_name(clip, "whatsapp", "ogg")
    assert name == f"my_clip_1__whatsapp__{S.family_id(clip.sha256)}.ogg"
    assert S.family_id(clip.sha256) == "fam-" + clip.sha256[:8]


# ── Task 2: signal helpers ───────────────────────────────────────────────────

def _snr(clean, mixed):
    noise = mixed - clean
    return 10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))


def test_mix_snr_hits_target():
    rng = np.random.default_rng(0)
    speech = 0.3 * np.sin(np.arange(SR * 3) / 7).astype(np.float32)
    noise = rng.normal(0, 1, SR).astype(np.float32)           # shorter: must loop
    mixed = S.mix_snr(speech, noise, 10.0, peak_safe=False)
    assert mixed.shape == speech.shape and abs(_snr(speech, mixed) - 10.0) < 0.5


def test_mix_snr_never_clips():
    speech = 0.99 * np.sign(np.sin(np.arange(SR) / 3)).astype(np.float32)
    mixed = S.mix_snr(speech, np.random.default_rng(1).normal(0, 1, SR).astype(np.float32), 0.0)
    assert np.abs(mixed).max() <= 1.0


def test_mix_snr_silent_speech():
    speech = np.zeros(SR, np.float32)
    out = S.mix_snr(speech, np.ones(SR, np.float32), 10.0)
    assert np.array_equal(out, speech)


def test_room_ir_decays():
    ir = S.room_ir(SR, 0.3, np.random.default_rng(0))
    e = ir ** 2
    q = len(ir) // 4
    assert ir[0] == pytest.approx(1.0) and e[:q].sum() > 10 * e[-q:].sum()


def test_street_noise_and_babble_shapes():
    rng = np.random.default_rng(0)
    assert S.street_noise(SR * 2, SR, rng).shape == (SR * 2,)
    others = [np.sin(np.arange(SR * k) / (5 + k)).astype(np.float32) for k in (1, 2, 3, 4, 5)]
    b = S.babble(others, SR * 3, rng)
    assert b.shape == (SR * 3,) and np.isfinite(b).all() and np.abs(b).max() > 0


def test_splice_inserts_fake_segment():
    rng = np.random.default_rng(0)
    real = np.full(SR * 6, 0.1, np.float32)
    fake = np.full(SR * 5, -0.2, np.float32)
    out = S.splice(real, fake, SR, rng)
    seg = len(out) - len(real)
    assert 2 * SR <= seg <= 4 * SR
    assert np.isclose(out, -0.2).sum() >= seg - 2 * int(0.01 * SR)     # crossfades at the edges
    assert np.isclose(out[: SR // 2], 0.1).all() and np.isclose(out[-SR // 2:], 0.1).all()


def test_splice_skips_short_clips():
    rng = np.random.default_rng(0)
    assert S.splice(np.zeros(SR * 2, np.float32), np.zeros(SR * 5, np.float32), SR, rng) is None
    assert S.splice(np.zeros(SR * 6, np.float32), np.zeros(SR, np.float32), SR, rng) is None


# ── Task 3: variants, runner, manifest, CLI (need ffmpeg) ────────────────────
needs_ffmpeg = pytest.mark.skipif(shutil.which(S.FFMPEG) is None, reason="ffmpeg not installed")


def _broadband(path, seconds=6.0, seed=0):
    """Speech-like tone + a 6 kHz component, so band-limiting is measurable."""
    from scipy.io import wavfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 6000 * t)
    x += 0.01 * np.random.default_rng(seed).normal(size=t.size)
    wavfile.write(str(path), SR, (x * 32767).astype(np.int16))
    return str(path)


def _inputs(tmp_path, n=3):
    for i in range(n):
        _broadband(tmp_path / "in" / "podcast" / f"r{i}.wav", seed=i)
        _broadband(tmp_path / "in" / "xtts_v2" / f"f{i}.wav", seed=100 + i)
    return [str(tmp_path / "in" / "podcast")], [str(tmp_path / "in" / "xtts_v2")]


def _hf_ratio(x, sr=SR, cut=4200):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return spec[f > cut].sum() / spec.sum()


@needs_ffmpeg
def test_codec_variants_decode_and_sound_like_channel(tmp_path):
    real, fake = _inputs(tmp_path, n=1)
    # Distro ffmpeg builds (e.g. Ubuntu's, used in CI) can lack some encoders such as
    # libvo_amrwbenc; the generator skips those variants, so only check the rest.
    have = S.available_encoders()
    codecs = [v for v, spec in S.VARIANTS.items() if spec["kind"] == "codec" and S._encoders_of(spec) <= have]
    assert codecs, "no codec variant can run with this ffmpeg"
    summary = S.run(real, fake, str(tmp_path / "out"), codecs, 5, 42, None)
    for v in codecs:
        src = S.source_name(0, "podcast", v)
        files = os.listdir(tmp_path / "out" / src)
        assert len(files) == 1 and files[0].endswith("." + S.VARIANTS[v]["ext"]), (v, files, summary["skipped"])
        x = S.read_audio(str(tmp_path / "out" / src / files[0]))
        assert len(x) > SR * 5
        if v.startswith("phone_"):
            assert _hf_ratio(x) < 0.01, v          # narrowband: nothing above ~4 kHz
    assert _hf_ratio(S.read_audio(real[0] + "/r0.wav")) > 0.2      # sanity: the input had HF energy


@needs_ffmpeg
def test_missing_encoder_skips_variant(tmp_path, monkeypatch):
    real, fake = _inputs(tmp_path, n=1)
    monkeypatch.setattr(S, "available_encoders", lambda: {"libopus"})
    summary = S.run(real, fake, str(tmp_path / "out"), ["phone_amrnb", "whatsapp"], 5, 42, None)
    assert os.path.isdir(tmp_path / "out" / "real_podcast__whatsapp")
    assert not os.path.exists(tmp_path / "out" / "real_podcast__phone_amrnb")
    assert any("phone_amrnb" in s and "libopencore_amrnb" in s for s in summary["skipped"])


@needs_ffmpeg
def test_rerun_is_idempotent(tmp_path):
    real, fake = _inputs(tmp_path)
    out = str(tmp_path / "out")
    first = S.run(real, fake, out, ["whatsapp", "noise_babble"], 5, 42, None)
    rows1 = open(os.path.join(out, "manifest.csv"), encoding="utf-8").read().splitlines()
    second = S.run(real, fake, out, ["whatsapp", "noise_babble"], 5, 42, None)
    rows2 = open(os.path.join(out, "manifest.csv"), encoding="utf-8").read().splitlines()
    assert first["written"] == 12 and second["written"] == 0 and rows1 == rows2


@needs_ffmpeg
def test_run_writes_dashboard_ready_folders(tmp_path):
    import csv
    from evaluations import SOURCE_RE
    real, fake = _inputs(tmp_path)
    out = str(tmp_path / "out")
    S.run(real, fake, out, ["whatsapp", "replay", "splice", "noise_street"], 5, 42, None)
    folders = [d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))]
    assert folders and all(SOURCE_RE.fullmatch(d) for d in folders)
    rows = list(csv.DictReader(open(os.path.join(out, "manifest.csv"), encoding="utf-8")))
    n_files = sum(len(os.listdir(os.path.join(out, d))) for d in folders)
    assert len(rows) == n_files
    for r in rows:
        assert r["source"].startswith({"0": "real_", "1": "fake_"}[r["label"]])
        assert r["family"] in r["file"] and os.path.isfile(os.path.join(out, r["source"], r["file"]))


@needs_ffmpeg
def test_splice_only_for_fakes(tmp_path):
    real, fake = _same_set_inputs(tmp_path)
    out = str(tmp_path / "out")
    S.run(real, fake, out, ["splice"], 5, 42, None)
    assert os.path.isdir(os.path.join(out, "fake_hausa__splice"))
    assert not [d for d in os.listdir(out) if d.startswith("real_") and d.endswith("__splice")]


@needs_ffmpeg
def test_music_only_with_dir(tmp_path):
    real, fake = _inputs(tmp_path, n=1)
    out = str(tmp_path / "out")
    s = S.run(real, fake, out, ["music"], 5, 42, None)
    assert not [d for d in os.listdir(out) if d.endswith("__music")] and any("music" in m for m in s["skipped"])
    _broadband(tmp_path / "music" / "m.wav", seed=9)
    S.run(real, fake, out, ["music"], 5, 42, str(tmp_path / "music"))
    assert os.path.isdir(os.path.join(out, "real_podcast__music"))


@needs_ffmpeg
def test_clean_variant_is_unchanged_audio(tmp_path):
    real, fake = _inputs(tmp_path, n=2)
    out = str(tmp_path / "out")
    S.run(real, fake, out, ["clean"], 5, 42, None)
    assert "clean" in S.DEFAULT_VARIANTS
    for src_dir, folder in ((real[0], "real_podcast__clean"), (fake[0], "fake_xtts_v2__clean")):
        files = sorted(os.listdir(os.path.join(out, folder)))
        assert len(files) == 2 and all(f.endswith(".wav") for f in files)
        for f in files:
            orig = S.read_audio(os.path.join(src_dir, f.split("__")[0] + ".wav"))
            got = S.read_audio(os.path.join(out, folder, f))
            assert abs(len(got) - len(orig)) <= 1
            n = min(len(got), len(orig))
            assert np.corrcoef(orig[:n], got[:n])[0, 1] > 0.99


@needs_ffmpeg
def test_cli_main(tmp_path):
    real, fake = _inputs(tmp_path, n=1)
    rc = S.main(["--real", *real, "--fake", *fake, "--out", str(tmp_path / "out"), "--variants", "whatsapp"])
    assert rc == 0 and os.path.isdir(tmp_path / "out" / "fake_xtts_v2__whatsapp")


# ── Review fixes ─────────────────────────────────────────────────────────────

def _same_set_inputs(tmp_path, n=3):
    for i in range(n):
        _broadband(tmp_path / "in" / "hausa" / "real" / f"r{i}.wav", seed=i)
        _broadband(tmp_path / "in" / "hausa" / "fake" / f"f{i}.wav", seed=50 + i)
        _broadband(tmp_path / "in" / "podcast" / f"p{i}.wav", seed=80 + i)
        _broadband(tmp_path / "in" / "xtts_v2" / f"x{i}.wav", seed=120 + i)
    real = [str(tmp_path / "in" / "hausa" / "real"), str(tmp_path / "in" / "podcast")]
    fake = [str(tmp_path / "in" / "hausa" / "fake"), str(tmp_path / "in" / "xtts_v2")]
    return real, fake


@needs_ffmpeg
def test_splice_uses_same_set_host_or_skips(tmp_path):
    import csv
    real, fake = _same_set_inputs(tmp_path)
    out = str(tmp_path / "out")
    s = S.run(real, fake, out, ["splice"], 5, 42, None)
    assert os.path.isdir(os.path.join(out, "fake_hausa__splice"))
    assert not os.path.exists(os.path.join(out, "fake_xtts_v2__splice"))        # no xtts_v2 reals
    assert any("xtts_v2" in m and "same set" in m for m in s["skipped"])
    rows = list(csv.DictReader(open(os.path.join(out, "manifest.csv"), encoding="utf-8")))
    assert rows and all("hausa" in r["recipe"] for r in rows)


@needs_ffmpeg
def test_failed_variant_leaves_no_file_or_folder(tmp_path, monkeypatch):
    import subprocess
    real, fake = _inputs(tmp_path, n=1)

    def boom(*a, **k):
        raise subprocess.TimeoutExpired("ffmpeg", 1)
    monkeypatch.setattr(S, "_chain", boom)
    s = S.run(real, fake, str(tmp_path / "out"), ["whatsapp"], 5, 42, None)
    assert s["written"] == 0 and any("whatsapp" in m for m in s["skipped"])
    assert [d for d in os.listdir(tmp_path / "out") if d != "manifest.csv"] == []


@needs_ffmpeg
def test_pool_decodes_are_capped(tmp_path, monkeypatch):
    real, fake = _same_set_inputs(tmp_path, n=1)
    seen = []
    orig = S.read_audio
    monkeypatch.setattr(S, "read_audio", lambda p, sr=SR, max_seconds=None: seen.append(max_seconds) or orig(p, sr, max_seconds))
    S.run(real, fake, str(tmp_path / "out"), ["noise_babble"], 5, 42, None)
    assert S.POOL_SECONDS in seen
