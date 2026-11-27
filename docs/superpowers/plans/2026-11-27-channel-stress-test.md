# Channel Stress-Test Set Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `scripts/make_stress_set.py` turns labelled real/fake clip folders into per-channel variant folders (dashboard batches) plus a manifest; retrain auto-holdout keeps variant families together.

**Architecture:** One script module with pure helpers (naming, discovery, selection, family id, SNR mixing, RIR, splice) and an ffmpeg runner; numpy/scipy for mixing; ffmpeg for real codecs. Variants are a table of specs so adding one is one entry.

**Tech Stack:** Python 3.12, numpy, scipy, ffmpeg (libopus, libgsm, libopencore_amrnb, libvo_amrwbenc, pcm_mulaw, aac, libmp3lame), pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-channel-stress-test-design.md`

## Global Constraints

- Source names `<label>_<set>__<variant>` must match `evaluations.SOURCE_RE` (`^[a-z0-9][a-z0-9_.-]{0,79}$`); set = input folder basename, or its parent's when the basename is `real`/`fake`.
- Every output filename contains `fam-<first 8 hex of origin sha256>`.
- Output extensions limited to `evaluations.AUDIO_EXTENSIONS`: Opus → `.ogg`, AAC → `.m4a`, MP3 → `.mp3`, phone codecs round-tripped to 8 kHz `.wav`, noise/replay/splice → `.wav` (replay ends as `.ogg` after the WhatsApp step).
- Variant params: whatsapp Opus 16 kHz 20 kbps voip; telegram Opus 48 kHz 32 kbps; phone_gsm GSM 8 kHz; phone_amrnb AMR-NB 12.2k; phone_g711 μ-law 8 kHz; volte_amrwb AMR-WB 12.65k; social_aac AAC 64k 44.1 kHz encoded twice; mp3_low MP3 32k; noise_street / noise_babble / music at SNR 10 dB; replay = HP 200 Hz + LP 7 kHz + synthetic RIR (RT60 0.3 s) + compressor → whatsapp; splice (fakes only) = 2–4 s fake segment inserted mid-clip into a real clip, label fake.
- Deterministic (seed 42), idempotent (existing outputs skipped), `--per-source 50`.
- Babble from other real input clips only; music only from `--music-dir`.
- No commits (operator preference).

## Review Focus

1. An input clip shorter than the splice segment or 1 s long → skipped with a reason, not a crash (`test_splice_skips_short_clips`).
2. ffmpeg missing an encoder (e.g. a Linux build without AMR) → that variant skipped with a printed reason, others continue (`test_missing_encoder_skips_variant`).
3. Silent/near-silent clip → SNR mixing must not divide by zero (`test_mix_snr_silent_speech`).
4. Re-running after new clips are added → only new outputs written, manifest rows not duplicated (`test_rerun_is_idempotent`).
5. Folder names with spaces/uppercase/unicode → valid dashboard source names (`test_source_name_slugifies`).

---

### Task 1: Naming, discovery, selection, families

**Files:** Create `scripts/make_stress_set.py`; Test `tests/test_stress_set.py`

**Produces:** `slug(s) -> str`; `set_name(dir) -> str`; `source_name(label: int, set: str, variant: str) -> str` (raises ValueError if not SOURCE_RE-valid); `family_id(sha) -> str`; `@dataclass Clip(path, label, set, sha256)`; `discover(dirs: list[str], label: int) -> list[Clip]` (audio files recursively, extensions = AUDIO_EXTENSIONS); `select(clips, n, seed) -> list[Clip]` (deterministic by sha); `out_name(clip, variant, ext) -> str` (`<stem-slug>__<variant>__fam-xxxxxxxx.<ext>`).

- [ ] Tests: `test_source_name_slugifies`, `test_source_name_too_long_raises`, `test_set_name_uses_parent_for_real_fake`, `test_discover_finds_audio_recursively`, `test_select_deterministic_and_capped`, `test_out_name_has_family`. → FAIL → implement → PASS.

### Task 2: Signal helpers

**Produces:** `read_audio(path, sr=16000) -> np.ndarray` (ffmpeg decode, float32 mono); `write_wav(path, x, sr)`; `mix_snr(speech, noise, snr_db) -> np.ndarray` (noise looped/cropped, peak-safe, silent speech → returns speech unchanged); `street_noise(n, sr, rng)` (brown noise + 50–120 Hz rumble); `babble(others: list[np.ndarray], n, rng)` (sum of 4 clips, normalised); `room_ir(sr, rt60, rng) -> np.ndarray`; `splice(real, fake, sr, rng) -> np.ndarray | None` (None when either too short: real < 3 s or fake < 2 s).

- [ ] Tests: `test_mix_snr_hits_target` (measured SNR within 0.5 dB), `test_mix_snr_silent_speech`, `test_room_ir_decays`, `test_splice_inserts_fake_segment` (length = real + segment; segment matches fake), `test_splice_skips_short_clips`. → FAIL → implement → PASS.

### Task 3: Variants + runner + manifest + CLI

**Produces:** `VARIANTS: dict[str, dict]` (keys per Global Constraints, each `{"kind": "codec"|"noise"|"replay"|"splice"|"music", "ext", "steps"/params, "labels": {0,1} or {1}}`); `available_encoders() -> set[str]`; `make_variant(clip, variant, out_dir, ctx) -> dict | None` (manifest row or None with reason in ctx["skipped"]); `run(real_dirs, fake_dirs, out, variants, per_source, seed, music_dir) -> dict` (summary counts); `main(argv)`. Manifest `stress_set/manifest.csv` columns `file,label,source,variant,origin,origin_sha256,family,recipe`, rows appended only for newly written files.

- [ ] Tests (skip if ffmpeg absent): `test_codec_variants_decode_and_sound_like_channel` (each codec output decodes; phone variants have no energy above 4 kHz), `test_missing_encoder_skips_variant` (monkeypatch `available_encoders` → set without amr), `test_rerun_is_idempotent`, `test_run_writes_dashboard_ready_folders` (folder names valid sources, one label per folder, manifest rows = files), `test_music_only_with_dir`, `test_splice_only_for_fakes`. → FAIL → implement → PASS.

### Task 4: Family-aware auto-holdout + checklist + runbook

**Files:** Modify `retrain/vg_retrain.py` (`auto_holdout`), `docs/RUNBOOK-kaggle-retrain.md`; Create `docs/STRESS_TEST_CHECKLIST.md`; Test `tests/test_vg_retrain.py`

**Produces:** `family_of(row) -> str` (the `fam-xxxxxxxx` token in the filename, else the row's sha256); `auto_holdout` selects whole families (stratified by source+label as before, deterministic).

- [ ] Tests: `test_auto_holdout_keeps_families_together` (3 variants × 10 families → no family split across train/heldout), `test_auto_holdout_without_families_unchanged` (existing tests still pass). → FAIL → implement → PASS; full fast suite green.
