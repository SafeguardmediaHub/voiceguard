# Dashboard folder upload + weak-spot grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upload a whole stress-set folder from the dashboard and see a set × channel weak-spot grid.

**Architecture:** Server gains `evaluations.weak_spots()` + `GET /admin/evaluations/api/weak-spots`
and a higher batch-list cap. The dashboard page gains a folder-upload card (browser-side
orchestration over the existing create/files/run endpoints) and a grid card. The generator
gains a `clean` variant. Pure browser helpers live in a marked block of the page so a Node
test can load them.

**Tech Stack:** Python 3 / FastAPI / SQLite, vanilla JS, pytest, Node (for the JS helper test).

**Spec:** `docs/superpowers/specs/2026-11-28-dashboard-folder-upload-weak-spots-design.md`

## Global Constraints
- No commits (user commits); stage only when asked.
- Label comes only from the folder prefix `real_` / `fake_`.
- Audio extensions: .mp3 .wav .flac .m4a .ogg .opus.
- Weak thresholds: 10 pp vs clean; fallback catch < 0.70, FP > 0.10.
- No change to scoring, curation, exports, or existing endpoints' responses.

## Review Focus
- Re-running a folder upload after an interruption: reuses the `uploading` batch, skips scored ones, creates no duplicate batch.
- Folder with only non-audio files (e.g. root `manifest.csv`): not listed as uploadable.
- Source with both a clean batch and an older re-test: latest batch per source wins.
- Batch with all samples errored: n = 0, rate null, never weak.
- Empty database: endpoint returns `{"channels": [], "rows": []}`.

---

### Task 1: Generator `clean` variant

**Files:** Modify `scripts/make_stress_set.py`; Test `tests/test_stress_set.py`

- [ ] Write `test_clean_variant_is_unchanged_audio`: run on `_inputs`, variants `["clean"]`; each
  `<label>_<set>__clean/*.wav` decodes to the same length (±1 sample at 16 kHz) as the source and
  correlation > 0.99.
- [ ] Run → FAIL (unknown variant).
- [ ] Add `"clean": {"kind": "clean", "ext": "wav", "labels": {0, 1}}` first in `VARIANTS`;
  `make_variant` writes `read_audio(clip.path)` via `write_wav`; `_recipe` → `"unchanged (decoded to 16 kHz mono WAV)"`.
- [ ] Run test file → PASS (update any test that counts default variants).

### Task 2: `weak_spots()` + endpoint + batch cap

**Files:** Modify `evaluations.py`, `api.py`; Test `tests/test_evaluations.py`, `tests/test_api.py`

**Produces:** `evaluations.weak_spots() -> {"channels": list[str], "rows": list[dict]}`;
row = `{"set": str, "label": int, "cells": {channel: {"rate": float|None, "n": int, "errors": int, "batch_id": str, "source": str, "weak": bool}}}`.
`evaluations.parse_source(source) -> (set, channel)`.

- [ ] Tests (helper `_scored_batch(e, source, label, flags)` creating a batch and completing samples with AUTO_FAKE/AUTO_REAL):
  - `test_parse_source`: `fake_hausa__phone_gsm`→(`hausa`,`phone_gsm`); `real_podcast__clean`→(`podcast`,`clean`); `elevenlabs_v3`→(`elevenlabs_v3`,`clean`).
  - `test_weak_spots_marks_drop_vs_clean`: fake_hausa__clean 10/10 flagged, fake_hausa__phone_gsm 8/10 → rate .8, weak True; real_hausa__clean 0/10, real_hausa__whatsapp 1/10 → weak False (exactly +10 pp → weak True? use 2/10 → weak True and 0/10 → False).
  - `test_weak_spots_fallback_without_clean`: fake_english__whatsapp 6/10 → weak True; 8/10 → False.
  - `test_weak_spots_latest_batch_per_source_and_order`: two batches same source, latest used; channels start with `clean`; rows fake before real.
  - `test_weak_spots_empty`: `{"channels": [], "rows": []}`.
  - API: `test_weak_spots_requires_admin` (403 for normal key, 200 for admin).
- [ ] Run → FAIL.
- [ ] Implement using `sample_outcome` exactly as `metrics()`; latest by `COALESCE(finished_at, created_at)`; boundary `<=`/`>=` with 1e-9 tolerance. `list_batches` cap 200 → 1000. Route in `api.py` next to `/metrics`.
- [ ] Run `pytest tests/test_evaluations.py tests/test_api.py -q` → PASS.

### Task 3: Dashboard folder upload + grid

**Files:** Modify `dashboard/evaluations.html`; Test `tests/test_dashboard_js.py` (+ `tests/dashboard_helpers.test.mjs`)

**Produces (pure block between `// <pure-helpers>` and `// </pure-helpers>`):**
- `groupFolderFiles(files) -> [{folder, files, label|null, reason|null}]` — files have `webkitRelativePath`; group by immediate parent folder name; keep audio extensions only; drop groups with no audio; label from `^(real|fake)_[a-z0-9][a-z0-9_.-]*$` and ≤ 80 chars, else `reason`.
- `planFolder(folder, batches) -> {action: "skip"|"reuse"|"create", batch_id?}` — any batch with `source === folder` in complete/complete_with_errors/queued/running → skip; `uploading` → reuse; else create.
- `cellClass(cell) -> "weak"|"ok"|"empty"`.

- [ ] Node test: groups `stress_set/fake_hausa__whatsapp/a.ogg`, ignores `stress_set/manifest.csv`, rejects `hausa/x.wav` with a reason; planFolder cases skip/reuse/create; cellClass. Pytest wrapper runs `node --test` (skip if node missing).
- [ ] Run → FAIL.
- [ ] Implement helpers, folder card (picker with `webkitdirectory`, folder table with checkboxes, Upload button, progress in its own status line, per-folder errors continue), grid card (loaded in `refreshAll` via `/weak-spots`, `/batches?limit=1000`; cells clickable → `openBatch`).
- [ ] Run Node test + full `pytest -q` → PASS. Manually load the page against a local API to confirm it renders.
