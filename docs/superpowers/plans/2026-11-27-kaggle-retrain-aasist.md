# Kaggle Retrain — Optional AASIST Fine-tune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A per-run `TRAIN` switch so the existing Kaggle retrain notebook can fine-tune Wav2Vec2's head, AASIST, or both, behind the same gate.

**Architecture:** `Config.train_models` selects members. AASIST trains end-to-end on GPU from a float16 memmap of peak-normalised 4 s chunks (decoded once), with sinc + first 4 ResBlocks frozen and KL distillation to a frozen copy on replay chunks (recipe from `fewshot_adapt.py`). After training, candidate AASIST scores replace base AASIST scores in the fusion refit, old-test scoring and a new collapse check. Bundle replaces only trained members + fusion.

**Tech Stack:** as the base plan (torch, xgboost, sklearn, pytest).

**Spec:** `docs/superpowers/specs/2026-11-26-kaggle-retrain-pipeline-design.md` — "Addendum 2026-11-27".

## Global Constraints

- `Config.train_models: tuple = ("wav2vec",)`; allowed values `"wav2vec"`, `"aasist"`; non-empty, no duplicates; else PreflightError.
- AASIST fine-tune: freeze `sinc`, `sinc_bn`, `res_blocks[0..3]` (their BatchNorms in eval mode during training); train `res_blocks[4]`, `res_blocks[5]`, `gat1`, `gat2`, `classifier`. Loss = class-balanced CE on all training chunks + 0.6 × KL(T=3) to frozen teacher on replay chunks. lr 1e-5 (`Config.aasist_lr`), ≤ 8 epochs (`Config.aasist_max_epochs`), batch 16, patience 3 on val EER; dry run 1 epoch.
- `aasist.pt` saved as `{"model": state_dict, "epoch", "best_eer"}` (detector reads `"model"`).
- Chunking/normalisation identical to `vg_score.chunks` + `extract` (50% overlap, ≤3 chunks, per-chunk peak-normalise).
- Gate gains `aasist_spread` (std of candidate AASIST chunk scores on gate half ≥ `min_spread`) only when AASIST trained.
- Bundle new files = trained members ∪ {`xgb.json`, `cal.json`}; all other bundle files copied byte-for-byte. `bundle.json` `retrain.models` lists trained members.
- No commits, no staging (operator preference).

## Review Focus

1. Chunk order/count mismatch between feature cache and wave cache for the same clip → candidate AASIST scores misaligned with W2V/RawNet features (Task 2 test `test_wave_cache_chunks_match_feature_chunks`).
2. Frozen BatchNorm drifting because `model.train()` re-enables it (Task 2 test `test_freeze_keeps_frozen_bn_stats`).
3. Wave cache interrupted mid-write then resumed → no duplicated/missing rows (Task 2 test `test_wave_cache_resumes`).
4. `TRAIN=["aasist"]` only → wav2vec.pt byte-identical to base, fusion uses base W2V scores (Task 3 test `test_pipeline_aasist_only_keeps_base_wav2vec`).
5. Changing `TRAIN` between runs reuses no stale stage (fingerprint includes it via `non_defaults`) (Task 3 test `test_pipeline_switching_train_models_reruns`).

---

### Task 1: Config switch, gate check, flexible bundle files

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces — Produces:**
- `Config.train_models`, `Config.aasist_lr = 1e-5`, `Config.aasist_max_epochs = 8`; `validate_train_models(cfg) -> tuple` (raises PreflightError: "TRAIN must be a list from ['wav2vec', 'aasist'] …").
- `evaluate_gate`: if `cand` has key `"aasist_gate_scores"`, adds check `"aasist_spread"`.
- `assemble_bundle(base_dir, new_files, …)`: `new_files` must contain `xgb.json`, `cal.json` and ≥1 of `wav2vec.pt`, `aasist.pt`, nothing else; copies every other `BUNDLE_FILES` member from base.
- `finalize_bundle(..., models: tuple)` writes `retrain.models`.

- [ ] Step 1: tests `test_validate_train_models` (default ok; `("aasist","wav2vec")` ok; `()`, `("rawnet",)`, `("aasist","aasist")` raise), `test_gate_aasist_spread_only_when_trained`, `test_assemble_bundle_aasist_only` (wav2vec.pt byte-identical to base, aasist.pt new), `test_assemble_bundle_rejects_no_member`, `test_finalize_records_models`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run `pytest tests/test_vg_retrain.py -q` → PASS.

### Task 2: AASIST training primitives (vg_score)

**Files:** Modify `retrain/vg_score.py`; Test `tests/test_vg_score.py`

**Interfaces — Produces:**
- `freeze_for_adaptation(model) -> None` — requires_grad per Global Constraints.
- `set_train_mode(model) -> None` — `model.train()` then frozen submodules (`sinc`, `sinc_bn`, `res_blocks[0..3]`) back to `.eval()`.
- `class WaveCache(dir_path: str, chunk: int)` — `.add(path, chunk_list)`, `.has(path)`, `.get(path) -> np.ndarray (n, chunk) float32`, `.index -> dict path -> (start, n)`; storage `waves.f16` (append-only raw float16) + `index.json` written after each add batch; resumable.
- `cache_waves(rows, cache: WaveCache, chunk: int, skipped: list) -> None` — `load_wav` → `chunks` → per-chunk peak-normalise → add; undecodable replay/old rows skipped, export rows raise.
- `finetune_aasist(model, cache, train: list[tuple[str,int,bool]], val: list[tuple[str,int]], cfg, device) -> tuple[dict, list[dict]]` — train items = (path, label, is_replay); per-chunk samples; returns best state + history `[{"epoch","train_loss","val_eer"}]`.
- `aasist_chunk_scores(model, cache, paths, device) -> dict[str, list[float]]` — softmax[:,1] per chunk, eval mode.
- `chunk_probs/ensemble_clip_score(feats, w2v_scores, fusion, aasist_scores=None)` — use `aasist_scores` per chunk when given, else `f.aasist`.
- `VgScorer` adds: `cache_waves(rows, wave_dir, skipped)`, `finetune_aasist(bundle_dir, wave_dir, train, val, cfg)`, `aasist_scores(state, wave_dir, paths)`, `save_aasist(state, path, meta)`, `load_aasist_state(path)`; builds the model with `self._detector(...).AASIST`.

- [ ] Step 1: tests with a tiny fake model exposing `sinc, sinc_bn, res_blocks (6), gat1, gat2, classifier` — `test_freeze_for_adaptation_trainable_set`, `test_freeze_keeps_frozen_bn_stats` (running_mean of `sinc_bn` unchanged after one training epoch), `test_wave_cache_roundtrip_and_resumes` (named `test_wave_cache_resumes`), `test_wave_cache_chunks_match_feature_chunks` (same count/order as `chunks`, each chunk peak 1.0), `test_finetune_aasist_learns_separable` (val EER drops), `test_finetune_aasist_dry_run_one_epoch`, `test_clip_score_uses_candidate_aasist`.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run `pytest tests/test_vg_score.py -q` → PASS.

### Task 3: Pipeline wiring

**Files:** Modify `retrain/vg_retrain.py` (`run_pipeline`); Test `tests/test_vg_retrain.py` (extend `FakeScorer`)

**Interfaces — Consumes:** Task 1–2. Stages added when `"aasist"` selected: `waves`, `finetune_aasist`, then fusion uses candidate AASIST; `finetune` (W2V) runs only when `"wav2vec"` selected (else candidate W2V = base `w2v_base`, bundle keeps base wav2vec.pt). Report gets `models` and `history_aasist`.

- [ ] Step 1: tests `test_pipeline_aasist_only_keeps_base_wav2vec`, `test_pipeline_both_models_replaces_both`, `test_pipeline_switching_train_models_reruns`, `test_pipeline_invalid_train_models_stops`, `test_pipeline_aasist_collapse_rejects` (fake candidate AASIST constant → reject on `aasist_spread`).
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run `pytest tests/test_vg_retrain.py tests/test_vg_score.py -q` and `VOICEGUARD_CI_FAST=1 pytest -q` → all PASS.

### Task 4: Notebook switch + runbook

**Files:** Modify `retrain/voiceguard_retrain.ipynb`, `docs/RUNBOOK-kaggle-retrain.md`; Test `tests/test_vg_retrain.py`

- [ ] Step 1: test `test_notebook_has_train_switch` (config cell defines `TRAIN = ["wav2vec"]`; run cell passes `train_models=tuple(TRAIN)`; all cells compile).
- [ ] Step 2: FAIL → edit notebook (via a script file, not shell-escaped strings) + runbook section "Choosing what to train" → PASS.
