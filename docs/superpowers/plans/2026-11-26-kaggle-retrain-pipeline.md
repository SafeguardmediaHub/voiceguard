# Kaggle Retrain Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Kaggle notebook that turns a dashboard dataset-revision export into a gated, registry-ready model bundle (new Wav2Vec2 head + refit fusion/calibration), or an honest rejection report.

**Architecture:** Pure logic (discovery, export validation, data assembly, gate, bundle assembly, report, stage state) lives in `retrain/vg_retrain.py` and is tested locally on CPU. Torch work lives in `retrain/vg_score.py` and reuses `detector.py` itself (imported with the base bundle forced) rather than re-implementing models. Because the Wav2Vec2 base is frozen, pooled 768-d embeddings are computed once per chunk and cached; the head trains on cached features. Held-out clips are scored end-to-end through `detector.detect()` in a subprocess per bundle. The notebook is thin cells calling `vg_retrain.run_pipeline(cfg)`.

**Tech Stack:** Python 3.12, torch/torchaudio, transformers (Wav2Vec2), xgboost, scikit-learn, pytest. Kaggle T4 runtime.

**Spec:** `docs/superpowers/specs/2026-11-26-kaggle-retrain-pipeline-design.md`

## Global Constraints

- No changes to `detector.py`, `api.py`, `evaluations.py`, or the bundle format.
- Bundle = exactly the 7 files in `bundle_registry.BUNDLE_FILES` + `bundle.json`; write it with `bundle_registry.write_manifest`.
- Copied byte-for-byte from base: `aasist.pt`, `rawnet.pt`, `lcnn.pt`, `thresholds.json`. New: `wav2vec.pt`, `xgb.json`, `cal.json`.
- `wav2vec.pt` = `{"model": full_state_dict, "epoch": int, "best_eer": float, "val_auc": float}` with all 217 keys (base `wav2vec.*` unchanged + `classifier.{0,3,6}.{weight,bias}`).
- XGBoost: `feature_names ["aasist","wav2vec2","rawnet3"]`, params `max_depth 4, eta 0.1, subsample 0.8, colsample_bytree 1.0, min_child_weight 5, seed 42, objective binary:logistic`; must load via `xgboost.XGBClassifier().load_model`.
- `cal.json` = `{"coef": float, "intercept": float}`; `P = sigmoid(coef * xgb_prob + intercept)`.
- Ensemble input = peak-normalised 4 s chunks (`detector.CHUNK = 64000` @ 16 kHz); clip score = `detector.cw_score` of chunk scores.
- Replay 4 : 1 new, stratified by source, seed 42; capped at the full v8 train set.
- Auto-holdout when export `heldout` < 10: move ~20% of `train`, stratified by (source, label), ≥1 per source with ≥3 clips, deterministic by SHA-256; stop if 0 fakes remain in heldout.
- Old test set (`val_v8_fresh.json`) split deterministically by `sha256(path)` parity into calibration half / gate half.
- Gate defaults: gate-half EER ≤ base + 1.0 pp; per-source fake catch drop ≤ 5 pp; per-source real FP rise ≤ 5 pp; heldout fake catch ≥ base; heldout real FP ≤ base + 5 pp; improvement = heldout caught fakes +≥1 or heldout EER lower; Wav2Vec2 spread on gate half ≥ 0.05. "Caught" = score ≥ base `verdict_thresholds.to_review` (old set) or `evaluations.sample_outcome` (heldout).
- Version default `<base_version>-r<revision_id[:6]>`.
- Head fine-tune defaults: lr 5e-5, ≤10 epochs, early stop on new `validation` + calibration half, class-balanced CE.
- Operator preference: **stage files, never commit** (`git add` only).

## Review Focus

1. Kaggle mounts a dataset at `/kaggle/input/<slug>/` instead of `/kaggle/input/datasets/<owner>/<slug>/` → paths still resolve (Task 1 test `test_remap_strips_owner_prefix`).
2. Export unzipped one level deeper (Kaggle often nests `name/name/…`) → found anyway (Task 1 test `test_find_inputs_nested_export`).
3. Export clip is `.m4a`/`.mp3` that torchaudio can't open → decoded via ffmpeg like `detector.detect`, or a named preflight failure, never a silent zero tensor (Task 7 test `test_load_wav_raises_on_undecodable`).
4. `detector` import fails on Kaggle for a missing package → preflight names the module in plain English before any long stage (Task 8 test `test_detector_preflight_reports_missing_module`).
5. Session restarted after stage 3 → re-run resumes at stage 4 and produces identical output (Task 4 test `test_stage_skipped_when_inputs_unchanged`; Task 10 test `test_pipeline_resume_skips_done_stages`).

---

### Task 1: Config, input discovery and path remapping

**Files:**
- Create: `retrain/__init__.py` (empty), `retrain/vg_retrain.py`
- Test: `tests/test_vg_retrain.py`

**Interfaces:**
- Produces:
  - `class PreflightError(Exception)` — message is the plain-English fix shown to the operator.
  - `@dataclass Config`: `export_name: str|None=None`, `version: str|None=None`, `input_root: str="/kaggle/input"`, `work_dir: str="/kaggle/working"`, `dry_run: bool=False`, `force_restart: bool=False`, `replay_ratio: int=4`, `lr: float=5e-5`, `max_epochs: int=10`, `gate: dict` (defaults from Global Constraints, keys `eer_pp, src_catch_pp, src_fp_pp, heldout_fp_pp, min_spread`), method `non_defaults() -> dict`.
  - `@dataclass Inputs`: `export_dir, bundle_dir, v8_dir: str`.
  - `find_inputs(cfg: Config) -> Inputs` — export = dir containing `dataset_revision.json` (if several, the one whose path contains `cfg.export_name`, else PreflightError listing them); bundle = dir containing `bundle.json` + all 7 files; v8 = dir containing `train_v8_fresh.json` and `val_v8_fresh.json`. Search depth ≤ 4.
  - `remap_path(path: str, input_root: str) -> tuple[str|None, str]` → (existing path or None, rule name `"as-is"|"strip-owner"|"missing"`).

- [ ] **Step 1: Write failing tests** — `test_remap_as_is`, `test_remap_strips_owner_prefix` (file at `<root>/slug/x.wav`, manifest path `/kaggle/input/datasets/owner/slug/x.wav` → returns it with rule `"strip-owner"`), `test_remap_missing`, `test_find_inputs_nested_export` (export at `root/exp/exp/dataset_revision.json`), `test_find_inputs_two_exports_needs_name` (raises PreflightError mentioning both names), `test_find_inputs_bundle_missing_file` (PreflightError names the missing file), `test_config_non_defaults` (`Config(lr=1e-4).non_defaults() == {"lr": 1e-4}`). Build fixtures with `tmp_path`; rewrite the `/kaggle/input` prefix to `tmp_path` via `input_root`.
- [ ] **Step 2: Run** `pytest tests/test_vg_retrain.py -v` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** the interfaces above in `retrain/vg_retrain.py`. Module must import only stdlib + numpy at top level (it's in the fast CI tier).
- [ ] **Step 4: Run** `pytest tests/test_vg_retrain.py -v` — Expected: PASS.
- [ ] **Step 5: Stage** `git add retrain/__init__.py retrain/vg_retrain.py tests/test_vg_retrain.py`

### Task 2: Export loading, validation and auto-holdout

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces:**
- Produces:
  - `Row = dict` with keys `path, label (0|1), source, sha256, split ("train"|"validation"|"heldout"|"replay"|"old_cal"|"old_gate")`.
  - `load_export(export_dir: str) -> dict` → `{"revision": dict, "train": [Row], "validation": [Row], "heldout": [Row]}`. Resolves `path` relative to `export_dir`. Raises PreflightError on: missing manifest, `path` null (lists sample_ids), file missing, sha256 mismatch (lists filenames), label ∉ {0,1}, `train` < 10 rows.
  - `auto_holdout(export: dict, min_heldout: int=10, frac: float=0.2) -> tuple[dict, list[Row]]` — returns updated export and moved rows; no-op when heldout ≥ min_heldout. Raises PreflightError("…no fake clips available for the held-out check…") if heldout has 0 label-1 rows afterwards.

- [ ] **Step 1: Write failing tests** — `test_load_export_ok`, `test_load_export_sha_mismatch_names_file`, `test_load_export_null_path`, `test_load_export_too_few_train`, `test_auto_holdout_noop_when_enough`, `test_auto_holdout_moves_20pct_stratified` (30 train rows over sources a/b/c × labels → moved count 6, ≥1 per source, every moved row has `split=="heldout"`), `test_auto_holdout_deterministic` (two calls → identical moved sha lists), `test_auto_holdout_no_fakes_raises`.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.** Selection within each (source, label) group: sort by sha256, take `max(1 if len>=3 else 0, round(frac*len))` from the front.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Stage.**

### Task 3: Training-set and old-test assembly

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces:**
- Consumes: `remap_path`, `load_export` rows.
- Produces:
  - `load_v8(v8_dir: str, input_root: str) -> tuple[list[Row], list[Row], dict]` → (train rows, val rows, stats `{"resolved": n, "missing": n, "rules": Counter}`); rows get `sha256=None` (computed lazily, see below). Raises PreflightError if resolved < 90% of either manifest, naming the top missing dataset prefixes.
  - `split_old_test(val_rows: [Row]) -> tuple[list[Row], list[Row]]` → (cal half `split="old_cal"`, gate half `split="old_gate"`) by `int(sha256(path_str).hexdigest(),16) % 2`.
  - `dedupe(new_rows, other_rows, sha_fn) -> list[Row]` — drops rows from `other_rows` whose file sha256 matches any new row; `sha_fn(path)->str` injected (tests pass a dict lookup).
  - `sample_replay(v8_train: [Row], n_new: int, ratio: int, seed: int=42) -> list[Row]` — `split="replay"`, size `min(ratio*n_new, len(v8_train))`, proportional per source (each source ≥1 when present), deterministic.
  - New export rows get `source = "new_" + source`.

- [ ] **Step 1: Write failing tests** — `test_load_v8_below_90pct_raises`, `test_split_old_test_disjoint_and_stable`, `test_dedupe_drops_shared_sha`, `test_sample_replay_ratio_and_cap` (n_new=10, ratio 4 → 40; n_new=10000 → len(v8_train)), `test_sample_replay_stratified` (every source present), `test_new_rows_prefixed`.
- [ ] **Step 2–4:** run (FAIL) → implement → run (PASS).
- [ ] **Step 5: Stage.**

### Task 4: Stage state (resume after a Kaggle restart)

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces:**
- Produces: `class StageState(state_dir: str, force_restart: bool=False)` with `fingerprint(*objs) -> str` (sha256 of `json.dumps(obj, sort_keys=True, default=str)`), `is_done(name: str, fp: str) -> bool`, `mark_done(name: str, fp: str, outputs: dict) -> None`, `outputs(name) -> dict`. Marker file `state/<name>.done` holds `{"fp":…, "outputs":…}`. `force_restart=True` deletes `state_dir` on construction.

- [ ] **Step 1: Write failing tests** — `test_stage_skipped_when_inputs_unchanged`, `test_stage_rerun_when_fp_changes`, `test_force_restart_clears`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Stage.**

### Task 5: Metrics and the gate

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces:**
- Produces:
  - `compute_eer(scores: list[float], labels: list[int]) -> float` (percent, 0–100; use sklearn `roc_curve`, EER at `argmin |fnr-fpr|`; import sklearn inside the function).
  - `per_source_rates(rows: list[dict], threshold: float) -> dict[str, dict]` — rows carry `source, label, score`; fake sources → `{"kind":"fake","n":…, "catch": %}`, real → `{"kind":"real","n":…, "fp": %}`.
  - `heldout_counts(rows) -> dict` — rows carry `label, caught (bool)` → `{"fake_n","fake_caught","real_n","real_fp","eer"}` (eer from `score`).
  - `@dataclass GateResult`: `passed: bool`, `improved: bool`, `checks: list[dict]` (each `{"name","value","limit","ok"}`), `decision: str` ∈ `"ship"|"reject"|"no_improvement"`.
  - `evaluate_gate(base: dict, cand: dict, cfg: Config) -> GateResult` where each of base/cand = `{"old_gate": [rows with score], "heldout": [rows with score, caught], "w2v_gate_scores": [float], "to_review": float}`. Decision: any failed check → `"reject"`; all ok but not improved → `"no_improvement"`; else `"ship"`. Spread = `float(np.std(w2v_gate_scores))`, the same definition as `scripts/submodel_health.py:306`.

- [ ] **Step 1: Write failing tests** with synthetic score tables — `test_gate_ship`, `test_gate_rejects_eer_regression` (cand EER base+1.5 → reject, check `"old_gate_eer"` not ok), `test_gate_rejects_source_catch_drop` (one fake source −6 pp), `test_gate_rejects_real_fp_rise`, `test_gate_rejects_heldout_catch_drop`, `test_gate_no_improvement` (identical base/cand → `"no_improvement"`), `test_gate_rejects_collapsed_w2v` (constant scores), `test_gate_uses_cfg_overrides` (`Config(gate={**defaults,"eer_pp":2.0})` turns the 1.5 pp case into ship).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Stage.**

### Task 6: Bundle assembly and report

**Files:** Modify `retrain/vg_retrain.py`; Test `tests/test_vg_retrain.py`

**Interfaces:**
- Consumes: `bundle_registry.write_manifest(bundle_dir, meta)`, `bundle_registry.Registry`.
- Produces:
  - `make_version(base_version: str, revision_id: str, override: str|None) -> str` — raises PreflightError if the result equals `base_version`.
  - `assemble_bundle(base_dir: str, new_files: dict[str,str], out_root: str, version: str, meta_extra: dict) -> str` — copies the 4 base files, copies `new_files` (`{"wav2vec.pt": path, "xgb.json": path, "cal.json": path}`), builds meta = base `bundle.json` minus `files`/`created_at`, overriding `version`, `created_at`, adding `parent_version`, `dataset_revision`, `notes`; calls `write_manifest`; zips to `<out_root>/<version>.zip`; returns bundle dir. Raises if `new_files` keys ≠ those 3.
  - `write_report(path_md: str, path_json: str, report: dict) -> None` — report dict keys: `inputs, counts, remap, skipped, moved_to_heldout, history, base_vs_cand, gate (GateResult as dict), decision, non_default_config, next_commands`. `next_commands` (ship only) = the two lines from the spec with `<version>` filled in.

- [ ] **Step 1: Write failing tests** — `test_assemble_bundle_registers_clean` (fake 7 files in tmp base dir with a real `bundle.json` copied from `model_store/v9i/bundle.json` structure; after assembly `Registry(tmp_store).register(dir)` succeeds and `integrity_problems(version) == []`; cascade/smoke_check/verdict_thresholds equal base), `test_assemble_bundle_base_files_byte_identical`, `test_assemble_bundle_rejects_wrong_new_files`, `test_make_version_default_and_override`, `test_report_reject_has_no_next_commands`, `test_report_lists_non_defaults`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Read `bundle_registry.Registry.register` first for the exact constructor/args.
- [ ] **Step 5: Stage.**

### Task 7: Scoring helpers (detector reuse, offline Wav2Vec2, embedding cache)

**Files:**
- Create: `retrain/vg_score.py`, `retrain/wav2vec2-base-config.json` (copy of `~/.cache/huggingface/hub/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8/config.json`)
- Test: `tests/test_vg_score.py` (fast tier: uses fake detector objects, no weights)

**Interfaces:**
- Produces:
  - `patch_offline_wav2vec(config_path: str) -> None` — replaces `transformers.Wav2Vec2Model.from_pretrained` with a function that returns `Wav2Vec2Model(Wav2Vec2Config.from_json_file(config_path))` when the hub is unreachable (try original first with `local_files_only=True`; on any exception use config). Weights then come from the bundle via `load_state_dict`.
  - `import_detector_with_bundle(bundle_dir: str, work_dir: str) -> module` — creates `<work_dir>/store`, registers `bundle_dir` there with `bundle_registry.Registry`, sets `VOICEGUARD_MODEL_STORE` and `VOICEGUARD_FORCE_BUNDLE`, calls `patch_offline_wav2vec`, imports `detector`. Called once per process.
  - `load_wav(path: str) -> torch.Tensor` (1-D float, 16 kHz mono) — same decode as `detector.detect` (read lines ~865–935 and reuse its decode helper if one is factored out; otherwise ffmpeg subprocess to f32le 16 kHz mono). Raises `ValueError(f"cannot decode {path}")` — never returns zeros.
  - `chunks(wav: Tensor, max_chunks: int=3) -> list[Tensor]` — non-overlapping `detector.CHUNK` windows, last one zero-padded, at most `max_chunks`; clips shorter than one chunk padded.
  - `@dataclass ChunkFeats`: `aasist: float, rawnet: float, w2v_emb: np.ndarray (768,), w2v_base: float`.
  - `extract(det, wav_1d) -> ChunkFeats` — peak-normalise as `detector.cascade_score_chunk`; AASIST/RawNet softmax[:,1]; Wav2Vec2 pooled `last_hidden_state.mean(1)` from `det.wav2vec.wav2vec`, `w2v_base = softmax(det.wav2vec.classifier(emb))[1]`.
  - `extract_rows(det, rows, cache_path: str) -> dict[str, list[ChunkFeats]]` — keyed by row path, resumable (`np.savez` every 200 rows; skips cached), records undecodable replay rows in `skipped` (export rows re-raise).

- [ ] **Step 1: Write failing tests** — `test_chunks_count_and_padding`, `test_extract_peak_normalises` (fake det whose models record input max → 1.0), `test_extract_rows_resumes_from_cache` (second call invokes the fake model 0 times), `test_load_wav_raises_on_undecodable` (garbage bytes file), `test_patch_offline_wav2vec_builds_from_config` (monkeypatch original to raise; result has `config.hidden_size == 768`).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Stage.**

### Task 8: Head fine-tune, fusion refit, detector preflight and held-out scoring

**Files:** Modify `retrain/vg_score.py`; Create `retrain/heldout_worker.py`; Test `tests/test_vg_score.py`

**Interfaces:**
- Consumes: `ChunkFeats`, `Config`.
- Produces:
  - `finetune_head(base_state: dict, train: list[tuple[np.ndarray,int]], val: list[tuple[np.ndarray,int]], cfg: Config) -> tuple[dict, list[dict]]` — builds `nn.Sequential(Linear(768,256),ReLU,Dropout(.3),Linear(256,64),ReLU,Dropout(.15),Linear(64,2))`, loads `classifier.*` from `base_state`, AdamW lr `cfg.lr`, class-balanced CE, ≤ `cfg.max_epochs` (1 if `dry_run`), keeps best val EER, patience 3; returns full state dict (base `wav2vec.*` keys untouched + new `classifier.*`) and history `[{"epoch","train_loss","val_eer"}]`.
  - `head_scores(state: dict, embs: np.ndarray) -> np.ndarray` — softmax[:,1].
  - `fit_fusion(X: np.ndarray, y: np.ndarray, Xc: np.ndarray, yc: np.ndarray, out_dir: str) -> tuple[str, str]` — trains XGBoost per Global Constraints (`num_boost_round` as in `refit_ensemble_v9.py` — read and copy), saves `xgb.json`; fits `LogisticRegression(C=1.0, lbfgs, max_iter=1000)` on `xgb_prob(Xc)` → `cal.json`. Returns paths. Features are per **chunk** `[aasist, w2v, rawnet]`.
  - `ensemble_clip_score(feats: list[ChunkFeats], w2v_scores: list[float], xgb_path, cal: dict) -> float` — chunk prob via XGBClassifier + calibration, then `cw_score`.
  - `detector_preflight(code_root: str, bundle_dir: str, work_dir: str) -> None` — runs `python -c "import retrain.vg_score as s; s.import_detector_with_bundle(...)"` in a subprocess; on failure parses `ModuleNotFoundError: No module named 'X'` and raises `PreflightError(f"detector.py needs the Python package '{X}', which this Kaggle image lacks. Add it to the install cell.")`; other failures → PreflightError with the last 20 stderr lines.
  - `retrain/heldout_worker.py` CLI: `python -m retrain.heldout_worker --bundle DIR --work DIR --rows rows.json --out out.json` — imports detector with that bundle, for each row `r = detector.detect(path, audit=False)`, writes `{path, label, source, score: r["score"], verdict: r["verdict"], caught: evaluations.sample_outcome(label, "done", r)["predicted_label"] == 1}` (read `sample_outcome`'s signature/return to confirm keys).
  - `score_heldout(bundle_dir, rows, work_dir) -> list[dict]` — runs the worker in a subprocess and loads its output. Used for both base and candidate; the candidate run doubles as the end-to-end load test.

- [ ] **Step 1: Write failing tests** — `test_finetune_head_learns_separable` (synthetic 768-d, val EER after < before), `test_finetune_head_preserves_base_keys` (217-key state in → identical `wav2vec.*` tensors out), `test_fit_fusion_roundtrip` (`XGBClassifier().load_model(path)` works; `booster.feature_names == ["aasist","wav2vec2","rawnet3"]`; cal.json has `coef`,`intercept`), `test_ensemble_clip_score_matches_cw_score`, `test_detector_preflight_reports_missing_module` (point `code_root` at tmp dir with a `retrain/vg_score.py` stub that imports `nonexistent_pkg_xyz` → message contains `'nonexistent_pkg_xyz'`).
- [ ] **Step 2–4:** FAIL → implement → PASS. Fast tests must never import `detector`; any test needing real weights is marked `@pytest.mark.weights`. Do not add `test_vg_score.py` to `conftest.collect_ignore`.
- [ ] **Step 5: Stage.**

### Task 9: Pipeline orchestration

**Files:** Modify `retrain/vg_retrain.py` (add `run_pipeline`); Test `tests/test_vg_retrain.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `run_pipeline(cfg: Config, scorer=None) -> dict` (the report dict). `scorer` defaults to a `vg_score`-backed object exposing `preflight(inputs)`, `extract_rows(rows, cache)`, `finetune_head(...)`, `fit_fusion(...)`, `ensemble_clip_score(...)`, `score_heldout(bundle_dir, rows)`; tests pass a fake. Stages and their `StageState` names: `preflight`, `assemble`, `extract`, `finetune`, `fusion`, `gate`, `package`. Writes `<work_dir>/out/report.md|json` always; on `"ship"` also the bundle dir + zip. `dry_run`: replay capped at 50, old test halves capped at 50 each, 1 epoch, version suffix `-dryrun`.

- [ ] **Step 1: Write failing tests** — `test_pipeline_ship_end_to_end` (tiny fixtures + fake scorer where the candidate catches one more heldout fake → report decision `"ship"`, bundle zip exists, `Registry.register` succeeds), `test_pipeline_reject_writes_report_no_bundle`, `test_pipeline_resume_skips_done_stages` (second run: fake scorer's `extract_rows` call count 0, identical report gate checks), `test_pipeline_preflight_error_is_plain_english` (no export dataset → PreflightError message contains "Add the dashboard export"), `test_pipeline_dry_run_caps`, `test_pipeline_no_gpu_stops` (fake scorer reports no CUDA, `dry_run=False` → PreflightError containing "Accelerator" and "GPU T4"; with `dry_run=True` it continues on CPU).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Run the whole fast tier** `VOICEGUARD_CI_FAST=1 pytest -q` — Expected: all pass, no new skips.
- [ ] **Step 6: Stage.**

### Task 10: Notebook, code-dataset builder and operator docs

**Files:**
- Create: `retrain/voiceguard_retrain.ipynb`, `retrain/build_code_dataset.py`, `docs/RUNBOOK-kaggle-retrain.md`
- Test: `tests/test_vg_retrain.py` (`test_notebook_cells_are_thin`, `test_build_code_dataset_excludes_weights`)

**Interfaces:**
- `build_code_dataset.py`: `python retrain/build_code_dataset.py [--out voiceguard-code.zip]` → `git archive HEAD` zip of tracked files, excluding `model_store/**`, `models/**`, `*.pt`, and `tests/**` except `tests/golden_clips/**` (the bundle's smoke-check clip); prints size and the Kaggle upload instruction. Refuses if `git status --porcelain retrain/ detector.py` is non-empty (code dataset must match a commit) and prints the short SHA to name the dataset version.
- Notebook cells, in order:
  1. Markdown: what this does; one-time setup (upload `voiceguard-code.zip`, `model_store/<active>/` folder, keep `voiceguard-v8-artefacts` + the three replay datasets attached); per-run steps (download export from dashboard → upload as dataset → attach → set `EXPORT_NAME` → Run All); how to read the result.
  2. Config cell — the only one to edit: `EXPORT_NAME = None`, `VERSION = None`, `DRY_RUN = False`, `FORCE_RESTART = False`, commented gate overrides.
  3. Setup: locate code dataset under `/kaggle/input` (dir containing `retrain/vg_retrain.py`), copy to `/kaggle/working/code`, `sys.path.insert`, `pip install` only what `detector_preflight` reports missing (list starts empty).
  4. `report = vg_retrain.run_pipeline(Config(...))`.
  5. Display `report.md` with `IPython.display.Markdown`; print the zip path.
- `docs/RUNBOOK-kaggle-retrain.md`: the same steps for humans + troubleshooting table (each PreflightError message → fix) + after-Kaggle steps (download zip, unzip to `model_store/<version>`, `register`, `promote --actor`, `push`, CI deploy).

- [ ] **Step 1: Write failing tests** — `test_notebook_cells_are_thin` (load .ipynb JSON; every code cell ≤ 25 lines; exactly one cell contains `EXPORT_NAME =`), `test_build_code_dataset_excludes_weights` (run with `--out tmp`; zip has `detector.py`, `retrain/vg_retrain.py`, `bundle_registry.py`; no `.pt`, no `model_store/`).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Manual Kaggle dry run** (operator): upload datasets, `DRY_RUN = True`, Run All. Expected: finishes < 20 min with decision printed and `report.md` shown; any PreflightError message names its fix.
- [ ] **Step 6: Stage.**
