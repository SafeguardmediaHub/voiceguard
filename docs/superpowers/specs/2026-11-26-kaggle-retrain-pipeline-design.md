# Kaggle Retrain Pipeline — Design

Date: 2026-11-26 · Status: draft for approval

## Intent

The operator cannot train locally (no GPU). The internal evaluation dashboard
(`/admin/evaluations`) already turns missed / false-positive clips into a curated
**dataset revision** and exports it as a zip. What is missing is the other half:
a Kaggle notebook that takes that zip and produces an improved model bundle —
or an honest "rejected, keep the current model" — **without the operator ever
editing code between runs**.

"Always works" means, in priority order:

1. **Never ships a worse model.** A candidate that regresses on the old test set
   is rejected automatically, however well it learned the new clips. (The V9
   AASIST collapse came from retraining on a narrow dataset; this must not recur.)
2. **Fails early and in plain English.** Missing dataset, no GPU, empty export,
   checksum mismatch → stop in the first minute with a message saying what to fix.
3. **Survives Kaggle.** Session timeouts and restarts don't lose finished stages.
4. **No code edits.** One config cell; the operator sets the export dataset name
   and (optionally) a version label. Everything else is discovered.

## Goals

- One Kaggle notebook: `retrain/voiceguard_retrain.ipynb`, plus the logic in
  `retrain/vg_retrain.py` (pure, unit-tested locally on CPU) and
  `retrain/vg_score.py` (torch; reuses `detector.py` rather than re-implementing
  models). The folder is `retrain/`, not `kaggle/`, because Kaggle images ship a
  `kaggle` Python package that the name would shadow. The notebook cells are thin
  calls into the modules. Repo code reaches Kaggle as a `voiceguard-code` dataset
  built by `retrain/build_code_dataset.py` (a `git archive` of tracked files, no weights).
- Because the Wav2Vec2 base is frozen, each chunk's pooled 768-d embedding is
  computed once and cached; the head trains on cached features (minutes, not hours).
- Input: a dashboard dataset-revision export + the current production bundle.
- Output: `/kaggle/working/out/<new_version>/` containing a complete 7-file bundle
  and `bundle.json`, zipped as `<new_version>.zip`, plus `report.md` / `report.json`.
- The bundle drops into the existing flow unchanged:
  `bundle_registry.py register` → `promote --actor ...` (with its health gate) → CI.

## Non-goals

- No AASIST, RawNet3 or LCNN training (approach A; see Approaches).
- No automatic promotion or deployment. The notebook never touches production.
- No change to `detector.py`, the dashboard, or the bundle format.
- No cascade-threshold or verdict-threshold tuning (copied from the base bundle).

## Anti-goals (would be a failure even if it "works")

- Training only on the new clips (catastrophic forgetting).
- Using `heldout.json` for anything except the final gate.
- A notebook that silently trains on a fraction of the data because files were
  missing, and reports success.
- A bundle the server cannot load (wrong checkpoint keys / feature names).

## Approaches considered

| | What | Trade-off |
|---|---|---|
| **A (chosen)** | Fine-tune the Wav2Vec2 classifier head (base frozen) from the production weights on new clips + replay of the original training data; refit XGBoost fusion + logistic calibration; gate; package. | ~1–2 h on a T4. Targets the real lever: the fusion is ~95% Wav2Vec2 (`hybrid_ensemble_config.json` xgb_weights 0.95), and dashboard misses track w2v < 50%. Small trainable head → low risk. |
| B | A + AASIST fine-tune + LCNN re-distillation | 4–6 h, ~3× the failure points; LCNN re-distillation needs teacher scores over the full set. The October diagnosis showed LCNN was not causing misses. |
| C | Fusion/calibration refit only | ~20 min, but cannot fix clips that all three sub-models already score as real — most current misses. |

Operator picked **A** on 2026-11-26.

## Inputs (Kaggle datasets attached to the notebook)

| Input | Contents | How found |
|---|---|---|
| Dashboard export | the unzipped `voiceguard_<name>_<revision>.zip`: `train.json`, `validation.json`, `heldout.json`, `dataset_revision.json`, `audio/<split>/...` | the one dataset under `/kaggle/input` containing `dataset_revision.json` (or the name in the config cell if several) |
| Production bundle | `model_store/<active>/` uploaded as a Kaggle dataset (7 files + `bundle.json`) | the dataset containing `bundle.json` with all 7 files |
| `voiceguard-v8-artefacts` | `train_v8_fresh.json`, `val_v8_fresh.json` | by filename |
| Replay audio | datasets from `abdallamohamed312`, `vedant2022`, `michaelologungbara` referenced by the v8 manifests | by path remapping (below) |

**Path remapping.** The v8 manifests hard-code `/kaggle/input/datasets/<owner>/<slug>/...`.
Kaggle mounts datasets at either that path or `/kaggle/input/<slug>/...` depending
on how they were added. The loader tries the path as-is, then with
`datasets/<owner>/` removed, and records which rule worked. No manual editing.

One-time operator setup (documented in the notebook's first markdown cell):
upload the production bundle folder as a private Kaggle dataset once, and again
after each promotion; upload `voiceguard-code.zip` once, and again whenever
`detector.py` or `retrain/` changes.

## Pipeline stages

Each stage writes its output and a `stage_<n>.done` marker to
`/kaggle/working/state/`; re-running the notebook skips completed stages whose
inputs (by SHA-256) are unchanged. A `FORCE_RESTART = False` config flag clears state.

0. **Preflight** (≤1 min, stops on any failure with a plain-English fix):
   GPU present; all inputs found; base bundle `bundle.json` hashes verify against
   its files; export manifests parse; every export file exists and matches its
   `sha256`; labels ∈ {0,1}; split counts printed. Requirements: export `train`
   has ≥10 clips; the old manifests resolve ≥90% of their files (else stop and
   name the missing dataset). **Auto-holdout:** if `heldout` has < 10 clips, move
   ~20% of the export's `train` clips into `heldout`, stratified by source and
   label (at least 1 per source where a source has ≥ 3 clips), deterministically
   by SHA-256 so a re-run picks the same clips. The report lists the moved clips
   and states that the held-out check used auto-selected clips. If even after
   this `heldout` has 0 fakes, stop: nothing can show the model improved.
1. **Build training set.** New `train.json` clips + a replay sample from
   `train_v8_fresh.json`, stratified by source, at **4 replay : 1 new** (capped
   at the full v8 train set), seed 42. New clips get `source = "new_<source>"`
   so the report can break them out.
2. **Baseline scores.** Score with the **base** bundle's three sub-models:
   the old test set, the new `validation` and `heldout` splits, and the training
   set. Cache per-clip `[aasist, wav2vec2, rawnet3]` scores. AASIST and RawNet3
   scores are reused unchanged in stage 4 (those models don't change).
3. **Fine-tune Wav2Vec2 head.** `Wav2VecClassifier` exactly as in
   `retrain_wav2vec_v9.py` (frozen `facebook/wav2vec2-base`, head
   `classifier.{0,3,6}`), initialised from the base bundle's `wav2vec.pt`.
   Conservative defaults: lr 5e-5, ≤10 epochs, early stopping on the new
   `validation` split + a fixed slice of the old test set (see Gate data split),
   class-balanced loss. Saves `{"model": state_dict, ...}` — the key
   `detector.py` reads.
4. **Refit fusion + calibration.** Re-score Wav2Vec2 on all sets with the
   fine-tuned head. Fit XGBoost with the params in `refit_ensemble_v9.py`
   (`max_depth 4, eta 0.1, subsample 0.8, min_child_weight 5, seed 42`,
   `feature_names ["aasist","wav2vec2","rawnet3"]`) on the training-set
   scores; fit `LogisticRegression` calibration on the **calibration half** of
   the old test set + new `validation`. Write `xgb.json` (must load via
   `XGBClassifier().load_model`) and `cal.json` (`{"coef","intercept"}`).
5. **Gate** (below). Pass → stage 6. Fail → write the report and stop; no bundle.
6. **Package.** Copy `aasist.pt`, `rawnet.pt`, `lcnn.pt`, `thresholds.json`
   from the base bundle byte-for-byte; add new `wav2vec.pt`, `xgb.json`,
   `cal.json`. Write `bundle.json` = base `bundle.json` with new `version`,
   `notes` (export revision id + gate summary), `created_at`, recomputed
   `files` hashes, `parent_version`, `dataset_revision`. Cascade, smoke_check
   and verdict_thresholds carried over unchanged. Run a load-and-score smoke
   test of the new bundle in-notebook (same feature order and peak-normalised
   4 s chunks as `detector.ensemble_score_variants`). Zip.

## Gate

Scoring uses ensemble probability per clip (mean over peak-normalised 4 s
chunks, the stage-2 path). Verdict mapping uses the base bundle's
`verdict_thresholds`; "caught" follows `evaluations.sample_outcome`
(REVIEW and above counts as fake).

**Gate data split.** The old test set (`val_v8_fresh.json`, 1,200 clips) is
split once, deterministically by path hash, into a *calibration half* (used in
stages 3–4) and a *gate half* (used only here). `heldout.json` is used only here.

Candidate must satisfy all:

| Check | Rule (defaults, config-cell overridable) |
|---|---|
| Old test set, gate half | ensemble EER no worse than base + 1.0 pp |
| Old test set, per source | no fake source's catch rate drops > 5 pp; no real source's FP rate rises > 5 pp |
| New `heldout` | catch rate on fakes ≥ base; FP rate on reals ≤ base + 5 pp |
| Improvement | at least one of: heldout fake catch +≥1 clip, or heldout EER improves. Otherwise "no improvement — keep current" (not an error) |
| Health | Wav2Vec2 output spread on the gate half ≥ 0.05 (same collapse floor as `submodel_health.py`) |

Thresholds are the defaults; the operator may relax them only via the config
cell, and any non-default value is printed in the report and in `bundle.json`
`notes`.

## Report

`report.md` (human) and `report.json` (machine), always written, pass or fail:
inputs and their hashes, replay ratio and counts, path-remap rule used, files
skipped (with reasons), training curve, base vs candidate table per source for
both test sets, each gate check with value / limit / pass-fail, final decision,
and the exact next commands:

```
python bundle_registry.py register <path-to-unzipped-bundle>
python bundle_registry.py promote <version> --actor "firstname.lastname" --reason "..."
```

## Version naming

Default `<base_version>-r<revision_id[:6]>` (e.g. `v9i-r3f9a1c`), overridable in
the config cell. Never reuses an existing version name in the base bundle's
dataset.

## Testing

- `tests/test_vg_retrain.py` (local, CPU, no network): path remapping; export
  parsing and checksum failure; replay stratification and ratio; gate logic on
  synthetic score tables (pass, regression fail, no-improvement); bundle.json
  assembly + hash recompute; XGB model round-trips through `XGBClassifier.load_model`.
- Heavy stages (Wav2Vec2 forward) are behind a `scorer` interface so tests inject
  a fake scorer.
- One dry-run on Kaggle (`DRY_RUN = True`: 50 replay clips, 1 epoch) before the
  first real run.

## Decided by the operator

- Approach A.
- Runs on Kaggle GPU; input is the dashboard dataset-revision export.
- Original training data (`voiceguard-v8-artefacts` + referenced datasets) stays
  on Kaggle and is replayed.
- When an export has fewer than 10 held-out clips, set ~20% of its training
  clips aside automatically (not refuse, not gate on the old set alone).

## Addendum 2026-11-27 — optional AASIST fine-tune (approved)

**Why:** be able to improve AASIST too if it becomes the weak member, without a
second tool. Today the fusion gives AASIST ~3% weight because it over-flags real
podcast audio; a better AASIST only pays off through the fusion refit.

- **Per-run switch** in the config cell: `TRAIN = ["wav2vec"]` (default),
  `["aasist"]`, or `["wav2vec", "aasist"]`. Anything else → PreflightError.
  Recorded in the report and in bundle.json (`retrain.models`).
- **Fine-tune only, never from scratch** (from-scratch is what collapsed V9
  AASIST; that remains `docs/AASIST-V9-retrain-recipe.md`, out of scope).
  Recipe from `fewshot_adapt.py`: start from the production `aasist.pt`
  (detector's `AASIST` class); freeze `sinc`, `sinc_bn`, `res_blocks[0..3]`
  (frozen BatchNorms kept in eval mode); train `res_blocks[4,5]`, `gat1`, `gat2`,
  `classifier`. Loss = class-balanced CE on all training chunks + KL distillation
  (T = 3, weight 0.6) against a frozen copy of the original on replay chunks.
  Defaults lr 1e-5, ≤ 8 epochs, batch 16, early stop on val EER (new validation +
  calibration half), patience 3. Dry run: 1 epoch.
- **Waveform cache:** when AASIST is selected, the peak-normalised 4 s chunks are
  stored once (float16 memmap on /kaggle/working, ~2 GB for ~5k clips × 3 chunks)
  so epochs don't re-decode audio.
- **After training:** every row's AASIST score is recomputed with the candidate;
  fusion refit uses candidate AASIST and/or candidate Wav2Vec2 (base scores for
  the member not trained). Gate unchanged, plus an AASIST collapse check
  (output std on the gate half ≥ `min_spread`) whenever AASIST was trained.
- **Bundle:** replaced files = trained members (`aasist.pt` saved as
  `{"model": state_dict, ...}`, the key detector.py reads) + `xgb.json` +
  `cal.json`; everything else copied byte-for-byte.
- Not in scope: RawNet3, LCNN, from-scratch training.

## Builder's calls (stated, correctable)

- Replay ratio 4:1, lr 5e-5, ≤10 epochs, gate margins above.
- Splitting `val_v8_fresh` into calibration/gate halves (avoids calibrating on
  the data that judges the result).
- Notebook + module layout under `kaggle/`.
- XGBoost fit on training-set scores, matching `refit_ensemble_v9.py`.
- **Wav2Vec2 without internet:** the bundle's `wav2vec.pt` (~378 MB) holds the
  full base weights, so the model is built from a bundled `facebook/wav2vec2-base`
  config and loaded from that file; `from_pretrained` is only a fallback. The
  notebook then runs with Kaggle's Internet toggle off.
- **De-duplication:** export clips whose SHA-256 matches a v8 replay/test file
  are dropped from replay and the old test set, so no clip is both trained on
  and judged.
- **Decoding:** preflight decodes every export clip; any that fail stop the run
  with their filenames (they are hand-curated, so a failure is a real problem).
  Replay files that fail are skipped and counted, subject to the ≥90% rule.
- **Held-out scoring fidelity:** the new `heldout` split is scored through the
  real cascade (LCNN screener at the bundle's `cascade.low_thresh`/`high_thresh`
  then ensemble, `cw_score`-style aggregation), replicating `detector.py`, so
  "caught" means what it means on the dashboard. The 1,200-clip old test set
  uses the faster ensemble-only path; both base and candidate use the same path,
  so the comparison is fair.
