# Runbook — retraining VoiceGuard on Kaggle

Turns a dataset you curated on the evaluation dashboard into a new model bundle,
or an honest "keep the current model" report. Design:
`docs/superpowers/specs/2026-11-26-kaggle-retrain-pipeline-design.md`.

**What it changes:** only the Wav2Vec2 classifier head (base frozen) plus the
XGBoost fusion and its calibration. AASIST, RawNet3, the LCNN screener, the cascade
band and the verdict thresholds are copied unchanged from the production bundle.

**What it never does:** promote, deploy, or touch production. You do that, by hand,
after reading the report.

---

## One-time setup

| Kaggle input | How to make it | Refresh when |
|---|---|---|
| `voiceguard-code` | `python retrain/build_code_dataset.py` → upload `voiceguard-code.zip` as a dataset | `detector.py` or `retrain/` changes |
| Production bundle | upload the folder `model_store/<active version>/` (7 files + `bundle.json`) as a private dataset | after every promotion |
| `voiceguard-v8-artefacts` + In-the-Wild, Common Voice, conference-fake datasets | already on Kaggle | never |

Create a Kaggle notebook from `retrain/voiceguard_retrain.ipynb` (File → Import Notebook),
attach the inputs above, and set **Settings → Accelerator → GPU T4**.

## Every run

1. **Dashboard** (`/admin/evaluations`): review clips, mark them *approved for training*
   (Train / Validation) or *holdout only*, create a dataset, and **Download** the zip.
2. **Kaggle**: upload the zip as a new dataset and attach it to the notebook.
   Remove the previous export, or set `EXPORT_NAME` in the config cell.
3. First time with new inputs: set `DRY_RUN = True` and **Run All** (≈10–20 min).
   Fix anything it reports, then set `DRY_RUN = False` and **Run All** again.
4. Read the report at the bottom of the notebook.

If Kaggle restarts the session, just **Run All** again: finished stages are skipped.

## Choosing what to retrain (`TRAIN` in the config cell)

| `TRAIN` | What changes | Extra time |
|---|---|---|
| `["wav2vec"]` (default) | Wav2Vec2 classifier head + fusion | — |
| `["aasist"]` | AASIST (fine-tuned) + fusion; Wav2Vec2 kept as production | +30–60 min |
| `["wav2vec", "aasist"]` | both + fusion | +30–60 min |

**Not sure? Ask the dashboard.** The *What to retrain* card on `/admin/evaluations` sorts
every hard case by the model that caused it (for a set, a channel, or everything) and
suggests the `TRAIN` value, or tells you retraining won't help (e.g. the stage-1 screener
decided most misses). It needs at least 20 hard cases.

Start with the default: the fusion gives Wav2Vec2 ~95% of the weight, so that is
where missed fakes are usually fixed. Try `"aasist"` when AASIST itself is the
problem — for example the report or dashboard shows AASIST scoring real clips as
fake, or a new attack that only AASIST could plausibly learn. Running one model at a
time tells you which one a rejection came from.

AASIST is only ever **fine-tuned**: its front-end (sinc filters + first 4 ResBlocks)
stays frozen and it is distilled towards the production AASIST on the old clips, so
it cannot drift far from what it knew. Retraining it from scratch is what collapsed
V9's AASIST and is not offered here (see `docs/AASIST-V9-retrain-recipe.md`). When
AASIST was retrained, the gate adds an `aasist_spread` collapse check. AASIST also
caches each clip's audio once (~2 GB in `/kaggle/working`, deleted automatically once
the fusion is refit). If no training epoch beats the production weights, the
production weights are kept for that model (epoch 0 in the training table).

## Reading the result

| Decision | Meaning | What you do |
|---|---|---|
| **SHIP** | Passed every check and catches more of the held-out clips | Steps below |
| **NO IMPROVEMENT** | Not worse, not better | Keep the current model. Add more (or more varied) missed clips and try again |
| **REJECTED** | Failed a check (the Gate table says which) | Keep the current model. Do not loosen the gate to force a ship |

The gate (defaults, overridable in `GATE_OVERRIDES`, always printed in the report):
old-test EER may rise ≤ 1.0 pp; no old fake source loses > 5 pp catch rate; no old real
source gains > 5 pp false positives; held-out fakes caught ≥ current; held-out real false
positives ≤ current + 5 pp; Wav2Vec2 output spread ≥ 0.05 (collapse check).

If the export had fewer than 10 *holdout only* clips, ~20% of its training clips were set
aside automatically for the held-out check; the report lists them.

**Stress-set families.** Clips made by `scripts/make_stress_set.py` carry `fam-xxxxxxxx`
(their original) in the filename. All versions of one original are kept on the same
side: auto-selected held-out clips are whole families, and if you mark any version
*holdout only*, its other versions are moved to held-out too (listed in the report).
Otherwise a WhatsApp copy in training and a phone copy in held-out would make the
model look better than it is. See `docs/STRESS_TEST_CHECKLIST.md`.

## After SHIP

```bash
# 1. Download <version>.zip from the notebook's Output panel; unzip into model_store/
#    so you have model_store/<version>/ (7 files + bundle.json).
# 2. Register, then promote (the promote health gate runs here too):
python bundle_registry.py register model_store/<version>
python bundle_registry.py promote <version> --actor "firstname.lastname" --reason "Kaggle retrain on dashboard revision <id>"
# 3. Push to Spaces and deploy as usual (DEPLOYMENT.md §4 / §11).
python bundle_registry.py push <version>
```

Then upload `model_store/<version>/` to Kaggle as the new production-bundle dataset,
so the next run starts from it.

Rollback is unchanged: `python bundle_registry.py rollback --actor "..." --reason "..."`.

## Troubleshooting

| Message | Fix |
|---|---|
| *Add the dashboard export…* | Upload and attach the zip downloaded from the dashboard |
| *Several dashboard exports are attached…* | Set `EXPORT_NAME` to the folder of the one to use |
| *The production bundle at … is missing …* | Re-upload the whole `model_store/<version>/` folder |
| *Attach the 'voiceguard-v8-artefacts' dataset…* | Add Input → search for it |
| *Only N of M files in train_v8_fresh.json were found. Attach…* | Attach the named dataset(s) |
| *The dashboard export has problems…* | Re-export from the dashboard and re-upload (checksum mismatch = corrupted upload) |
| *The export has only N training clips…* | Approve at least 10 clips for training |
| *There are no fake clips available for the held-out check…* | Include fake clips in the dataset |
| *No GPU…* | Settings → Accelerator → GPU T4, Run All |
| *detector.py needs the Python package 'X'…* | Turn Internet on, put `'X'` in `EXTRA_PACKAGES`, Run All |
| *VERSION=… is the current production version* | Leave `VERSION = None` or pick a new name |
| `cannot decode …` for an export clip | Remove that clip on the dashboard or re-upload it in a standard format |

Undecodable files from the old datasets are skipped and listed in the report; that is
only a stop if fewer than 90% of a manifest's files load.
