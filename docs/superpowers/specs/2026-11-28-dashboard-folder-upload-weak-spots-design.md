# Dashboard: stress-set folder upload + weak-spot grid — design

Status: approved 2026-11-28.

## Why
`scripts/make_stress_set.py` produces ~170 folders (`<real|fake>_<set>__<channel>`).
The dashboard (`dashboard/evaluations.html`) uploads one batch at a time by hand and only
shows a per-batch table capped at 100 batches, so the stress test is impractical to run
and its result (which channel breaks which set) is not visible.

## Goals
1. Upload a whole stress-set folder in one action, resumable, with no duplicates.
2. Show a set × channel grid of catch / false-positive rates with weak cells marked.
3. Give every set a `clean` column made from the same clips.

Non-goals: bulk curation, slimming the review table, worker throughput.
Anti-goals: mislabelled batches (label must come only from the folder prefix); duplicate
batches on re-run; any change to scoring, curation or exports.

## Approaches
- **Client-side grid from `/metrics`** — no server change, but `/metrics` caps at 100
  batches / 10 000 rows and the stress set is ~170 batches. Rejected.
- **Server endpoint `weak-spots` + browser folder picker** — chosen.
- **CLI uploader script** — works, but the user asked for dashboard UI. Rejected.

## Design
**Folder upload (browser only, existing endpoints).** `<input type=file webkitdirectory>`.
Files grouped by their immediate parent folder; only audio extensions
(.mp3 .wav .flac .m4a .ogg .opus) kept (manifest.csv etc. ignored). Folder name must match
`^(real|fake)_[a-z0-9][a-z0-9_.-]*$` and be ≤ 80 chars; label = prefix (real→0, fake→1).
Others are listed, disabled, with the reason. Each folder row has a checkbox (default on),
file count and label. Upload: for each ticked folder, look up existing batches with that
source — a batch in `complete`/`complete_with_errors`/`queued`/`running` → skip; one in
`uploading` → reuse; none → create (`name = "Stress <YYYY-MM-DD> · <folder>"`,
notes = "Uploaded from stress-set folder"). Upload with the existing grouping helper,
then `/run`. Duplicates (global SHA) are counted, not errors. One progress line:
`folder i/N · files uploaded / total`. A failure in one folder is reported and the next
folder continues. Batch lookup needs all batches: `/batches?limit=` raised to allow 1000.

**Weak-spot endpoint.** `GET /admin/evaluations/api/weak-spots` → `evaluations.weak_spots()`.
For every completed batch take per-source the latest (by finished_at, then created_at).
Parse source: strip a leading `real_`/`fake_`; split on first `__` → set, channel
(no `__` → channel `clean`). Rate = flagged / n using `sample_outcome` (same as metrics).
Returns `{"channels": [...clean first, then sorted], "rows": [{"set", "label",
"cells": {channel: {"rate","n","errors","batch_id","source","weak"}}}]}`.
`weak`: fake row → rate ≤ clean_rate − 0.10, or (no clean) rate < 0.70;
real row → rate ≥ clean_rate + 0.10, or (no clean) rate > 0.10. Rows sorted by set,
fake before real.

**Grid UI.** New card under the overview. Rows "hausa · fake (catch)" / "hausa · real
(false positive)"; cells show `rate%` and `n`; weak cells red; clicking opens the batch.

**Generator `clean` variant.** New `kind: "clean"` writes the pooled first-30 s audio as
WAV unchanged; included in defaults. Re-runs only add the new folders.

## Left to the builder
Exact CSS; endpoint handles empty DB (empty rows).
