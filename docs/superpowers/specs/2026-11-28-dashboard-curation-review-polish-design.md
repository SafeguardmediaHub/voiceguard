# Dashboard: bulk curation, slim review table, polish — design

Status: approved 2026-11-28. Follows `2026-11-28-dashboard-folder-upload-weak-spots-design.md`.

## Why
With ~180 stress-set batches the review step is the bottleneck: each clip needs two
dropdowns + Save + a full-page reload; the 8-column table is hard to scan; the page
does not refresh while scoring; messages appear off-screen.

## Goals / non-goals
Goals: one decision per clip, saved on change; bulk decisions; a 5-column review table
with expandable detail; auto-refresh; visible messages; one way to open a batch.
Non-goals: changing export/holdout rules or the shape of existing API responses.
Anti-goals: a refresh that discards ticked rows, opened details or a note being typed;
a bulk action that silently overwrites reviewers' notes.

## Approaches
- Bulk via N single-clip requests from the browser — no server change, but 100s of
  requests and partial failure. Rejected.
- **Bulk endpoint + single-decision UI** — chosen.

## Design
**Decision mapping** (UI → existing `update_curation` args):
not_reviewed → (`needs_label_review`, none); train → (`approved_for_training`, `train`);
validation → (`approved_for_training`, `validation`); holdout → (`holdout_only`);
reject → (`rejected`). Reverse mapping from (status, split) for display.

**Bulk endpoint** `POST /admin/evaluations/api/curation/bulk`, JSON
`{"sample_ids": [...], "decision": "...", "note": ""}` → `evaluations.bulk_curation(ids, decision, note)`
returns `{"updated": [ids], "skipped": [{"sample_id","reason"}]}`. Unknown decision → 400.
Max 1000 ids (400 above). Empty note keeps each clip's note; non-empty replaces it.
Unscored / unknown clips are skipped with a reason. One DB transaction for the updates.

**Review table**: columns ☐ · File (name + ▶ play) · Outcome · Score (final %, verdict) ·
Decision · ▸. ▸ toggles a detail row: model signals, fusion, adversarial risk, guidance,
note textarea (saved on blur), SHA, download. Bulk bar above the table: count selected,
"select all shown", decision select, optional note, Apply. Decision change saves at once
and updates the row + curation summary only.

**Polish**: toast (bottom-right; success auto-hides after 6 s, errors stay with ×).
Batch dropdown removed; "Recent batches" gains a search box (name/source substring);
Review / grid click open the batch and scroll to it. "Completed batches" = batches in
complete/complete_with_errors. Polling: open batch queued/running → re-fetch every 5 s;
any batch queued/running → overview refresh every 30 s; render keeps selections, open
details and skips re-render of a row whose note has focus.

## Left to the builder
CSS details; toast markup.
