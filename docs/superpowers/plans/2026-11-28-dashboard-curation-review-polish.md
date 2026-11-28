# Dashboard bulk curation + review polish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One-decision curation with bulk apply, a slim review table, auto-refresh and toasts.

**Architecture:** `evaluations.bulk_curation` + `POST /admin/evaluations/api/curation/bulk`;
`dashboard/evaluations.html` review section rewritten; pure helpers in the existing
`// <pure-helpers>` block, tested by Node.

**Tech Stack:** Python / FastAPI / SQLite, vanilla JS, pytest, node:test.

**Spec:** `docs/superpowers/specs/2026-11-28-dashboard-curation-review-polish-design.md`

## Global Constraints
- No commits. Existing endpoints and export rules unchanged.
- Decisions: `not_reviewed`, `train`, `validation`, `holdout`, `reject`. Bulk max 1000 ids.

## Review Focus
- Bulk on a mix of scored and unscored clips: scored updated, others skipped with reason.
- Bulk with empty note keeps existing notes.
- Poll re-render while a note textarea has focus: text not lost.
- Selection survives poll and filter change (selected ids that are filtered out are not applied).
- Toast for an error stays until dismissed.

---

### Task 1: Bulk curation (server)
**Files:** `evaluations.py`, `api.py`; tests `tests/test_evaluations.py`, `tests/test_api.py`
**Produces:** `DECISIONS: dict[str, tuple[status, split|None]]`; `bulk_curation(sample_ids, decision, note="") -> {"updated": list[str], "skipped": list[{"sample_id","reason"}]}`.
- [ ] Tests: `test_bulk_curation_applies_decision_and_keeps_notes` (3 scored clips, one with note; bulk `train` → status approved/train, note kept; bulk `holdout` with note "x" → split holdout, note "x"); `test_bulk_curation_skips_unscored_and_unknown`; `test_bulk_curation_rejects_bad_decision_and_too_many` (ValueError); API `test_bulk_curation_endpoint` (403 non-admin; 200 shape; 400 bad decision).
- [ ] Run → FAIL. Implement (single connection, one commit). Run → PASS.

### Task 2: Dashboard review rewrite + polish
**Files:** `dashboard/evaluations.html`; tests `tests/dashboard_helpers.test.mjs`
**Produces (pure):** `decisionOf(sample) -> decision`; `filterBatches(batches, query) -> batches`; `isBusy(status) -> bool`.
- [ ] Node tests: decisionOf for each status/split pair (`approved_for_training`+`validation` → `validation`; missing → `not_reviewed`); filterBatches case-insensitive on name/source, empty query → all; isBusy queued/running/uploading? (uploading → false).
- [ ] Run → FAIL. Implement helpers; review table (5 cols + detail row), bulk bar, decision autosave, note on blur, toast, batch search + removal of dropdown, completed-batches tile, polling. Run node tests, script syntax check, headless-Chrome screenshot with mock data, full pytest → PASS.
