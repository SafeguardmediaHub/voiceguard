# Dashboard retrain advisor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aggregate hard cases by cause and recommend the notebook's `TRAIN` setting.
**Architecture:** `evaluations.classify_miss` + `evaluations.retrain_advice(set_, channel)`; GET endpoint; a dashboard card.
**Tech Stack:** Python/FastAPI/SQLite, vanilla JS, pytest, node:test.
**Spec:** `docs/superpowers/specs/2026-11-28-dashboard-retrain-advisor-design.md`

## Global Constraints
No commits. Advice only. Thresholds: says-fake ≥ 50; min evidence 20; stage1 ≥ 50%; second target ≥ 25%; all_missed ≥ 30%.

## Review Focus
- Scope with zero hard cases → no causes, "not enough evidence".
- Unknown set/channel in query → empty result, not 500.
- Errored samples ignored (not hard cases).
- Re-tested source: only latest batch counted.
- Tie between wav2vec and aasist counts → deterministic (wav2vec first).

---

### Task 1: Server
**Files:** `evaluations.py`, `api.py`; tests `tests/test_evaluations.py`, `tests/test_api.py`
- [ ] Tests: `test_classify_miss_causes` (each branch incl. correct clip → None); `test_retrain_advice_recommends_wav2vec`; `test_retrain_advice_aasist_false_alarms`; `test_retrain_advice_stage1_dominant`; `test_retrain_advice_not_enough_evidence_and_scope`; API `test_retrain_advice_requires_admin`.
- [ ] FAIL → implement → PASS.

### Task 2: Dashboard card
**Files:** `dashboard/evaluations.html`; `tests/dashboard_helpers.test.mjs`
**Produces (pure):** `adviceQuery(set, channel) -> string` (`?set=..&channel=..`, empty parts omitted, URI-encoded).
- [ ] Node test → FAIL → implement card (scope selects filled from weak-spot data, recommendation, causes table, expandable clip lists opening batches; refreshed in `refreshAll` and on scope change) → node tests, syntax check, screenshot, full pytest → PASS.
