# VoiceGuard API Reference

*Phase 8 documentation. The REST API is served by `api.py` (FastAPI) — `uvicorn api:app`. Interactive
docs are also available live at **`/docs`** (Swagger UI).*

---

## Overview

- **Base URL:** `http://<host>:7860` (behind nginx/TLS in production — see the deployment runbook).
- **Detection is asynchronous.** `POST /detect` **enqueues** a job and returns `202` immediately; a
  separate **worker process** runs the (heavy) inference. Clients **submit then poll**:
  `POST /detect` → `202 {job_id}` → poll `GET /jobs/{job_id}` until `status` is `done`/`error`.
- **Two services must run:** the API and the supervised worker. The Docker `worker`
  role runs `worker_supervisor.py`, which enforces job deadlines. A direct
  `python worker.py` process is for local development and has no external deadline.
  Both services share the job-state paths, while only the API receives the key store.
  Without the worker, jobs never leave `queued`.
- **Content:** requests are `multipart/form-data` (the audio file); responses are JSON.

## Authentication

Detection endpoints require an **API key** as a Bearer token. Detailed drift
endpoints additionally require `admin` or `drift:read` scope:
```
Authorization: Bearer vg_XXXXXXXXXXXXXXXX
```
- Keys are minted with `python auth.py create --client "<name>"` (prints the `vg_...` key **once**;
  only a SHA-256 hash is stored). New keys expire after 90 days by default; configure
  `VOICEGUARD_API_KEY_TTL_DAYS` or pass `--ttl-days`. Existing keys without an expiry
  remain valid until assigned one with `set-expiry` or replaced with `rotate`.
  Revoke with `python auth.py revoke <key_id>`.
- Missing, invalid, expired or revoked key → **401**. Detection admission is enforced in the shared
  SQLite jobs database before the upload body is parsed. Defaults are 30 requests
  per rolling minute, 500 per rolling 24 hours, and 10 active jobs per key.
  These limits persist across API worker restarts. An attempted upload counts
  toward request quotas even if the upload fails. Per-key limits return **429**;
  the service limit of 50 active jobs returns **503**. Both include `Retry-After`.
  `VOICEGUARD_REQUEST_PROTECTION=0` disables only the additional in-memory
  anomaly and burst checks; it does not disable shared admission.
- Open (no key): `GET /` and `GET /ping`.

---

## Endpoints

### `GET /`
Serves the browser demo UI. Open.

### `GET /ping`
Health + capability check. Open.
```json
{ "status": "ready", "version": "V9", "cascade": true,
  "active_version": "v9i", "active_sha": "…",
  "modules": { "watermark": true, "metadata": true, "c2pa": true, "mic_signature": true } }
```

### `POST /detect`  🔒
Submit an audio file for analysis. `multipart/form-data`, field name **`file`**.
Supported audio containers are WAV, MP3, FLAC, Ogg/Opus and M4A/MP4. Playlists
and other containers are rejected before decoding.
- **202 Accepted:**
  ```json
  { "job_id": "j_ab12…", "status": "queued", "status_url": "/jobs/j_ab12…" }
  ```
- **Errors:** `400` no file or empty file · `413` file over 25 MiB (configurable) or multipart body over 26 MiB ·
  `429` per-key quota or capacity reached · `503` service queue full · `401` unauthorized.
```bash
curl -X POST http://localhost:7860/detect \
  -H "Authorization: Bearer $KEY" -F "file=@sample.mp3"
```

### `GET /jobs/{job_id}`  🔒
Poll a job. **Owner-only** — a key that didn't submit the job gets **404** (no existence leak).
- `status: "queued" | "running" | "done" | "error"`.
- On `done`, includes the full detection **`result`** (schema below). On `error`, includes `error`.
- Audio longer than `VOICEGUARD_MAX_AUDIO_SECONDS` (default 900, or 15 minutes) ends as
  `status: "error"`; no verdict is returned for a truncated clip.
```json
{ "job_id": "j_ab12…", "status": "done", "created_at": "…", "finished_at": "…",
  "status_url": "/jobs/j_ab12…", "result": { … } }
```

### `GET /drift`  🔒
Operator-only composite drift + retrain state (for dashboards): `{ available, baseline, latest,
history, alert_state, retrain }`. The `retrain` field is the continual-learning trigger state
(`retrain_needed`, reasons, metrics snapshot). See also `GET /drift/latest`, `GET /drift/history?limit=N`,
`GET /drift/baseline`.

---

## Detection result schema (`result` on a `done` job)

| Field | Type | Meaning |
|---|---|---|
| `verdict` | str | `AUTO_REAL` / `LIKELY_REAL` / `REVIEW` / `LIKELY_FAKE` / `AUTO_FAKE` (`LIKELY_REAL` only when the bundle's `thresholds.json` defines `likely_real`, as v9i does) |
| `score` | float | calibrated p(synthetic), 0–1 |
| `confidence` | float | 0–1, decisiveness × cross-chunk agreement |
| `pct`, `duration`, `chunks`, `codec`, `silence_ratio` | — | summary fields |
| `lcnn`, `w2v`, `aasist`, `rawnet`, `ensemble` | float\|null | per-model mean % (null if not escalated) |
| `cascade` | obj | `{stage1_chunks, stage2_chunks, resolution_pct, band}` |
| `audit_status` | str | `recorded`, `unavailable`, or `not_requested`; only `recorded` has a verified local audit entry |
| `audit_id`, `audit_entry_hash`, `audit_timestamp` | str\|null | local hash-chain receipt; null when audit storage failed or was not requested |
| `sha256` | str | full SHA-256 digest of the submitted audio file; `sha256_short` is display-only |
| `bundle_version`, `bundle_sha256`, `analysis_timestamp` | str\|null | active bundle identity and UTC result time; bundle digest is null for legacy unregistered models |
| `explanation` | obj | prosody: `{observations[{title,detail,lean}], measurements, summary}` |
| `segments`, `flagged_segments` | list | timestamped chunk verdicts (`start_sec/end_sec/score/verdict`) |
| `heatmap` | obj\|null | Grad-CAM: `{target, chunk_range_sec, values, freq_hz, time_sec, png_base64}` |
| `shap` | obj\|null | XGBoost fusion contributions `{aasist, wav2vec, rawnet, base, …}` |
| `adversarial` | obj\|null | attack risk `{flag, confidence, threshold, signals, latency_ms}` |
| `watermark`, `metadata`, `c2pa`, `mic_signature` | obj | Phase-4 forensic signals (each `{available, findings, lean, summary, …}`) |
| `model_version`, `timestamp`, `elapsed` | — | provenance |

A completed `result` can be rendered into a review report with `forensic_report.py`
(`--result <job.json>` or `--file <audio>`).

## Status codes
`200` OK · `202` job accepted · `400` bad request (no file) · `401` unauthorized ·
`404` job not found / not owner · `413` payload too large · `429` per-key limit ·
`503` service queue full · `500` server error.

## Notes
- Detection latency lives in the **worker** (seconds; +~8 s on real-verdict clips when the adversarial
  monitor is on) — the API stays fast because it only enqueues.
- The active model bundle is shown at `GET /ping` (`active_version`) and managed via
  `bundle_registry.py`; see `docs/RUNBOOK-model-flow.md`.
