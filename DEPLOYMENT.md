# VoiceGuard — DigitalOcean Deployment Runbook

Operator guide for deploying VoiceGuard onto a single DigitalOcean Droplet with
Docker Compose. Design rationale lives in
[`docs/superpowers/specs/2026-07-18-voiceguard-deployment-design.md`](docs/superpowers/specs/2026-07-18-voiceguard-deployment-design.md);
this file is the executable version of it.

**Read [§10 Known gaps](#10-known-gaps) before you promise drift monitoring to
anyone** — the API side is wired, the nightly evaluation needs a validation set
that is not in the image.

---

## 1. What you are deploying

```
                    Public Internet
                          │  HTTPS
                 ┌────────▼─────────┐
                 │ Backend Droplet  │   (your app; the only public surface)
                 └────────┬─────────┘
                          │  HTTPS over the DO VPC, Bearer API key
        ┌─────────────────▼───────────────────────────┐
        │  VoiceGuard Droplet — 4 vCPU / 8 GB, CPU only│
        │  bound to the VPC IP, never 0.0.0.0          │
        │                                              │
        │   caddy :8443 ──► api (gunicorn, 3 workers)  │
        │                     │  SQLite queue on       │
        │                     ▼  the vg-data volume    │
        │                   worker  x1                 │
        └──────────────────────────────────────────────┘
                          ▲ docker pull
                 ┌────────┴─────────┐
                 │ DO Container Reg │◄── built from this repo
                 └──────────────────┘
```

`api` and `worker` are the **same image** with different entrypoint arguments.
They communicate through the shared `/data/state` subtree (SQLite job queue in WAL
mode + uploaded files). The worker cannot mount the API-key store or drift reports.
Existing deployments must complete the [worker isolation migration](docs/WORKER-ISOLATION-MIGRATION.md)
before using this Compose file.

The ~387 MB `v9i` model bundle is **baked into the image**. Production therefore
holds no DigitalOcean Spaces credentials at all — Spaces is a build-time source
of truth only.

| Volume | Holds | Losing it means |
|---|---|---|
| `voiceguard_vg-data` | Root: `auth_keys.json`, `drift/`; `state/`: jobs and evaluation databases, audio, audit log | every client API key is revoked; audit chain of custody and evaluation history are lost |
| `voiceguard_caddy-data` | Caddy's internal CA + issued certs | every backend that trusted the old root fails TLS verification until re-pinned |
| `voiceguard_caddy-config` | Caddy autosave config | nothing important |

---

## 2. Prerequisites

On your workstation:

- `doctl` authenticated (`doctl auth init`)
- Docker with buildx
- The repo checked out, and **Spaces credentials** — the model weights are not in
  git (`.gitignore` excludes `*.pt`), so the build context has to be filled from
  Spaces first.

You need these DigitalOcean resources:

- A **VPC** shared with the backend droplet, in the same region.
- A **Container Registry** (DOCR).
- A **Spaces bucket** holding the model bundles (already in use by CI).

Export the Spaces config locally (these are the same five variables CI uses):

```bash
export SPACES_KEY=...       SPACES_SECRET=...
export SPACES_ENDPOINT=https://fra1.digitaloceanspaces.com
export SPACES_REGION=fra1   SPACES_BUCKET=your-bucket
# SPACES_PREFIX defaults to voiceguard/model_store
```

---

## 3. One-time infrastructure

### 3.1 Droplet

```bash
doctl compute droplet create voiceguard-prod \
  --image docker-20-04 \
  --size s-4vcpu-8gb \
  --region fra1 \
  --vpc-uuid <YOUR_VPC_UUID> \
  --ssh-keys <YOUR_SSH_KEY_ID> \
  --enable-monitoring \
  --wait
```

4 vCPU / 8 GB is the floor: gunicorn runs 3 uvicorn workers plus the worker
container, and the escalation path (AASIST + Wav2Vec2 + RawNet3 fused by XGBoost)
is CPU-bound. `--enable-monitoring` gives you the CPU/memory/disk alerts in §9.

Get the **private** VPC address — this is `VG_BIND_IP`, and it is the one value
people most often get wrong:

```bash
ssh root@<public-ip> "ip -4 addr show eth1 | awk '/inet /{print \$2}'"
```

### 3.2 Cloud Firewall

The load-bearing security control. VoiceGuard must never be publicly reachable.

```bash
doctl compute firewall create \
  --name voiceguard-prod \
  --droplet-ids <VOICEGUARD_DROPLET_ID> \
  --inbound-rules "protocol:tcp,ports:22,address:<YOUR_ADMIN_IP>/32 protocol:tcp,ports:8443,address:<BACKEND_PRIVATE_IP>/32" \
  --outbound-rules "protocol:tcp,ports:all,address:0.0.0.0/0 protocol:udp,ports:all,address:0.0.0.0/0"
```

Port 8443 is open **only** to the backend droplet's private IP. Everything else
inbound is denied. Verify from anywhere else that it is closed:

```bash
curl -m 5 https://<VOICEGUARD_PUBLIC_IP>:8443/ping   # must time out
```

### 3.3 Container registry

```bash
doctl registry create your-registry          # if you do not have one yet
doctl registry login                         # local docker credentials
```

---

## 4. Build and push the image

Run from the repo root. **Step 1 is mandatory** — without it `docker build`
copies an empty `model_store` and the container fails its startup check.

```bash
# 1. Fill the build context with the active bundle from Spaces.
python bundle_registry.py pull --active
python bundle_registry.py active          # sanity: should print v9i

# 2. Build and tag with the git SHA (immutable) plus a moving :latest.
SHA=$(git rev-parse --short HEAD)
REG=registry.digitalocean.com/your-registry
docker build -t $REG/voiceguard:$SHA -t $REG/voiceguard:latest .
docker build -f deploy/Dockerfile.media-parser \
  -t $REG/voiceguard-parser:$SHA -t $REG/voiceguard-parser:latest .

# 3. Push both images and their tags.
docker push $REG/voiceguard:$SHA
docker push $REG/voiceguard:latest
docker push $REG/voiceguard-parser:$SHA
docker push $REG/voiceguard-parser:latest
```

The build bakes the `facebook/wav2vec2-base` weights in as well and sets
`HF_HUB_OFFLINE=1`, so the running container never reaches Hugging Face. Expect
a ~3 GB image and a slow first build; the deps, HF and bundle layers cache
separately from application code, so later builds are fast.

> Rollback is "deploy a previous SHA tag", so never overwrite a SHA tag — always
> build a fresh one.

---

## 5. Configure and start the droplet

Before the first rollout of the isolated worker and parser, follow
[the state-migration and restore gate](docs/WORKER-ISOLATION-MIGRATION.md).
The new Compose file requires both images and refuses an unmigrated legacy
volume. CI refuses to deploy when the host Compose file differs from the
reviewed release file.

### 5.1 Get the deploy files onto the droplet

`docker-compose.prod.yml` bind-mounts `./deploy/Caddyfile`, so the compose file
and the `deploy/` directory must sit together:

```bash
ssh root@<public-ip>
mkdir -p /srv/voiceguard && cd /srv/voiceguard
git clone https://github.com/SafeguardmediaHub/voiceguard.git .
```

(Cloning the repo is the simplest option and keeps `deploy/` in sync. Copying
just `docker-compose.prod.yml`, `deploy/` and `.env.example` works equally well.)

### 5.2 `.env`

```bash
cp .env.example .env
chmod 600 .env
vi .env
```

Set exactly these:

```ini
VOICEGUARD_IMAGE=registry.digitalocean.com/your-registry/voiceguard:<SHA>
VOICEGUARD_PARSER_IMAGE=registry.digitalocean.com/your-registry/voiceguard-parser:<SAME_SHA>
VG_BIND_IP=10.x.x.x            # the PRIVATE eth1 address from §3.1 — never 0.0.0.0
VG_PORT=8443
WORKERS=3
VOICEGUARD_MAX_UPLOAD_MB=25    # per-file cap; Caddy allows 26MiB including multipart framing
VOICEGUARD_MAX_AUDIO_SECONDS=900  # 15 minutes of decoded audio per job
VOICEGUARD_ALLOWED_ORIGINS=    # empty = no browser origin allowed; correct for server-to-server
```

Do **not** add `SPACES_*` here. The bundle is baked in; the entrypoint only
attempts a Spaces pull when `SPACES_BUCKET` is set, and production should hold no
Spaces credentials.

Do **not** add `VOICEGUARD_DEVICE` — production stays on the default CPU path.
`tests/test_docker_context.py::test_deploy_config_never_sets_the_device_override`
fences this.

### 5.3 First boot

```bash
doctl registry login                                    # on the droplet
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
```

The api container stays `starting` for up to ~3 minutes: `api.py`'s lifespan runs
`detector.startup_check()`, which loads ~387 MB and classifies a fixture before
accepting traffic. That is why the healthcheck has `start_period: 180s`. Caddy
waits on `service_healthy`, so it will not come up before the api is genuinely
ready.

The startup check **fails closed** — a broken or tampered bundle stops the
container rather than serving degraded verdicts. If the api never turns healthy,
go straight to §11.

```bash
docker compose -f docker-compose.prod.yml logs -f api
curl -sk https://localhost:8443/ping | python3 -m json.tool
```

---

## 6. Issue an API key for the backend

Keys are SHA-256 hashed into `auth_keys.json` on the `vg-data` volume. **The
plaintext key is shown once and never again.**

```bash
docker compose -f docker-compose.prod.yml exec api \
  python auth.py create --client "backend-prod"

docker compose -f docker-compose.prod.yml exec api python auth.py list
# revoke by key id:
# docker compose -f docker-compose.prod.yml exec api python auth.py revoke <key_id>
```

Store the plaintext in the backend's secret manager immediately.

New keys expire after `VOICEGUARD_API_KEY_TTL_DAYS` (default 90). `auth.py list`
shows the expiry and marks expired keys; old records without `expires_at` remain
valid until explicitly migrated. To give an old key a deadline, use
`python auth.py set-expiry <key_id> --ttl-days 90`. To replace a live key,
use `python auth.py rotate <key_id> --overlap-minutes 60`; the command prints
the replacement plaintext once, preserves account and scopes, and caps the old
key's remaining lifetime. Use `--overlap-minutes 0` when an old key may be
compromised. The replacement has a new key ID: jobs submitted with the old
key remain readable only with that old key during overlap, so finish polling
them before its cutoff. Neither command is run automatically during deploy.

---

## 7. Wire up the backend

### 7.1 Trust Caddy's internal CA

Caddy serves `voiceguard.internal:8443` with a certificate from its **own
internal CA**, so the backend must (a) resolve that hostname and (b) trust that
root. Skipping this is the most common integration failure.

On the VoiceGuard droplet, export the root certificate:

```bash
docker compose -f docker-compose.prod.yml exec caddy \
  cat /data/caddy/pki/authorities/local/root.crt > voiceguard-root.crt
```

On the **backend** droplet:

```bash
echo "<VOICEGUARD_PRIVATE_IP>  voiceguard.internal" >> /etc/hosts
cp voiceguard-root.crt /usr/local/share/ca-certificates/voiceguard-root.crt
update-ca-certificates
curl https://voiceguard.internal:8443/ping        # no -k needed if trust worked
```

> The CA lives in the `voiceguard_caddy-data` volume. **Never delete that
> volume** — a new CA would be generated and the backend would start failing
> verification until you re-export and re-trust.

### 7.2 The request contract

Detection is asynchronous: submit, then poll.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/ping` | none | Liveness + active bundle version |
| `POST` | `/detect` | Bearer | Submit audio → `202 {job_id, status_url}` |
| `GET` | `/jobs/{job_id}` | Bearer | Poll status/result, scoped to the calling key |
| `GET` | `/drift`, `/drift/latest`, `/drift/history`, `/drift/baseline` | Bearer | Drift monitor reads |
| `GET` | `/` | none | Demo HTML page |

```bash
KEY=<plaintext key>
curl -X POST https://voiceguard.internal:8443/detect \
     -H "Authorization: Bearer $KEY" -F "file=@sample.wav"
# → 202 {"job_id":"...","status_url":"/jobs/..."}
curl -H "Authorization: Bearer $KEY" https://voiceguard.internal:8443/jobs/<job_id>
```

`scripts/voiceguard_client.py` is a reference client that already handles polling,
`429`/`503` + `Retry-After`, and pre-flight size rejection. The backend must enforce the
25 MiB file cap on its side too. The API copies each file in bounded reads and rejects it after
25 MiB; both the API and Caddy cap the full multipart request at 26 MiB, leaving
1 MiB for framing. The API limit also applies when a tunnel connects directly to it.
The worker rejects audio longer than 15 minutes before model inference. Its FFmpeg
output cap enforces this even if duration metadata is absent or inaccurate; the
job ends with `status: "error"` rather than returning a verdict for a partial clip.
Detection admission uses the shared SQLite jobs database before reading upload
bodies. Defaults are 30 requests per rolling minute and 500 per rolling day per
key, plus 10 active jobs per key and 50 active jobs across the service. Configure
these with `VOICEGUARD_RATE_PER_MINUTE`, `VOICEGUARD_RATE_PER_DAY`,
`VOICEGUARD_MAX_ACTIVE_PER_KEY`, and `VOICEGUARD_MAX_ACTIVE_JOBS` in `.env`.
Uploading, queued, and running jobs count as active. Per-key limits return `429`;
the service limit returns `503`, both with `Retry-After`. Failed uploads still
count toward request quotas, while their capacity reservations are released.

---

## 8. Drift monitoring

Drift monitoring has two halves. **The reader is wired; the producer needs a
validation set you must supply** (see §10).

### 8.1 Reader (done automatically)

`DRIFT_OUTPUT_DIR=/data/drift` is set in the Dockerfile, so the `/drift*`
endpoints read from the `vg-data` volume and the entrypoint creates the directory
on boot. Both the api container and any one-off monitor container resolve to the
same path, and reports survive a redeploy.

Until the first run lands, `/drift` answers with empty/`null` sections rather than
erroring — that is expected, not a fault.

### 8.2 Producer (nightly evaluation)

The monitor needs a manifest of labelled validation clips plus the audio itself.
Neither is in the image (`.dockerignore` excludes `models/`, `data/`, `*.wav`,
`*.mp3`), so mount them from the host.

Put the validation set on the droplet, e.g. `/srv/voiceguard/valset/`, containing
the audio and a `val.json` whose `path` fields are the **container** paths:

```json
[
  {"path": "/valset/real/clip_0001.mp3", "label": 0, "source": "real_local"},
  {"path": "/valset/fake/noizai_0001.mp3", "label": 1, "source": "noizai_tts"}
]
```

`label` is `0` = real, `1` = fake; `source` groups clips for the per-source catch
rate alerts. All three keys are required — `_validate_manifest_schema` rejects the
manifest otherwise.

Establish the baseline once:

```bash
cd /srv/voiceguard
docker compose -f docker-compose.prod.yml run --rm \
  -v /srv/voiceguard/valset:/valset:ro \
  -e DRIFT_VAL_MANIFEST=/valset/val.json \
  api python drift_monitor_3.py --init-baseline
```

Then schedule the nightly run (03:30 UTC, off the CI schedule and off peak):

```bash
cat >/etc/cron.d/voiceguard-drift <<'EOF'
30 3 * * * root cd /srv/voiceguard && /usr/bin/docker compose -f docker-compose.prod.yml run --rm -v /srv/voiceguard/valset:/valset:ro -e DRIFT_VAL_MANIFEST=/valset/val.json api python drift_monitor_3.py >>/var/log/voiceguard-drift.log 2>&1
EOF
chmod 644 /etc/cron.d/voiceguard-drift
```

A run writes `drift_report_<ts>.json`, appends `drift_log.jsonl`, and updates
`drift_alert_state.json` — all in `/data/drift`, all immediately visible on
`/drift`.

### 8.3 How alerting behaves

| Signal | Threshold | Notes |
|---|---|---|
| Clean ensemble EER | ±3.0 pp | also needs `p < 0.05` on a two-proportion z-test before it counts |
| Deployed (cascade) EER | ±3.0 pp | what production actually ships; can regress while the ensemble looks fine |
| Per-source catch rate | −10 pp | −15 pp for phone-class sources |
| Noiz.ai catch rate | −15 pp | |
| Val manifest hash | any change | you changed the test set — re-baseline deliberately |

A breach does **not** fire immediately. `DRIFT_CONFIRM_RUNS` (default 2) requires
consecutive breaching runs before an alert is confirmed, and a clean run resets
the counter. Only confirmed alerts write `retrain_trigger.json`, which surfaces on
`/drift` as `retrain.retrain_needed`. This behaviour is pinned by
`tests/test_drift_monitor.py` and `tests/test_retrain_trigger.py`.

Optional email on confirmed alerts — add to `.env`:

```ini
DRIFT_SMTP_HOST=...
DRIFT_SMTP_PORT=587
DRIFT_SMTP_USER=...
DRIFT_SMTP_PASS=...
DRIFT_ALERT_TO=ops@example.com,michael@example.com
```

After acting on a trigger:

```bash
docker compose -f docker-compose.prod.yml run --rm api python drift_monitor_3.py --retrain-status
docker compose -f docker-compose.prod.yml run --rm api python drift_monitor_3.py --clear-trigger
```

### 8.4 Internal evaluation dashboard

`/admin/evaluations` is an internal, batch-oriented UI for adding **known-labelled**
candidate audio and tracking per-source performance by date. It stores the audio,
provenance, content hash, score and verdict in the persistent `vg-data` volume;
the worker evaluates it with `audit=False`, so labelled test clips never enter the
customer chain-of-custody log.

Create a separate key for this interface after deployment. A normal detection key
is deliberately rejected from all `/admin/evaluations/api/*` routes:

```bash
docker compose -f docker-compose.prod.yml exec api \
  python auth.py create --client "evaluation-dashboard" --scope admin
```

Store the displayed plaintext in the administrator's password manager. Open the
dashboard only through the private backend (or an SSH tunnel during administration)
and paste this key into the page for the current tab. It is not saved by the page.

For every batch, choose a source such as `elevenlabs_v3` and an immutable ground
truth label (`fake` or `real`). A source cannot be reused with the opposite label.
The dashboard warns for fewer than 30 usable clips and reports fake catch rate or
real false-positive rate for each completed batch. Uploading a batch **never**
changes `/srv/voiceguard/valset/val.json` or the nightly baseline; review candidate
results and create a new, versioned baseline only through the deliberate Phase 17
process.

Open **Review** on a batch to see every original filename, its ground truth,
prediction, final score, cascade use, LCNN/AASIST/Wav2Vec/RawNet3 signals, and
XGBoost fusion contributions when stage 2 ran. The dashboard labels false
negatives and false positives as hard cases. Its CSV export and protected
per-file download links are a review aid for selecting a future fine-tuning
corpus; verify provenance, consent, and labels before using any clip for training.

The page splits a large selection into sequential upload groups (at most 10 files
or 20 MiB per request), so a 50–100 clip batch can be queued without exceeding
Caddy's 26 MiB multipart request cap. Keep each individual dashboard file at or below
25 MiB and allow room for multipart overhead. The single worker processes the
queued evaluations one at a time and gives customer detections priority.

`evaluations.db` is included in the nightly encrypted backup. Audio files remain
on the volume and are covered by a Droplet snapshot, not copied nightly to Spaces;
set and follow an appropriate retention policy before uploading personal or
customer audio.

---

## 9. Backups and monitoring

### 9.1 Nightly encrypted backup

`deploy/backup.py` snapshots `state/jobs.db` through SQLite's online backup API (a plain
file copy of a WAL-mode database is not consistent), plus `auth_keys.json`,
`state/governance/audit_log.jsonl`, and `state/evaluations.db`, always Fernet-encrypted,
to Spaces. Raw evaluation audio is deliberately not copied nightly; retain it by
Droplet snapshot or re-upload it from its approved source.

This is the **one** place production needs Spaces credentials, and they stay out
of `.env` deliberately:

```bash
mkdir -p /etc/voiceguard
cat >/etc/voiceguard/backup.env <<'EOF'
SPACES_KEY=...
SPACES_SECRET=...
SPACES_ENDPOINT=https://fra1.digitaloceanspaces.com
SPACES_REGION=fra1
SPACES_BUCKET=your-backup-bucket
VOICEGUARD_BACKUP_KEY=<44-char Fernet key>
EOF
chmod 600 /etc/voiceguard/backup.env
```

Generate the Fernet key with
`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`
and **store it outside the droplet** — without it the backups are unreadable.

```bash
cat >/etc/cron.d/voiceguard-backup <<'EOF'
0 2 * * * root set -a; . /etc/voiceguard/backup.env; set +a; /usr/bin/python3 /srv/voiceguard/deploy/backup.py --data-dir /var/lib/docker/volumes/voiceguard_vg-data/_data >>/var/log/voiceguard-backup.log 2>&1
EOF
chmod 644 /etc/cron.d/voiceguard-backup
```

The volume path is `voiceguard_vg-data` because `docker-compose.prod.yml` pins
`name: voiceguard`. Run it once by hand and confirm every uploaded key ends in
`.enc`. A missing or invalid `VOICEGUARD_BACKUP_KEY` now stops the job before
any snapshot or remote client is created. Keep the key in protected escrow;
losing it makes every new backup unreadable.

Also enable weekly DO droplet snapshots as a second line of defence.

### 9.2 Monitoring

- DO Monitoring alerts on CPU > 80% for 10 min, memory > 85%, disk > 80%.
- The backend should poll `/ping` as an uptime check.
- Docker logs are capped at 10 MB × 3 files per service by the compose `logging`
  block, so they cannot fill the disk.

### 9.3 Model approval, account budgets and retention

The source-controlled `model_store/APPROVED.json` pins the exact active
`bundle.json` digest. A model promotion must update that file in a reviewed
source change; changing Spaces objects and their self-reported hashes alone
cannot authorize a release. CI pull and image build reject a bundle that does
not match the approval, and serving uses PyTorch's restricted checkpoint loader.
Do not overwrite the approval digest as an automatic response to a mismatch:
investigate the source and approve the intended artifact first.

Issue keys for one customer with the same stable account identifier:

```bash
python auth.py create --client "Example customer" --account-id acct_example
python auth.py assign-account k_existing acct_example
```

Existing keys without an account ID remain isolated by key ID until assigned.
Pause submissions while reassigning an existing key so in-flight reservations
cannot retain the old account ID. The command moves that key's stored job,
request, audio-usage and CPU-usage rows to the new account before publishing the new
key record. Set `VOICEGUARD_RATE_PER_ACCOUNT_DAY`,
`VOICEGUARD_MAX_ACTIVE_PER_ACCOUNT` and
`VOICEGUARD_AUDIO_SECONDS_PER_ACCOUNT_DAY` alongside per-key/global limits.
Decoded-audio limits are separate from CPU limits. Upload finalization reserves
`VOICEGUARD_CPU_RESERVATION_PER_JOB` before queueing; legacy internal enqueues
reserve at claim. The worker then settles against measured
process CPU time. A crashed or timed-out attempt is charged the full reservation.
Set `VOICEGUARD_CPU_SECONDS_PER_ACCOUNT_DAY` and
`VOICEGUARD_CPU_SECONDS_GLOBAL_DAY` from staging measurements. The defaults
assume a 2-CPU worker and an 1800-second wall deadline. The worker emits a
deduplicated `cpu_budget_threshold` warning at 80% of either daily budget;
route this warning to an on-call alert. It does not include parser CPU,
evaluation workload, GPU use or cloud charges. Configure cloud spend alerts
and evaluate those costs separately before public exposure.

Retention is intentionally **not scheduled or enabled by this source change**.
After the product/privacy owner approves periods and an encrypted restore has
been tested, preview a cleanup against the stopped or quiescent service with
`VOICEGUARD_JOBS_DB`, `VOICEGUARD_JOBS_INPUT`, `VOICEGUARD_EVALUATION_DB` and
`VOICEGUARD_EVALUATION_DIR` pointed at the actual state volume:

```bash
python retention.py --job-days 30 --evaluation-days 90 --orphan-days 2
python retention.py --job-days 30 --evaluation-days 90 --orphan-days 2 --apply
```

The first command opens databases read-only and only reports candidates. The
second removes finished jobs and terminal evaluation batches older than the
approved periods. Active work, dataset-linked batches and files outside the
configured storage roots are skipped. Unreferenced old files in the flat upload
directory are also removed after the orphan period. Use an access-controlled operator log;
the preview includes identifiers. An interrupted cleanup may leave a DB row
whose file is gone; rerun after investigation. Configure Spaces backup and
Droplet snapshot lifecycle periods separately: a local deletion cannot erase
data from existing backups. Record legal-hold exceptions before applying the
policy. Do not use the example day counts without an approved retention policy.

---

## 10. Known gaps

Be explicit with stakeholders about these.

1. **The drift validation set is not deployable as-is.** `models/val_v8_fresh.json`
   contains absolute Windows paths from a development laptop. It will not resolve
   inside a Linux container. §8.2 needs a regenerated manifest with `/valset/...`
   paths plus the audio copied to the droplet. Until that exists, `/drift` serves
   empty results and no drift alerting happens.
2. **No automated deploy step.** `.github/workflows/ci.yml` runs tests only —
   there is no build/push/SSH-deploy job, so §4 and §5.3 are manual. The design
   calls for CD; it is not built.
3. **`docs/RUNBOOK-deploy.md` is referenced by `.env.example` but does not
   exist.** This file replaces it.
4. **Single point of failure.** One droplet, vertical scaling only. The clean next
   step if load grows is moving the SQLite queue to managed Postgres and adding a
   second droplet.
5. **Rate limiting is per-process.** `request_protection.py` keeps its counters in
   memory, so the effective limit scales with the number of gunicorn workers and
   does not aggregate across them.

---

## 11. Operations

### Deploy a new version

```bash
cd /srv/voiceguard
sed -i "s|^VOICEGUARD_IMAGE=.*|VOICEGUARD_IMAGE=registry.digitalocean.com/your-registry/voiceguard:$NEW_SHA|" .env
sed -i "s|^VOICEGUARD_PARSER_IMAGE=.*|VOICEGUARD_PARSER_IMAGE=registry.digitalocean.com/your-registry/voiceguard-parser:$NEW_SHA|" .env
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps        # wait for api = healthy
curl -sk https://localhost:8443/ping
```

### Roll back

Point both `VOICEGUARD_IMAGE` and `VOICEGUARD_PARSER_IMAGE` at the previous SHA tag and repeat. This is why SHA tags are never overwritten.

### Update the model bundle

Promotion is a production change and is **attributable by design**:

```bash
python bundle_registry.py promote v9h2 --actor "firstname.lastname" --reason "H1 eval passed"
```

- `--actor` must be a real name. `cli`, `admin`, `root`, `unknown` and anything
  under 3 characters are rejected (`_require_named_actor`) — ISO 42001 change
  control, and it lands in the tamper-evident hash chain in `ACTIVE.json`.
- A version in `BLOCKED_VERSIONS` can never be activated, and `rollback` refuses
  to land on one. `v9` is blocked: its `aasist.pt` is the collapsed from-scratch
  V9 architecture that current `detector.py` cannot load, so activating it would
  crash the service on start.
- Promotion runs the sub-model health gate against `tests/probe_clips/`, which is
  baked into the image precisely so the gate can certify in production. Avoid
  `--skip-health`; it exists for emergencies, not routine use.

Then rebuild (§4) and redeploy (§11) so the new bundle is baked into the image.

```bash
python bundle_registry.py rollback --actor "firstname.lastname" --reason "regression in prod"
python bundle_registry.py active
python bundle_registry.py verify <version>   # whatever `active` printed
```

### Restore from backup

```bash
docker compose -f docker-compose.prod.yml down
# First decrypt each .enc object using the escrowed VOICEGUARD_BACKUP_KEY in a
# private scratch directory, verify the recovered files, then:
VG_DATA=/var/lib/docker/volumes/voiceguard_vg-data/_data
mkdir -p "$VG_DATA/state/governance"
cp jobs.db evaluations.db "$VG_DATA/state/"
cp auth_keys.json "$VG_DATA/"
cp audit_log.jsonl "$VG_DATA/state/governance/"
docker compose -f docker-compose.prod.yml up -d
```

Restore `audit_log.jsonl` byte-for-byte — the tamper-evident hash chain is
computed over exact bytes, and any line-ending translation breaks verification.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| api never becomes healthy, logs show a bundle error | `startup_check()` failing closed on a missing/tampered bundle | `docker compose ... run --rm api python bundle_registry.py verify v9i`; rebuild with a fresh `pull --active` |
| api healthy, Caddy will not start | Caddy waits on `service_healthy` | wait out the 180 s `start_period`; check `logs api` |
| Backend gets a TLS verification error | Caddy's internal root not trusted, or `caddy-data` was recreated | redo §7.1 |
| Backend gets connection refused from outside the VPC | working as designed | traffic must originate from the backend's private IP |
| `413` on an upload the API would accept | multipart body exceeds the file cap plus framing allowance | `deploy/Caddyfile` must say `26MiB` when `VOICEGUARD_MAX_UPLOAD_MB=25` |
| `/drift` always empty | no monitor run yet, or `DRIFT_OUTPUT_DIR` overridden off `/data` | §8.2; `curl .../drift` reports the `output_dir` it read |
| Jobs queue up, results are slow | one worker saturated | `docker compose -f docker-compose.prod.yml up -d --scale worker=2` — `jobs.claim_next` uses `BEGIN IMMEDIATE` and the audit log takes an OS file lock, so extra workers are safe |
| Disk filling | uploads not cleaned, or drift reports accumulating | worker deletes inputs after processing; prune old `drift_report_*` files in `/data/drift` |

### Useful commands

```bash
docker compose -f docker-compose.prod.yml logs -f api worker caddy
docker compose -f docker-compose.prod.yml exec api python auth.py list
docker compose -f docker-compose.prod.yml run --rm api python bundle_registry.py active
docker compose -f docker-compose.prod.yml run --rm api python bundle_registry.py log v9i
curl -sk https://localhost:8443/ping | python3 -m json.tool
```
