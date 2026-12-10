# Worker isolation deployment gate

The local Compose changes are **not deployed**. Synthetic local Docker validation with the real v9i model is recorded in [the staging report](../audit/11-STAGING-VALIDATION.md), and the canonical image build is recorded in [the release-image report](../audit/12-RELEASE-IMAGE-VALIDATION.md). The parser isolation implementation is recorded in [the parser report](../audit/13-MEDIA-PARSER-ISOLATION.md). A planned migration of the existing `voiceguard_vg-data` volume and validation on the actual staging host are still required. Do not apply the new Compose file directly to a live legacy volume: `state-init` intentionally refuses to start until migration finishes.

## Runtime layout

| Path in the volume | API mount | Worker mount | Purpose |
|---|---|---|---|
| `/data/auth_keys.json` | Read/write | Absent | API-key hashes; remains at its legacy path. |
| `/data/drift` | Read/write | Absent | Drift reports. |
| `/data/state/jobs.db`, `/data/state/jobs_input` | Read/write | Read/write | Queue, quotas, uploaded customer audio. |
| `/data/state/evaluations.db`, `/data/state/evaluations` | Read/write | Read/write | Labelled evaluation work. |
| `/data/state/governance` | Read/write | Read/write | Detection audit chain. |
| `/app/model_store` | Image or model volume | Read-only filesystem | Active model bundle. |

The worker has no `.env` inheritance, no network namespace, a read-only root filesystem, no Linux capabilities, no privilege escalation, and bounded PID, CPU, memory and temporary storage. It runs as UID/GID `10001`. The one-shot `state-init` service prepares the shared subtree's ownership. The API still mounts the full volume and remains a privileged trust boundary.

The parser uses a **separate image** tagged with the same reviewed commit SHA as the API/worker image. Its only shared mount is the `parser-socket` volume; it has no `/data` or model mount. The `parser-init` one-shot service prepares socket ownership for parser UID `10002` and worker GID `10001`. Set `VOICEGUARD_PARSER_IMAGE` in `.env` before running the new Compose file. The container worker refuses to start unless its parser socket exists. CI also refuses to update image variables when the droplet's `docker-compose.prod.yml` differs from the reviewed file in the build.

## Review and staged rollout

1. Confirm the deployed Docker Engine supports Compose `volume.subpath`; `docker compose config --quiet` only validates the client-side schema. Verify the worker can mount the pre-created `state` subdirectory and connect to the parser socket in staging. Stage the reviewed `docker-compose.prod.yml` on the host before enabling CI's matching-hash release gate.
2. Back up the existing volume and test restoration. Record the active image digest and current Compose file. Keep the backup encryption key outside the volume.
3. Stop API and worker writers in a maintenance window. Do not run the migration while requests or background jobs can write either SQLite database or audio directory.
4. Preview the copy: `python deploy/migrate_isolated_state.py --data-dir /var/lib/docker/volumes/voiceguard_vg-data/_data`. Review the listed paths. Then run the same command with `--apply --services-stopped` against the stopped volume. The script copies SQLite using the backup API, copies and verifies audio files, rewrites stored `/data/jobs_input/` and `/data/evaluations/` paths, and writes `state/.migration_complete` last. It does not delete legacy files.
5. Build and publish both reviewed image tags, set `VOICEGUARD_IMAGE` and `VOICEGUARD_PARSER_IMAGE` to their matching SHA tags, then run `docker compose -f docker-compose.prod.yml config --quiet` with the deployment's normal environment. Start the updated stack in staging. Check that old queued jobs, evaluation samples and the audit chain are readable and that newly queued jobs use `/data/state/...` paths.
6. Run synthetic WAV, MP3 and M4A detections, an admin evaluation, crash recovery, and timeout cases. From inside the worker container, verify that `/data/auth_keys.json` is absent, secret environment names are absent, network access fails, `/app` and model weights cannot be modified, and writes outside `/data/state`, the parser socket and `/tmp` fail. From inside the parser, verify that `/data`, model weights, queue code and API-key code are absent. Stop the parser and confirm a queued job fails rather than decoding locally; restart it and confirm recovery. Verify the API still issues, verifies and revokes keys.
7. Verify the backup job captures the new `state/` databases and audit log along with the root `auth_keys.json`. Check memory, CPU, PID and temporary-storage limits against maximum-length synthetic audio before enabling the new configuration for customers.

Legacy root copies of jobs, evaluation data and audio remain for rollback. They contain sensitive data and require a separate approved retention and deletion decision after a restore has been tested. An immediate rollback to the old Compose layout would use stale root copies; restore or reverse-copy the latest state before reverting, and validate that procedure in staging.

## Remaining isolation gap

This change removes credential and drift-volume access from the worker, but the worker still needs shared queue, retained evaluation audio, audit output and readable model weights. A compromise of its media decoder could still read those assets or alter results. A later parser sandbox should accept one immutable input file and return bounded decoded audio without access to the queue or other customers' files. Separate customer and evaluation workers also require measured memory capacity on the 8 GB production host.
