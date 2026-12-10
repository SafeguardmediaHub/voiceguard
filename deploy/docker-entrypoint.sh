#!/usr/bin/env bash
set -euo pipefail

role="${1:-api}"
case "$role" in
  api)
    umask 0002
    mkdir -p "$VOICEGUARD_JOBS_INPUT" "$VOICEGUARD_MODEL_STORE" "$(dirname "$VOICEGUARD_JOBS_DB")" \
             "$VOICEGUARD_GOVERNANCE_DIR" "${DRIFT_OUTPUT_DIR:-/data/drift}" \
             "${VOICEGUARD_EVALUATION_DIR:-/data/evaluations}"
    if [ -n "${SPACES_BUCKET:-}" ] && [ ! -f "$VOICEGUARD_MODEL_STORE/ACTIVE.json" ]; then
      echo "[entrypoint] pulling active model bundle from Spaces..."
      python bundle_registry.py pull --active
    fi
    # PyTorch's native thread pools are not safe to initialize in Gunicorn's
    # preloaded master and then use from forked workers.  Load the application
    # inside each worker instead; otherwise workers can stall forever in the
    # FastAPI lifespan startup check while using no CPU.
    exec gunicorn -k uvicorn.workers.UvicornWorker \
         -w "${WORKERS:-3}" -b "0.0.0.0:${PORT:-7860}" --timeout 120 api:app ;;
  worker)
    umask 0002
    export USER=voiceguard LOGNAME=voiceguard
    export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
    if [ "$(id -u)" -eq 0 ]; then
      echo "Worker must run as a non-root user" >&2
      exit 1
    fi
    if [ -n "${SPACES_KEY:-}" ] || [ -n "${SPACES_SECRET:-}" ] || [ -n "${VOICEGUARD_BACKUP_KEY:-}" ]; then
      echo "Worker environment contains a forbidden credential" >&2
      exit 1
    fi
    if [ -e "${VOICEGUARD_AUTH_KEYS:-/data/auth_keys.json}" ]; then
      echo "Worker can see the API-key store" >&2
      exit 1
    fi
    test -f "$VOICEGUARD_MODEL_STORE/ACTIVE.json" || { echo "Active model bundle is missing" >&2; exit 1; }
    test -d "$(dirname "$VOICEGUARD_JOBS_DB")" || { echo "Shared job state is missing" >&2; exit 1; }
    test "${VOICEGUARD_REQUIRE_MEDIA_PARSER:-}" = 1 || { echo "Isolated media parser must be required" >&2; exit 1; }
    test -S "${VOICEGUARD_MEDIA_PARSER_SOCKET:-}" || { echo "Media parser socket is missing" >&2; exit 1; }
    exec python worker_supervisor.py ;;
  *)
    exec "$@" ;;   # anything else runs verbatim (e.g. `bundle_registry.py active`)
esac
