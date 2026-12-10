"""Keep each shipped Compose variant from granting the worker API secrets."""
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("filename", (
    "docker-compose.prod.yml", "docker-compose.yml", "docker-compose.handoff.yml"))
def test_worker_has_only_state_mount_and_no_secret_environment(filename):
    config = yaml.safe_load((ROOT / filename).read_text(encoding="utf-8"))
    worker = config["services"]["worker"]
    api = config["services"]["api"]
    assert "env_file" not in worker
    assert worker["user"] == "10001:10001"
    assert worker["read_only"] is True
    assert worker["network_mode"] == "none"
    assert worker["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in worker["security_opt"]
    assert worker["pids_limit"] > 0 and worker["mem_limit"] and worker["cpus"]
    assert any(str(item).startswith("/tmp:") for item in worker["tmpfs"])

    mounts = worker["volumes"]
    state_mount = next(item for item in mounts if isinstance(item, dict)
                       and item.get("target") == "/data/state")
    assert state_mount["volume"]["subpath"] == "state"
    assert not any(item == "vg-data:/data" for item in mounts)
    assert "vg-data:/data" in api["volumes"]
    assert api["environment"]["VOICEGUARD_AUTH_KEYS"] == "/data/auth_keys.json"

    env = worker["environment"]
    assert env["USER"] == env["LOGNAME"] == "voiceguard"
    assert env["TORCHINDUCTOR_CACHE_DIR"].startswith("/tmp/")
    assert not any("SECRET" in key or "TOKEN" in key or "SPACES" in key or
                   "BACKUP" in key or "AUTH_KEYS" in key for key in env)
    for key in ("VOICEGUARD_JOBS_DB", "VOICEGUARD_JOBS_INPUT",
                "VOICEGUARD_EVALUATION_DB", "VOICEGUARD_EVALUATION_DIR",
                "VOICEGUARD_GOVERNANCE_DIR"):
        assert env[key].startswith("/data/state/")
        assert api["environment"][key] == env[key]
    assert config["services"]["state-init"]["network_mode"] == "none"
    assert worker["depends_on"]["state-init"]["condition"] == "service_completed_successfully"


def test_worker_entrypoint_fails_closed_on_root_or_credential_mount():
    entrypoint = (ROOT / "deploy" / "docker-entrypoint.sh").read_text(encoding="utf-8")
    assert '"$(id -u)" -eq 0' in entrypoint
    assert 'SPACES_KEY:-' in entrypoint and 'SPACES_SECRET:-' in entrypoint
    assert 'VOICEGUARD_AUTH_KEYS:-/data/auth_keys.json' in entrypoint
