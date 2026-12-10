"""Verify that the final-image gate catches real packaging regressions."""

import json
import subprocess
import sys
from pathlib import Path

from scripts.verify_release_image import problems
import bundle_registry as br
from governance import sha256_file


def _minimal_image(root):
    for rel in ("api.py", "worker.py", "detector.py", "requirements.txt",
                "model_store/registry.jsonl", "tests/probe_clips/manifest.json"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (root / "model_store/ACTIVE.json").write_text(
        json.dumps([{"version": "v9i"}]), encoding="utf-8")
    bundle = root / "model_store/v9i"
    bundle.mkdir()
    for name in br.BUNDLE_FILES:
        (bundle / name).write_bytes(b"synthetic-" + name.encode())
    br.write_manifest(bundle, {"version": "v9i"})
    (root / "model_store/APPROVED.json").write_text(json.dumps({
        "version": "v9i", "bundle_sha256": sha256_file(bundle / "bundle.json"),
    }), encoding="utf-8")


def test_release_gate_accepts_minimal_expected_image(tmp_path):
    _minimal_image(tmp_path)
    assert problems(tmp_path) == []


def test_release_gate_cli_accepts_minimal_expected_image(tmp_path):
    _minimal_image(tmp_path)
    script = Path(__file__).resolve().parent.parent / "scripts/verify_release_image.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        cwd=script.parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_release_gate_rejects_credentials_databases_and_corpora(tmp_path):
    _minimal_image(tmp_path)
    (tmp_path / ".env.production").write_text("redacted", encoding="utf-8")
    (tmp_path / "jobs.db").touch()
    (tmp_path / "service.key").touch()
    (tmp_path / "stress_set").mkdir()
    found = problems(tmp_path)
    assert any(".env.production" in issue for issue in found)
    assert any("jobs.db" in issue for issue in found)
    assert any("service.key" in issue for issue in found)
    assert any("stress_set" in issue for issue in found)


def test_release_gate_requires_selected_model_directory(tmp_path):
    _minimal_image(tmp_path)
    (tmp_path / "model_store/v9i").rename(tmp_path / "model_store/other")
    assert any("active model bundle" in issue for issue in problems(tmp_path))


def test_dockerfile_runs_release_gate_after_copy():
    dockerfile = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text(
        encoding="utf-8")
    assert dockerfile.index("COPY . .") < dockerfile.index(
        "RUN python scripts/verify_release_image.py /app")
