"""Exercise the worker's budget hook without loading model checkpoints."""
import importlib.util
import sys
import types
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_worker_denies_inference_after_decoded_audio_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "evaluations.db"))
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_PER_KEY_DAY", "1")
    monkeypatch.setenv("VOICEGUARD_AUDIO_SECONDS_GLOBAL_DAY", "2")
    import jobs

    inference_calls = []

    def detect(path, *, on_decoded):
        on_decoded(0.6)
        inference_calls.append(path)
        return {"verdict": "AUTO_REAL"}

    monkeypatch.setitem(sys.modules, "detector", types.SimpleNamespace(detect=detect))
    spec = importlib.util.spec_from_file_location("worker_budget_test", Path(__file__).resolve().parent.parent / "worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    first_path = tmp_path / "first.wav"
    second_path = tmp_path / "second.wav"
    first_path.write_bytes(b"synthetic")
    second_path.write_bytes(b"synthetic")
    first = jobs.enqueue("Acme", "k_1", str(first_path))
    second = jobs.enqueue("Acme", "k_1", str(second_path))

    assert worker.process_one() is True
    assert worker.process_one() is True
    assert jobs.get(first)["status"] == "done"
    assert jobs.get(second)["status"] == "error"
    assert "daily decoded-audio budget" in jobs.get(second)["error"]
    assert inference_calls == [str(first_path)]
    assert not first_path.exists() and not second_path.exists()
