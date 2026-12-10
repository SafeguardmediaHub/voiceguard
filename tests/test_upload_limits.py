"""Upload limits run without loading detector weights."""

import asyncio
import importlib.util
import io
import os
import sys
import types

import pytest
from fastapi import FastAPI, File, UploadFile
from fastapi.testclient import TestClient

from upload_limits import (EmptyUpload, LimitUploadBody, MIB, UploadTooLarge,
                           copy_upload_limited, prepare_worker_input)


def test_copy_upload_uses_bounded_reads_and_accepts_exact_limit():
    class Tracked(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= MIB
            return super().read(size)

    out = io.BytesIO()
    assert copy_upload_limited(Tracked(b"a" * MIB), out, MIB) == MIB
    assert out.getvalue() == b"a" * MIB


def test_copy_upload_rejects_excess_and_empty():
    with pytest.raises(UploadTooLarge):
        copy_upload_limited(io.BytesIO(b"a" * (MIB + 1)), io.BytesIO(), MIB)
    with pytest.raises(EmptyUpload):
        copy_upload_limited(io.BytesIO(), io.BytesIO(), MIB)


def test_worker_input_permissions_use_open_descriptor(monkeypatch):
    calls = []
    monkeypatch.setenv("VOICEGUARD_SHARED_INPUT_GID", "10001")
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: calls.append(("owner", fd, uid, gid)),
                        raising=False)
    monkeypatch.setattr(os, "fchmod", lambda fd, mode: calls.append(("mode", fd, mode)),
                        raising=False)
    prepare_worker_input(7)
    assert calls == [("owner", 7, -1, 10001), ("mode", 7, 0o640)]

    monkeypatch.setenv("VOICEGUARD_SHARED_INPUT_GID", "0")
    with pytest.raises(ValueError, match="must be positive"):
        prepare_worker_input(7)


def test_body_limit_runs_before_multipart_parser(monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_UPLOAD_MB", "1")
    app = FastAPI()
    called = []

    @app.post("/detect")
    async def detect(file: UploadFile = File(...)):
        called.append(True)
        return {"size": len(await file.read())}

    app.add_middleware(LimitUploadBody)
    with TestClient(app) as client:
        # 1 MiB file plus multipart headers fits the 2 MiB total-body cap.
        ok = client.post("/detect", files={"file": ("a.wav", b"a" * MIB)})
        assert ok.status_code == 200 and ok.json()["size"] == MIB
        # A 2 MiB file exceeds the body cap before the handler can run.
        large = client.post("/detect", files={"file": ("a.wav", b"a" * (2 * MIB))})
        assert large.status_code == 413
        boundary = "vg-upload-boundary"

        def body_chunks():
            yield (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                   "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
            yield b"a" * MIB
            yield b"b" * (MIB + 1)
            yield f"\r\n--{boundary}--\r\n".encode()

        streamed = client.post("/detect", content=body_chunks(),
                               headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        assert streamed.status_code == 413
    assert called == [True]


def test_body_limit_counts_chunks_without_content_length(monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("VOICEGUARD_ADMIN_MAX_BODY_KB", "1")
    completed = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            if not message.get("more_body", False):
                break
        completed.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def run(path, chunks, headers=()):
        messages = [{"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
                    for i, chunk in enumerate(chunks)]
        sent = []

        async def receive():
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": path, "headers": list(headers)}
        await LimitUploadBody(app)(scope, receive, send)
        return sent[0]["status"]

    assert asyncio.run(run("/detect", [b"a" * MIB, b"b" * MIB, b"c"])) == 413
    assert asyncio.run(run("/admin/evaluations/api/batches/b_1/files", [b"a" * (2 * MIB + 1)])) == 413
    assert asyncio.run(run("/admin/evaluations/api/batches", [b"a" * 1024, b"b"])) == 413
    assert asyncio.run(run("/detect", [], [(b"content-length", str(2 * MIB + 1).encode())])) == 413
    assert completed == []


def test_detect_route_rejects_excess_and_empty_without_leaving_files(tmp_path, monkeypatch):
    # Load the real API with a small detector stub so this security check runs in
    # the weights-free CI tier as well as on developer machines without HF cache.
    fake = types.ModuleType("detector")
    fake.BASE = str(tmp_path)
    fake.REQUEST_PROTECTION_ENABLED = False
    fake.startup_check = lambda: True
    monkeypatch.setitem(sys.modules, "detector", fake)
    monkeypatch.setenv("VOICEGUARD_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_AUTH_KEYS", str(tmp_path / "keys.json"))
    monkeypatch.setenv("VOICEGUARD_JOBS_INPUT", str(tmp_path / "inputs"))

    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "api.py")
    spec = importlib.util.spec_from_file_location("_upload_limit_test_api", path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    import auth
    _, key = auth.create_key("upload-test")
    headers = {"Authorization": f"Bearer {key}"}

    with TestClient(api.app) as client:
        too_large = client.post("/detect", headers=headers,
                                files={"file": ("big.wav", b"a" * (MIB + 1))})
        assert too_large.status_code == 413 and too_large.json()["max_mb"] == 1
        assert list((tmp_path / "inputs").iterdir()) == []

        empty = client.post("/detect", headers=headers, files={"file": ("empty.wav", b"")})
        assert empty.status_code == 400
        assert list((tmp_path / "inputs").iterdir()) == []

        exact = client.post("/detect", headers=headers, files={"file": ("exact.wav", b"a" * MIB)})
        assert exact.status_code == 202
        assert len(list((tmp_path / "inputs").iterdir())) == 1
