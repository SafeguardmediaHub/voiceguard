"""Pre-body admission checks, independent of the model bundle."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import admission
import jobs


def test_invalid_key_and_quota_rejection_do_not_read_body(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("VOICEGUARD_RATE_PER_MINUTE", "1")
    monkeypatch.setattr(admission.auth, "verify_key", lambda key: {"client": "Acme", "key_id": "k_1"} if key == "good" else None)
    received = []

    async def app(scope, receive, send):
        received.append(await receive())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def request(key):
        messages = []

        async def receive():
            messages.append("read")
            return {"type": "http.request", "body": b"upload", "more_body": False}

        async def send(message):
            messages.append(message)

        scope = {"type": "http", "method": "POST", "path": "/detect",
                 "headers": [(b"authorization", f"Bearer {key}".encode())]}
        await admission.AdmitDetect(app)(scope, receive, send)
        return messages

    invalid = asyncio.run(request("bad"))
    assert invalid[0]["status"] == 401
    assert "read" not in invalid
    accepted = asyncio.run(request("good"))
    assert accepted[0] == "read" and accepted[1]["status"] == 200
    limited = asyncio.run(request("good"))
    assert limited[0]["status"] == 429
    assert "read" not in limited
    assert any(k == b"retry-after" for k, _ in limited[0]["headers"])


def test_admin_auth_and_quota_precede_multipart_body(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "admin_jobs.db"))
    monkeypatch.setenv("VOICEGUARD_ADMIN_RATE_PER_MINUTE", "1")
    records = {
        "ordinary": {"client": "User", "key_id": "k_user", "scopes": []},
        "admin": {"client": "Admin", "key_id": "k_admin", "scopes": ["evaluations:admin"]},
    }
    monkeypatch.setattr(admission.auth, "verify_key", records.get)

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def request(key):
        events = []

        async def receive():
            events.append("body-read")
            return {"type": "http.request", "body": b"synthetic multipart", "more_body": False}

        async def send(message):
            events.append(message)

        scope = {"type": "http", "method": "POST",
                 "path": "/admin/evaluations/api/batches/eb_1/files",
                 "headers": [(b"authorization", f"Bearer {key}".encode())]}
        await admission.AdmitDetect(app)(scope, receive, send)
        return events

    invalid = asyncio.run(request("invalid"))
    assert invalid[0]["status"] == 401 and "body-read" not in invalid
    ordinary = asyncio.run(request("ordinary"))
    assert ordinary[0]["status"] == 403 and "body-read" not in ordinary
    accepted = asyncio.run(request("admin"))
    assert accepted[0] == "body-read" and accepted[1]["status"] == 200
    limited = asyncio.run(request("admin"))
    assert limited[0]["status"] == 429 and "body-read" not in limited


def test_admin_mutation_quota_is_atomic_across_callers(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "admin_jobs.db"))
    monkeypatch.setenv("VOICEGUARD_ADMIN_RATE_PER_MINUTE", "1")

    def admit():
        try:
            jobs.admit_admin("k_admin")
            return True
        except jobs.AdmissionDenied:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(lambda _: admit(), range(8))) == 1


def test_expired_key_rejected_before_upload_body(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_AUTH_KEYS", str(tmp_path / "keys.json"))
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    started = datetime(2026, 12, 9, tzinfo=timezone.utc)
    monkeypatch.setattr(admission.auth, "_utc_now", lambda: started)
    _, plaintext = admission.auth.create_key("Acme", ttl_days=1)
    monkeypatch.setattr(admission.auth, "_utc_now", lambda: started + timedelta(days=1))
    events = []

    async def app(scope, receive, send):
        events.append(await receive())

    async def receive():
        events.append("body-read")
        return {"type": "http.request", "body": b"audio", "more_body": False}

    async def send(message):
        events.append(message)

    scope = {"type": "http", "method": "POST", "path": "/detect",
             "headers": [(b"authorization", f"Bearer {plaintext}".encode())]}
    asyncio.run(admission.AdmitDetect(app)(scope, receive, send))
    assert events[0]["status"] == 401
    assert "body-read" not in events
