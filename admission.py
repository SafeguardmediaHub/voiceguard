"""Authenticate protected uploads before a multipart body is parsed."""

import anyio
from starlette.responses import JSONResponse

import auth
import jobs


class AdmitDetect:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method")
        path = scope.get("path", "")
        is_detect = method == "POST" and path == "/detect"
        is_admin = method != "OPTIONS" and path.startswith("/admin/evaluations/api/")
        if not (is_detect or is_admin):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        authorization = headers.get(b"authorization", b"")
        scheme, _, credential = authorization.partition(b" ")
        if scheme.lower() != b"bearer" or not credential:
            await JSONResponse({"detail": "Missing or malformed API key"}, status_code=401)(scope, receive, send)
            return
        try:
            key = credential.strip().decode("ascii")
        except UnicodeDecodeError:
            key = ""
        record = await anyio.to_thread.run_sync(auth.verify_key, key)
        if record is None:
            await JSONResponse({"detail": "Invalid or revoked API key"}, status_code=401)(scope, receive, send)
            return

        if is_admin:
            if not ({"admin", "evaluations:admin"} & set(record.get("scopes") or [])):
                await JSONResponse({"detail": "This endpoint requires an admin evaluation API key"},
                                   status_code=403)(scope, receive, send)
                return
            if method == "POST":
                try:
                    await anyio.to_thread.run_sync(jobs.admit_admin, record["key_id"])
                except jobs.AdmissionDenied as denied:
                    await JSONResponse(
                        {"error": denied.reason, "retry_after_sec": denied.retry_after},
                        status_code=denied.status_code,
                        headers={"Retry-After": str(denied.retry_after)},
                    )(scope, receive, send)
                    return
            await self.app(scope, receive, send)
            return

        try:
            job_id = await anyio.to_thread.run_sync(
                jobs.reserve, record["client"], record["key_id"], record.get("account_id") or record["key_id"])
        except jobs.AdmissionDenied as denied:
            await JSONResponse(
                {"error": denied.reason, "retry_after_sec": denied.retry_after},
                status_code=denied.status_code,
                headers={"Retry-After": str(denied.retry_after)},
            )(scope, receive, send)
            return

        scope.setdefault("state", {})["reservation_job_id"] = job_id
        try:
            await self.app(scope, receive, send)
        finally:
            await anyio.to_thread.run_sync(jobs.abort_reservation, job_id)
