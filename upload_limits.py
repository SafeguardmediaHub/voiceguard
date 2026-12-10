"""Request and file limits for audio uploads, independent of model loading."""

import os

from starlette.responses import JSONResponse


MIB = 1024 * 1024
COPY_CHUNK = MIB
MULTIPART_OVERHEAD = MIB


class UploadTooLarge(Exception):
    pass


class EmptyUpload(Exception):
    pass


def file_limit_bytes(evaluation=False):
    setting = "VOICEGUARD_EVALUATION_MAX_UPLOAD_MB" if evaluation else "VOICEGUARD_MAX_UPLOAD_MB"
    default = os.environ.get("VOICEGUARD_MAX_UPLOAD_MB", "25")
    mb = int(os.environ.get(setting, default))
    if mb < 1:
        raise ValueError(f"{setting} must be at least 1 MiB")
    return mb * MIB


def admin_body_limit_bytes():
    kb = int(os.environ.get("VOICEGUARD_ADMIN_MAX_BODY_KB", "256"))
    if kb < 1:
        raise ValueError("VOICEGUARD_ADMIN_MAX_BODY_KB must be at least 1 KiB")
    return kb * 1024


def copy_upload_limited(source, destination, max_bytes):
    """Copy a file-like upload with bounded reads, rejecting excess bytes."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    written = 0
    while True:
        chunk = source.read(min(COPY_CHUNK, max_bytes - written + 1))
        if not chunk:
            break
        written += len(chunk)
        if written > max_bytes:
            raise UploadTooLarge
        destination.write(chunk)
    if written == 0:
        raise EmptyUpload
    return written


def prepare_worker_input(fd):
    """Grant the isolated worker read access before publishing an uploaded file.

    NamedTemporaryFile starts at 0600, which a different container UID cannot
    read. Work on the open descriptor so a path swap cannot redirect chmod/chown.
    The group is explicit only in deployments that use separate API/worker UIDs.
    """
    configured = os.environ.get("VOICEGUARD_SHARED_INPUT_GID")
    if not configured:
        return
    gid = int(configured)
    if gid < 1:
        raise ValueError("VOICEGUARD_SHARED_INPUT_GID must be positive")
    if not hasattr(os, "fchown") or not hasattr(os, "fchmod"):
        raise RuntimeError("isolated worker input sharing requires POSIX file descriptors")
    os.fchown(fd, -1, gid)
    os.fchmod(fd, 0o640)


class LimitUploadBody:
    """Cap the raw multipart body before Starlette parses and spools its files."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        evaluation = (path.startswith("/admin/evaluations/api/batches/") and path.endswith("/files"))
        admin_mutation = path.startswith("/admin/evaluations/api/")
        if path != "/detect" and not admin_mutation:
            return await self.app(scope, receive, send)

        limit = (file_limit_bytes(evaluation) + MULTIPART_OVERHEAD
                 if path == "/detect" or evaluation else admin_body_limit_bytes())
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    if int(value) > limit:
                        return await self._reject(scope, receive, send)
                except ValueError:
                    pass  # the server handles malformed headers; count actual bytes below

        total = 0
        response_started = False
        over_limit = False

        async def limited_receive():
            nonlocal total, over_limit
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    over_limit = True
                    raise UploadTooLarge
            return message

        async def tracked_send(message):
            nonlocal response_started
            if over_limit:
                return  # Starlette may turn parser exceptions into a 400; send our 413 instead.
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except UploadTooLarge:
            if response_started:
                raise
            over_limit = True
        if over_limit:
            await self._reject(scope, receive, send)

    @staticmethod
    async def _reject(scope, receive, send):
        await JSONResponse(status_code=413, content={"error": "Request body too large"})(scope, receive, send)
