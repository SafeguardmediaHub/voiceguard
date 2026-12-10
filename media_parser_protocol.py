"""Small bounded wire format shared by the model worker and media parser."""

import json
import os
import struct


REQUEST_HEADER_LIMIT = 1024
RESPONSE_HEADER_LIMIT = 1024 * 1024
CHUNK_BYTES = 64 * 1024


class MediaParserError(RuntimeError):
    pass


def max_source_bytes():
    mb = max(int(os.environ.get("VOICEGUARD_MAX_UPLOAD_MB", "25")),
             int(os.environ.get("VOICEGUARD_EVALUATION_MAX_UPLOAD_MB", "25")))
    if mb < 1 or mb > 1024:
        raise ValueError("Invalid media parser upload limit")
    return mb * 1024 * 1024


def read_exact(sock, size):
    if size < 0:
        raise MediaParserError("Invalid media parser frame size")
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(min(remaining, CHUNK_BYTES))
        if not chunk:
            raise MediaParserError("Media parser connection closed early")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_header(sock, value, limit):
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > limit:
        raise MediaParserError("Media parser header exceeds limit")
    sock.sendall(struct.pack("!I", len(encoded)) + encoded)


def read_header(sock, limit):
    size = struct.unpack("!I", read_exact(sock, 4))[0]
    if not 0 < size <= limit:
        raise MediaParserError("Media parser header exceeds limit")
    try:
        value = json.loads(read_exact(sock, size))
    except (ValueError, UnicodeDecodeError) as exc:
        raise MediaParserError("Invalid media parser header") from exc
    if not isinstance(value, dict):
        raise MediaParserError("Invalid media parser header")
    return value
