"""Send one audio input to the isolated parser and validate its bounded output."""

import os
import secrets
import socket
import stat
import tempfile
from pathlib import Path

from audio_decode import (AudioDecodeError, AudioTooLong, OUTPUT_SLACK_SECONDS,
                          WAV_HEADER_ALLOWANCE, validate_decoded_wav)
from media_parser_protocol import (CHUNK_BYTES, REQUEST_HEADER_LIMIT,
                                   RESPONSE_HEADER_LIMIT, MediaParserError,
                                   max_source_bytes, read_header, send_header)


def _suffix(path):
    suffix = Path(path).suffix.lower()
    return suffix if suffix in {".wav", ".mp3", ".flac", ".ogg", ".opus",
                                ".m4a", ".mp4", ".mov"} else ".bin"


def parse_media(path, socket_path, max_seconds):
    """Return (audio_info, metadata, c2pa, private_wav_path).

    The caller owns and must delete the returned WAV. A parser failure produces
    an exception; no local decoder fallback is attempted.
    """
    if not socket_path:
        raise MediaParserError("Media parser socket is not configured")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    wav_path = None
    delivered = False
    try:
        source = os.fstat(fd)
        if not stat.S_ISREG(source.st_mode) or source.st_size < 1:
            raise AudioDecodeError("Invalid audio input")
        if source.st_size > max_source_bytes():
            raise AudioDecodeError("Audio input exceeds upload limit")
        request_id = secrets.token_hex(16)
        timeout = int(os.environ.get("VOICEGUARD_MEDIA_PARSER_TIMEOUT", "150"))
        if timeout < 1:
            raise ValueError("Media parser timeout must be positive")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(socket_path)
            send_header(connection, {"id": request_id, "size": source.st_size,
                                     "suffix": _suffix(path), "max_seconds": max_seconds},
                        REQUEST_HEADER_LIMIT)
            with os.fdopen(os.dup(fd), "rb") as stream:
                remaining = source.st_size
                while remaining:
                    chunk = stream.read(min(remaining, CHUNK_BYTES))
                    if not chunk:
                        raise MediaParserError("Audio input changed during parsing")
                    connection.sendall(chunk)
                    remaining -= len(chunk)
            after = os.fstat(fd)
            if (after.st_size != source.st_size or after.st_mtime_ns != source.st_mtime_ns
                    or after.st_ino != source.st_ino or after.st_dev != source.st_dev):
                raise MediaParserError("Audio input changed during parsing")
            response = read_header(connection, RESPONSE_HEADER_LIMIT)
            if response.get("id") != request_id:
                raise MediaParserError("Media parser response ID mismatch")
            if response.get("ok") is not True:
                if response.get("code") == "too_long":
                    raise AudioTooLong(f"Audio exceeds the {max_seconds}-second limit")
                raise MediaParserError(str(response.get("error") or "Media parsing failed"))
            expected = (max_seconds + OUTPUT_SLACK_SECONDS) * 16000 * 2 + WAV_HEADER_ALLOWANCE
            size = response.get("wav_size")
            if type(size) is not int or not 44 <= size <= expected:
                raise MediaParserError("Invalid media parser PCM size")
            for field in ("audio_info", "metadata", "c2pa"):
                if not isinstance(response.get(field), dict):
                    raise MediaParserError("Invalid media parser response")
            with tempfile.NamedTemporaryFile(prefix="voiceguard-decoded-", suffix=".wav",
                                             dir="/tmp", delete=False) as output:
                wav_path = output.name
                remaining = size
                while remaining:
                    chunk = connection.recv(min(remaining, CHUNK_BYTES))
                    if not chunk:
                        raise MediaParserError("Media parser PCM ended early")
                    output.write(chunk)
                    remaining -= len(chunk)
            validate_decoded_wav(wav_path, max_seconds, sample_rate=16000)
            delivered = True
            return (response["audio_info"], response["metadata"],
                    response["c2pa"], wav_path)
    except (OSError, TimeoutError) as exc:
        raise MediaParserError("Media parser unavailable or timed out") from exc
    finally:
        os.close(fd)
        # Once returned, the caller owns the WAV. On every exception it stays
        # local to this function and is removed here.
        if wav_path and not delivered:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
