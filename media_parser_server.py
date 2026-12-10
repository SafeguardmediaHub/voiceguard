"""Dedicated, filesystem-blind parser for one bounded audio request at a time."""

import json
import os
import re
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from audio_decode import (AudioDecodeError, AudioTooLong, OUTPUT_SLACK_SECONDS,
                          WAV_HEADER_ALLOWANCE, convert_to_wav_limited,
                          max_audio_seconds, probe_audio, reject_declared_overlong,
                          validate_decoded_wav)
from media_parser_protocol import (CHUNK_BYTES, REQUEST_HEADER_LIMIT,
                                   RESPONSE_HEADER_LIMIT, MediaParserError,
                                   max_source_bytes, read_header, send_header)


SOCKET_PATH = os.environ.get("VOICEGUARD_MEDIA_PARSER_SOCKET",
                             "/run/voiceguard-parser/parser.sock")
SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4", ".mov", ".bin"}


def _metadata(path):
    try:
        from metadata_forensics import analyze_metadata
        return analyze_metadata(path)
    except Exception:
        return {"available": False, "findings": [], "lean": "neutral",
                "summary": "Metadata analysis failed", "error": "Metadata analysis failed"}


def _c2pa(path):
    try:
        from c2pa_validation import validate_c2pa
        return validate_c2pa(path)
    except Exception:
        return {"available": False, "has_credentials": False,
                "format_supported": False, "lean": "neutral", "findings": [],
                "message": "C2PA validation failed", "error": "C2PA validation failed"}


def _validate_request(header):
    request_id = header.get("id")
    size = header.get("size")
    seconds = header.get("max_seconds")
    suffix = header.get("suffix")
    if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", request_id):
        raise MediaParserError("Invalid media parser request ID")
    if type(size) is not int or not 1 <= size <= max_source_bytes():
        raise MediaParserError("Invalid media parser input size")
    if type(seconds) is not int or not 1 <= seconds <= max_audio_seconds():
        raise MediaParserError("Invalid media parser duration limit")
    if suffix not in SUFFIXES:
        raise MediaParserError("Invalid media parser audio suffix")
    return request_id, size, seconds, suffix


def _parse_job(source, output, seconds):
    """Run every untrusted parser in a disposable child process."""
    try:
        info = probe_audio(str(source))
        reject_declared_overlong(info, seconds)
        metadata = _metadata(str(source))
        c2pa = _c2pa(str(source))
        convert_to_wav_limited(str(source), str(output), "ffmpeg", seconds)
        validate_decoded_wav(str(output), seconds)
        return {"audio_info": info, "metadata": metadata, "c2pa": c2pa}
    except AudioTooLong:
        return {"code": "too_long", "error": "Audio exceeds duration limit"}
    except AudioDecodeError:
        return {"code": "invalid", "error": "Invalid or unsupported audio file"}
    except Exception:
        return {"code": "internal", "error": "Media parsing failed"}


def _run_job(source, output, result_path, seconds):
    timeout = _parse_timeout()

    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--job", str(source),
         str(output), str(seconds), str(result_path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise MediaParserError("Media parsing timed out") from exc
    if code != 0 or not result_path.is_file() or result_path.stat().st_size > RESPONSE_HEADER_LIMIT:
        raise MediaParserError("Media parsing failed")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise MediaParserError("Media parsing failed") from exc
    if not isinstance(result, dict):
        raise MediaParserError("Media parsing failed")
    return result


def _parse_timeout():
    timeout = int(os.environ.get("VOICEGUARD_MEDIA_PARSE_WALL_SECONDS", "70"))
    if not 1 <= timeout <= 300:
        raise ValueError("Invalid media parser wall-clock limit")
    return timeout


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(20)
        request_id = ""
        stage = "header"
        try:
            header = read_header(self.request, REQUEST_HEADER_LIMIT)
            request_id, size, seconds, suffix = _validate_request(header)
            with tempfile.TemporaryDirectory(prefix="voiceguard-parser-") as directory:
                stage = "input"
                source = Path(directory) / ("input" + suffix)
                output = Path(directory) / "decoded.wav"
                result_path = Path(directory) / "result.json"
                with source.open("xb") as target:
                    remaining = size
                    while remaining:
                        chunk = self.request.recv(min(remaining, CHUNK_BYTES))
                        if not chunk:
                            raise MediaParserError("Media parser input ended early")
                        target.write(chunk)
                        remaining -= len(chunk)
                stage = "parse"
                result = _run_job(source, output, result_path, seconds)
                if "error" in result:
                    if result.get("code") == "too_long":
                        raise AudioTooLong("Audio exceeds duration limit")
                    raise MediaParserError(str(result["error"]))
                info = result.get("audio_info")
                metadata = result.get("metadata")
                c2pa = result.get("c2pa")
                if not all(isinstance(value, dict) for value in (info, metadata, c2pa)):
                    raise MediaParserError("Invalid media parser result")
                validate_decoded_wav(str(output), seconds)
                wav_size = output.stat().st_size
                maximum = (seconds + OUTPUT_SLACK_SECONDS) * 16000 * 2 + WAV_HEADER_ALLOWANCE
                if wav_size > maximum:
                    raise MediaParserError("Decoded audio exceeds response limit")
                stage = "response"
                self.request.settimeout(30)
                send_header(self.request, {"id": request_id, "ok": True,
                                               "audio_info": info, "metadata": metadata,
                                               "c2pa": c2pa, "wav_size": wav_size},
                            RESPONSE_HEADER_LIMIT)
                with output.open("rb") as stream:
                    while chunk := stream.read(CHUNK_BYTES):
                        self.request.sendall(chunk)
        except (AudioTooLong, AudioDecodeError, MediaParserError) as exc:
            code = "too_long" if isinstance(exc, AudioTooLong) else "invalid"
            self._send_error(request_id, code, str(exc))
        except (OSError, TimeoutError) as exc:
            print(f"media parser I/O error at {stage}: {type(exc).__name__} errno={getattr(exc, 'errno', None)}",
                  flush=True)
            self._send_error(request_id, "unavailable", "Media parser I/O failed")
        except Exception:
            self._send_error(request_id, "internal", "Media parsing failed")

    def _send_error(self, request_id, code, message):
        try:
            send_header(self.request, {"id": request_id, "ok": False,
                                            "code": code, "error": message},
                        REQUEST_HEADER_LIMIT)
        except (OSError, MediaParserError):
            pass


_UnixServer = getattr(socketserver, "UnixStreamServer", None)


class _Server(_UnixServer or socketserver.BaseServer):
    request_queue_size = 8


def serve(socket_path=SOCKET_PATH):
    if _UnixServer is None:
        raise RuntimeError("Media parser service requires Linux Unix sockets")
    max_source_bytes()
    max_audio_seconds()
    _parse_timeout()
    path = Path(socket_path)
    if not path.parent.is_dir():
        raise RuntimeError("Media parser socket directory is missing")
    if path.is_symlink():
        raise RuntimeError("Media parser socket path must not be a symlink")
    if path.exists():
        if not path.is_socket():
            raise RuntimeError("Media parser socket path is occupied")
        path.unlink()
    old_umask = os.umask(0o117)
    try:
        server = _Server(socket_path, _Handler)
    finally:
        os.umask(old_umask)
    try:
        with server:
            os.chmod(socket_path, 0o660)
            print("media parser ready", flush=True)
            old_term = signal.getsignal(signal.SIGTERM)
            old_int = signal.getsignal(signal.SIGINT)

            def request_stop(_signum, _frame):
                # BaseServer.shutdown() must run on a different thread from
                # serve_forever(), otherwise it deadlocks.
                threading.Thread(target=server.shutdown, daemon=True).start()

            signal.signal(signal.SIGTERM, request_stop)
            signal.signal(signal.SIGINT, request_stop)
            try:
                server.serve_forever(poll_interval=0.5)
            finally:
                signal.signal(signal.SIGTERM, old_term)
                signal.signal(signal.SIGINT, old_int)
    finally:
        if path.is_socket():
            path.unlink()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--job":
        _, _, source_arg, output_arg, seconds_arg, result_arg = sys.argv
        result = _parse_job(Path(source_arg), Path(output_arg), int(seconds_arg))
        Path(result_arg).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    else:
        serve()
