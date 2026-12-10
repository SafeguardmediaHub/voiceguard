"""Bounded parser protocol and isolated deployment invariants."""

import io
import json
import os
import socket
import struct
import threading
import wave
from pathlib import Path

import pytest
import yaml

from media_parser_client import parse_media
from audio_decode import AudioTooLong
from media_parser_protocol import (MediaParserError, REQUEST_HEADER_LIMIT,
                                   RESPONSE_HEADER_LIMIT, read_exact, read_header,
                                   send_header)
from media_parser_server import _validate_request


ROOT = Path(__file__).resolve().parent.parent


def _wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)
    return out.getvalue()


def test_protocol_refuses_oversized_and_invalid_headers():
    left, right = socket.socketpair()
    try:
        right.sendall(struct.pack("!I", RESPONSE_HEADER_LIMIT + 1))
        with pytest.raises(MediaParserError, match="exceeds limit"):
            read_header(left, RESPONSE_HEADER_LIMIT)
        with pytest.raises(MediaParserError, match="exceeds limit"):
            send_header(left, {"data": "x" * 2000}, REQUEST_HEADER_LIMIT)
    finally:
        left.close()
        right.close()


def test_parser_rejects_invalid_size_duration_and_suffix(monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_AUDIO_SECONDS", "30")
    valid = {"id": "a" * 32, "size": 10, "suffix": ".wav", "max_seconds": 30}
    assert _validate_request(valid) == ("a" * 32, 10, 30, ".wav")
    for change in ({"size": 0}, {"size": True}, {"max_seconds": 31},
                   {"suffix": "../../x"}, {"id": "../a"}):
        with pytest.raises(MediaParserError):
            _validate_request(valid | change)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix sockets unavailable")
def test_client_accepts_bounded_pcm_and_rejects_wrong_response_id(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(_wav())
    socket_path = str(tmp_path / "parser.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(socket_path)
    listener.listen(2)
    failures = []

    def fake_parser():
        try:
            for wrong_id in (False, True):
                connection, _ = listener.accept()
                with connection:
                    request = read_header(connection, REQUEST_HEADER_LIMIT)
                    assert len(read_exact(connection, request["size"])) == source.stat().st_size
                    send_header(connection, {"id": "0" * 32 if wrong_id else request["id"],
                                             "ok": True, "audio_info": {"codec": "pcm_s16le"},
                                             "metadata": {}, "c2pa": {},
                                             "wav_size": len(_wav())}, RESPONSE_HEADER_LIMIT)
                    connection.sendall(_wav())
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=fake_parser)
    thread.start()
    try:
        info, metadata, c2pa, wav_path = parse_media(str(source), socket_path, 2)
        assert info["codec"] == "pcm_s16le"
        assert metadata == c2pa == {}
        assert Path(wav_path).exists()
        Path(wav_path).unlink()
        with pytest.raises(MediaParserError, match="ID mismatch"):
            parse_media(str(source), socket_path, 2)
    finally:
        listener.close()
        thread.join(timeout=3)
    assert not failures


@pytest.mark.parametrize("filename", (
    "docker-compose.prod.yml", "docker-compose.yml", "docker-compose.handoff.yml",
    "audit/staging/compose.yml"))
def test_parser_has_no_model_or_queue_mount_and_worker_requires_it(filename):
    config = yaml.safe_load((ROOT / filename).read_text(encoding="utf-8"))
    parser = config["services"]["media-parser"]
    assert parser["stop_grace_period"] == "120s"
    worker = config["services"]["worker"]
    assert parser["user"] == "10002:10001"
    assert parser["network_mode"] == "none"
    assert parser["read_only"] is True
    assert parser["cap_drop"] == ["ALL"]
    assert "env_file" not in parser
    assert parser["pids_limit"] and parser["mem_limit"] and parser["cpus"]
    assert parser["volumes"] == ["parser-socket:/run/voiceguard-parser"]
    assert worker["environment"]["VOICEGUARD_REQUIRE_MEDIA_PARSER"] == "1"
    assert worker["environment"]["VOICEGUARD_MEDIA_PARSER_SOCKET"] == (
        "/run/voiceguard-parser/parser.sock")
    assert "parser-socket:/run/voiceguard-parser:ro" in worker["volumes"]
    assert worker["depends_on"]["media-parser"]["condition"] == "service_healthy"


def test_parser_image_copies_only_parser_modules():
    dockerfile = (ROOT / "deploy/Dockerfile.media-parser").read_text(encoding="utf-8")
    assert "COPY . ." not in dockerfile
    assert "model_store" not in dockerfile.split("COPY audio_decode.py", 1)[1].split("RUN python", 1)[0]
    assert "USER 10002:10001" in dockerfile


def test_deployment_builds_parser_and_checks_remote_compose_before_cutover():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "file: deploy/Dockerfile.media-parser" in workflow
    assert "voiceguard-parser:${{ env.IMAGE_TAG }}" in workflow
    assert workflow.index("ACTUAL_COMPOSE_SHA256=") < workflow.index(
        'sed -i "s|^VOICEGUARD_IMAGE=')


@pytest.mark.skipif(not os.environ.get("VOICEGUARD_MEDIA_PARSER_SOCKET"),
                    reason="requires the isolated Linux parser service")
def test_live_parser_rejects_malformed_and_overlong_audio(tmp_path):
    socket_path = os.environ["VOICEGUARD_MEDIA_PARSER_SOCKET"]
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not audio")
    with pytest.raises(MediaParserError):
        parse_media(str(invalid), socket_path, 2)

    long_audio = tmp_path / "long.wav"
    with wave.open(str(long_audio), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * (5 * 16000))
    with pytest.raises(AudioTooLong):
        parse_media(str(long_audio), socket_path, 2)


def test_metadata_probe_disallows_network_protocols(monkeypatch):
    import subprocess
    from metadata_forensics import _run_ffprobe

    def fake_run(command, **kwargs):
        assert command[command.index("-protocol_whitelist") + 1] == "file,pipe"
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({}), stderr="")

    monkeypatch.setattr("metadata_forensics.subprocess.run", fake_run)
    assert _run_ffprobe("example.wav") == {}


def test_parser_deadline_kills_child_process_group(monkeypatch, tmp_path):
    import subprocess
    import media_parser_server

    killed = []

    class StuckChild:
        pid = 12345

        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("parser child", timeout)
            killed.append("reaped")
            return -9

    monkeypatch.setattr(media_parser_server.subprocess, "Popen", lambda *a, **kw: StuckChild())
    monkeypatch.setattr(media_parser_server.os, "killpg",
                        lambda pid, sig: killed.append((pid, sig)), raising=False)
    monkeypatch.setattr(media_parser_server.signal, "SIGKILL", 9, raising=False)
    with pytest.raises(MediaParserError, match="timed out"):
        media_parser_server._run_job(tmp_path / "source", tmp_path / "out",
                                     tmp_path / "result", 2)
    assert killed[0][0] == 12345
    assert killed[1] == "reaped"
