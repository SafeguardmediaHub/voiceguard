"""Decoder resource limits use synthetic local audio and no model weights."""

import os
import shutil
import subprocess
import json
import wave

import pytest

from audio_decode import (AudioDecodeError, AudioTooLong, convert_to_wav_limited,
                          max_audio_seconds, probe_audio, reject_declared_overlong,
                          validate_decoded_wav)


def _make_wav(path, seconds, rate=16000):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\0\0" * (seconds * rate))


def test_default_audio_limit_is_fifteen_minutes(monkeypatch):
    monkeypatch.delenv("VOICEGUARD_MAX_AUDIO_SECONDS", raising=False)
    assert max_audio_seconds() == 900
    monkeypatch.setenv("VOICEGUARD_MAX_AUDIO_SECONDS", "0")
    with pytest.raises(ValueError, match="positive"):
        max_audio_seconds()


def test_declared_duration_is_a_fast_precheck_with_boundary_tolerance():
    reject_declared_overlong({"duration": 902.0}, 900)
    with pytest.raises(AudioTooLong, match="900-second"):
        reject_declared_overlong({"duration": 902.1}, 900)
    reject_declared_overlong({"duration": None}, 900)


def test_probe_rejects_playlist_container_before_decode(monkeypatch):
    def fake_run(command, **kwargs):
        assert command[command.index("-protocol_whitelist") + 1] == "file,pipe"
        payload = {"streams": [{"codec_type": "audio", "codec_name": "aac"}],
                   "format": {"format_name": "hls", "duration": "1.0"}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr("audio_decode.subprocess.run", fake_run)
    with pytest.raises(AudioDecodeError, match="container"):
        probe_audio("untrusted.m3u8")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg tools missing")
def test_local_probe_and_decode_accept_short_audio(tmp_path):
    source = tmp_path / "source.wav"
    decoded = tmp_path / "decoded.wav"
    _make_wav(source, 1)
    info = probe_audio(str(source))
    assert info["codec"] == "pcm_s16le"
    assert info["duration"] == pytest.approx(1.0)
    convert_to_wav_limited(str(source), str(decoded), "ffmpeg", max_seconds=1)
    assert validate_decoded_wav(str(decoded), max_seconds=1) == 16000


@pytest.mark.parametrize("extension,encoder", [
    ("mp3", "libmp3lame"), ("m4a", "aac"), ("flac", "flac"),
    ("ogg", "libvorbis"), ("opus", "libopus"),
])
@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg tools missing")
def test_supported_audio_containers_still_decode(tmp_path, extension, encoder):
    source = tmp_path / "source.wav"
    encoded = tmp_path / f"encoded.{extension}"
    decoded = tmp_path / "decoded.wav"
    _make_wav(source, 1)
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
                             "-c:a", encoder, str(encoded)], capture_output=True, timeout=10)
    if result.returncode != 0:
        pytest.skip(f"{encoder} encoder unavailable")
    assert probe_audio(str(encoded))["duration"] == pytest.approx(1.0, abs=0.1)
    convert_to_wav_limited(str(encoded), str(decoded), "ffmpeg", max_seconds=2)
    assert 0 < validate_decoded_wav(str(decoded), max_seconds=2) <= 32000


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_decoded_output_is_capped_and_overlong_audio_is_rejected(tmp_path):
    source = tmp_path / "four_seconds.wav"
    decoded = tmp_path / "decoded.wav"
    _make_wav(source, 4)
    convert_to_wav_limited(str(source), str(decoded), "ffmpeg", max_seconds=1)
    assert os.path.getsize(decoded) < 150_000
    with pytest.raises(AudioTooLong, match="1-second"):
        validate_decoded_wav(str(decoded), max_seconds=1)


def test_empty_decoded_audio_is_rejected(tmp_path):
    decoded = tmp_path / "empty.wav"
    _make_wav(decoded, 0)
    with pytest.raises(AudioDecodeError, match="empty"):
        validate_decoded_wav(str(decoded), max_seconds=900)
