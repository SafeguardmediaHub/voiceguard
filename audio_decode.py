"""Resource limits around probing and decoding untrusted audio files."""

import json
import math
import os
import subprocess
import wave


DEFAULT_MAX_SECONDS = 15 * 60
DECODE_TIMEOUT_SECONDS = 30
PROBE_TIMEOUT_SECONDS = 10
OUTPUT_SLACK_SECONDS = 2
WAV_HEADER_ALLOWANCE = 4096
ALLOWED_CONTAINERS = {"wav", "mp3", "flac", "ogg", "mov,mp4,m4a,3gp,3g2,mj2"}


class AudioDecodeError(RuntimeError):
    pass


class AudioTooLong(AudioDecodeError):
    pass


def max_audio_seconds():
    seconds = int(os.environ.get("VOICEGUARD_MAX_AUDIO_SECONDS", DEFAULT_MAX_SECONDS))
    if seconds < 1:
        raise ValueError("VOICEGUARD_MAX_AUDIO_SECONDS must be positive")
    return seconds


def probe_audio(path, ffprobe="ffprobe"):
    """Read codec and declared duration without allowing network protocols."""
    command = [ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe",
               "-show_entries", "format=duration,format_name:stream=codec_name,codec_type",
               "-of", "json", path]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Audio inspection timed out") from exc
    except OSError as exc:
        raise AudioDecodeError("Audio inspection tool unavailable") from exc
    if result.returncode != 0:
        raise AudioDecodeError("Invalid or unsupported audio file")
    try:
        info = json.loads(result.stdout)
        stream = next(s for s in info.get("streams", []) if s.get("codec_type") == "audio")
    except (ValueError, TypeError, StopIteration, AttributeError) as exc:
        raise AudioDecodeError("No audio stream found") from exc
    container = (info.get("format") or {}).get("format_name")
    if container not in ALLOWED_CONTAINERS:
        raise AudioDecodeError("Unsupported audio container")
    raw_duration = (info.get("format") or {}).get("duration")
    try:
        duration = float(raw_duration)
        if not math.isfinite(duration) or duration < 0:
            duration = None
    except (TypeError, ValueError):
        duration = None
    return {"codec": str(stream.get("codec_name") or "unknown").lower(),
            "duration": duration, "container": container}


def reject_declared_overlong(info, max_seconds):
    # Container duration can be approximate or misleading; decoded frames below
    # remain the authoritative check. A small tolerance avoids rejecting valid
    # files whose container metadata rounds up near the boundary.
    duration = info.get("duration")
    if duration is not None and duration > max_seconds + OUTPUT_SLACK_SECONDS:
        raise AudioTooLong(f"Audio exceeds the {max_seconds}-second limit")


def convert_to_wav_limited(path, wav_path, ffmpeg, max_seconds, sample_rate=16000):
    """Decode to mono PCM with bounded output and a fixed process timeout.

    The output cap is slightly above the duration limit so an overlong input
    produces more than `max_seconds` of PCM and can be rejected after decoding.
    The caller must check the decoded sample count; -fs alone may truncate.
    """
    max_output_bytes = ((max_seconds + OUTPUT_SLACK_SECONDS) * sample_rate * 2
                        + WAV_HEADER_ALLOWANCE)
    command = [ffmpeg, "-nostdin", "-v", "error", "-y",
               "-protocol_whitelist", "file,pipe", "-i", path,
               "-map", "0:a:0", "-vn", "-sn", "-dn",
               "-ar", str(sample_rate), "-ac", "1", "-acodec", "pcm_s16le",
               "-fs", str(max_output_bytes), "-f", "wav", wav_path]
    try:
        result = subprocess.run(command, capture_output=True, timeout=DECODE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Audio decoding timed out") from exc
    except OSError as exc:
        raise AudioDecodeError("Audio decoder unavailable") from exc
    if result.returncode != 0:
        raise AudioDecodeError("Invalid or unsupported audio file")


def validate_decoded_wav(wav_path, max_seconds, sample_rate=16000):
    """Reject empty or overlong PCM before loading it into NumPy and PyTorch."""
    try:
        with wave.open(wav_path, "rb") as wav:
            if (wav.getframerate() != sample_rate or wav.getnchannels() != 1
                    or wav.getsampwidth() != 2):
                raise AudioDecodeError("Decoded audio has an unexpected format")
            frames = wav.getnframes()
    except (wave.Error, EOFError) as exc:
        raise AudioDecodeError("Invalid decoded audio") from exc
    if frames == 0:
        raise AudioDecodeError("Decoded audio is empty")
    if frames > max_seconds * sample_rate:
        raise AudioTooLong(f"Audio exceeds the {max_seconds}-second limit")
    return frames
