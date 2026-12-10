# Media parser isolation: next security boundary

**Status:** Implemented and exercised in an isolated local Docker stack; not deployed. Evidence and remaining limits are in [the parser report](../audit/13-MEDIA-PARSER-ISOLATION.md). VG-01 remains open pending actual staging and production-host validation.

## Current boundary

Offline development still calls `probe_audio`, `analyze_metadata`, `validate_c2pa` and `convert_to_wav_limited` in `detector.detect()`. All shipped Compose worker roles now require the separate parser socket for customer and evaluation jobs. The model worker still reads uploaded bytes and normalized PCM, so defects in its own parsing or ML libraries remain in its trust boundary.

## Proposed data path

1. The model worker opens one queued input and sends its bytes, length and a sanitized supported extension over a local Unix socket. It does not send a filesystem path. Enforce the configured upload limit before transmission.
2. A dedicated parser container receives the bytes into bounded private tmpfs. It has no model, queue, customer-audio or credential mount, no network, a read-only root and a separate non-root UID. Only the socket directory is shared with the worker.
3. The parser runs FFprobe, metadata analysis, C2PA validation and FFmpeg under deadlines. Every FFprobe invocation must restrict protocols to local file/pipe access. It returns a bounded JSON result and 16 kHz mono PCM WAV of at most the configured duration plus framing allowance.
4. The worker checks response framing, byte count, WAV format, decoded frame count and a request correlation value before loading samples into NumPy or Torch. A parser error, timeout or invalid response fails the job; it must never produce an authentic verdict.

Use fixed maximum sizes for the request header, source bytes, response metadata and PCM. Stream bytes rather than reading the entire upload into memory. The parser should handle at most a measured number of concurrent requests; queueing and timeouts must remain bounded. The model worker's existing supervisor remains the outer job deadline.

## Deployment and acceptance

- Build a separate, minimal parser image containing only Python, FFmpeg, the C2PA dependency and required parsing modules. Do not copy `model_store`, API-key code, databases or source datasets into it. Apply the release-image filesystem gate to this image with parser-specific allowed files.
- Give the parser container a private tmpfs, read-only root, no network, dropped capabilities, no privilege escalation, a restricted seccomp/AppArmor profile where supported, and measured CPU/memory/PID limits. The only shared volume is the Unix-socket directory; it contains no customer input files.
- Make production worker startup fail closed if the parser socket is absent. Keep a direct local decoder only for explicit offline development, and test that production Compose cannot select it.
- Test generated WAV/MP3/M4A and evaluation audio, invalid and oversized input, parser crash, deadline termination, concurrent requests, malformed responses and cleanup. From inside the parser, prove API keys, queue state, other users' files and model weights are absent. Confirm model predictions and metadata/C2PA behavior against approved fixtures.
- Build and scan both exact images in CI, then validate the pair on the actual staging host before release.

The separate image, socket protocol and integration are now implemented locally. Actual-host staging, measured concurrency and memory limits, image scanning, a clean pinned build, and deployment/rollback remain release gates.
