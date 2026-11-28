#!/usr/bin/env python3
"""make_stress_set.py — turn labelled clips into realistic channel/attack variants.

Spec: docs/superpowers/specs/2026-11-27-channel-stress-test-design.md

Fraud audio almost always passes through an app or a phone line before anyone
checks it. This takes folders of KNOWN-real and KNOWN-fake clips and writes, per
(label x input set x variant), a folder ready to upload to the evaluation
dashboard as one batch, plus stress_set/manifest.csv recording how every file
was made.

    python scripts/make_stress_set.py \
        --real studio_clips/podcast bias_audit_fakes/hausa/real \
        --fake fakes_raw/elevenlabs_v3 bias_audit_fakes/hausa/fake \
        --out stress_set

Every output filename carries fam-<8 hex of the original's sha256>, so all
versions of one original can be kept on the same side of a train/held-out split
(the retrain notebook's auto-holdout does this automatically).
"""
import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from evaluations import AUDIO_EXTENSIONS, SOURCE_RE      # noqa: E402  (dashboard rules)

SR = 16000
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
POOL_SECONDS, POOL_PER_SET = 30, 10      # babble talkers / splice hosts: first 30 s, 10 per set
LABEL_NAME = {0: "real", 1: "fake"}


# ══════════════════════════════════════════════════════════════════════════
#  Naming, discovery, selection, families
# ══════════════════════════════════════════════════════════════════════════

def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s or "x"


def set_name(dir_path: str) -> str:
    """Folder basename, or its parent's when the folder is just 'real'/'fake'
    (e.g. bias_audit_fakes/hausa/fake -> 'hausa')."""
    parts = os.path.normpath(dir_path).split(os.sep)
    name = parts[-1]
    if name.lower() in ("real", "fake") and len(parts) > 1:
        name = parts[-2]
    return slug(name)


def source_name(label: int, set_: str, variant: str) -> str:
    s = f"{LABEL_NAME[label]}_{slug(set_)}__{variant}"
    if not SOURCE_RE.fullmatch(s):
        raise ValueError(f"{s!r} is not a valid dashboard source name (max 80 chars, a-z 0-9 _ . -); "
                         "rename the input folder to something shorter")
    return s


def family_id(sha256: str) -> str:
    return "fam-" + sha256[:8]


@dataclass
class Clip:
    path: str
    label: int
    set: str
    sha256: str


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover(dirs: list, label: int) -> list:
    clips = []
    for d in dirs:
        name = set_name(d)
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in AUDIO_EXTENSIONS:
                    p = os.path.join(root, fn)
                    clips.append(Clip(path=p, label=label, set=name, sha256=_sha256(p)))
    return clips


def select(clips: list, n: int, seed: int) -> list:
    """Deterministic sample of up to n clips (order-independent: keyed by sha256)."""
    keyed = sorted(clips, key=lambda c: hashlib.sha256(f"{seed}|{c.sha256}".encode()).hexdigest())
    return keyed[:n]


def out_name(clip: Clip, variant: str, ext: str) -> str:
    stem = slug(os.path.splitext(os.path.basename(clip.path))[0])[:40]
    return f"{stem}__{variant}__{family_id(clip.sha256)}.{ext}"


# ══════════════════════════════════════════════════════════════════════════
#  Signal helpers (numpy; ffmpeg only for decode/encode)
# ══════════════════════════════════════════════════════════════════════════

def read_audio(path: str, sr: int = SR, max_seconds=None) -> np.ndarray:
    """Decode anything ffmpeg reads to float32 mono at `sr` (optionally only the
    first `max_seconds`)."""
    cap = ["-t", str(max_seconds)] if max_seconds else []
    try:
        r = subprocess.run([FFMPEG, "-v", "error", "-i", path, *cap, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                           capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise ValueError(f"cannot decode {path}: ffmpeg timed out")
    if r.returncode != 0:
        raise ValueError(f"cannot decode {path}: {r.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def write_wav(path: str, x: np.ndarray, sr: int = SR) -> None:
    from scipy.io import wavfile
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def _fit(noise: np.ndarray, n: int) -> np.ndarray:
    if len(noise) == 0:
        return np.zeros(n, np.float32)
    reps = int(np.ceil(n / len(noise)))
    return np.tile(noise, reps)[:n]


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, peak_safe: bool = True) -> np.ndarray:
    """speech + noise scaled to `snr_db` (noise looped/cropped to length). Silent
    speech is returned unchanged. peak_safe scales the mix down if it would clip."""
    p_s = float(np.mean(speech.astype(np.float64) ** 2))
    noise = _fit(noise.astype(np.float32), len(speech))
    p_n = float(np.mean(noise.astype(np.float64) ** 2))
    if p_s < 1e-12 or p_n < 1e-12:
        return speech.copy()
    out = speech + noise * np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))
    peak = float(np.abs(out).max())
    if peak_safe and peak > 1.0:
        out = out / peak * 0.99
    return out.astype(np.float32)


def street_noise(n: int, sr: int, rng) -> np.ndarray:
    """Brown noise (traffic/wind-like) plus a low engine rumble."""
    brown = np.cumsum(rng.normal(0, 1, n))
    brown -= np.convolve(brown, np.ones(sr // 10) / (sr // 10), mode="same")   # remove drift
    t = np.arange(n) / sr
    rumble = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f in rng.uniform(50, 120, 3))
    x = brown / (np.abs(brown).max() + 1e-9) + 0.3 * rumble / 3
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def babble(others: list, n: int, rng, talkers: int = 4) -> np.ndarray:
    """Crowd babble: several other REAL clips summed (no third-party audio)."""
    pool = [o for o in others if len(o) > 0]
    if not pool:
        return np.zeros(n, np.float32)
    idx = rng.choice(len(pool), size=min(talkers, len(pool)), replace=False)
    out = np.zeros(n, np.float64)
    for i in idx:
        o = pool[i]
        start = int(rng.integers(0, max(1, len(o))))
        out += _fit(np.roll(o, -start), n) / (np.sqrt(np.mean(o ** 2)) + 1e-9)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def room_ir(sr: int, rt60: float, rng) -> np.ndarray:
    """Synthetic room impulse response: direct path + exponentially decaying tail."""
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    tail = rng.normal(0, 1, n) * np.exp(-6.9 * t / rt60) * 0.3
    tail[0] = 1.0
    return tail.astype(np.float32)


SPLICE_MIN_REAL_S, SPLICE_SEG_S, FADE_S = 3.0, (2.0, 4.0), 0.01


def splice(real: np.ndarray, fake: np.ndarray, sr: int, rng):
    """Insert a 2-4 s fake segment into the middle of a real clip (10 ms fades).
    None when the real clip is < 3 s or the fake < 2 s."""
    if len(real) < SPLICE_MIN_REAL_S * sr or len(fake) < SPLICE_SEG_S[0] * sr:
        return None
    seg_len = int(rng.uniform(SPLICE_SEG_S[0], min(SPLICE_SEG_S[1], len(fake) / sr)) * sr)
    f0 = int(rng.integers(0, len(fake) - seg_len + 1))
    seg = fake[f0:f0 + seg_len].astype(np.float32).copy()
    p = int(rng.integers(sr, len(real) - sr + 1))
    k = int(FADE_S * sr)
    ramp = np.linspace(0, 1, k, dtype=np.float32)
    a, b = real[:p].astype(np.float32).copy(), real[p:].astype(np.float32).copy()
    a[-k:] *= ramp[::-1]
    b[:k] *= ramp
    seg[:k] *= ramp
    seg[-k:] *= ramp[::-1]
    return np.concatenate([a, seg, b])


# ══════════════════════════════════════════════════════════════════════════
#  Variants
# ══════════════════════════════════════════════════════════════════════════
# A codec variant is a chain of ffmpeg encode steps (args, file extension). The last
# step's file is the output. Phone codecs aren't dashboard upload formats, so they
# end with a decode back to 8 kHz WAV, which is how call recordings are kept anyway.
_TO_WAV8 = (["-ar", "8000", "-ac", "1", "-c:a", "pcm_s16le"], "wav")
_TO_WAV16 = (["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"], "wav")
_WHATSAPP = (["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "20k", "-application", "voip"], "ogg")

VARIANTS = {
    # The same clips with no channel effect: the baseline column on the dashboard.
    "clean":       {"kind": "clean", "ext": "wav", "labels": {0, 1}},
    "whatsapp":    {"kind": "codec", "ext": "ogg", "labels": {0, 1}, "steps": [_WHATSAPP]},
    "telegram":    {"kind": "codec", "ext": "ogg", "labels": {0, 1},
                    "steps": [(["-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "32k"], "ogg")]},
    "phone_gsm":   {"kind": "codec", "ext": "wav", "labels": {0, 1},
                    "steps": [(["-ar", "8000", "-ac", "1", "-c:a", "libgsm", "-f", "gsm"], "gsm"), _TO_WAV8]},
    "phone_amrnb": {"kind": "codec", "ext": "wav", "labels": {0, 1},
                    "steps": [(["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"),
                              _TO_WAV8]},
    "phone_g711":  {"kind": "codec", "ext": "wav", "labels": {0, 1},
                    "steps": [(["-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw", "-f", "mulaw"], "ulaw"),
                              # raw mu-law has no header: say what it is when reading it back
                              (["-ar", "8000", "-ac", "1", "-c:a", "pcm_s16le"], "wav",
                               ["-f", "mulaw", "-ar", "8000", "-ac", "1"])]},
    "volte_amrwb": {"kind": "codec", "ext": "wav", "labels": {0, 1},
                    "steps": [(["-ar", "16000", "-ac", "1", "-c:a", "libvo_amrwbenc", "-b:a", "12.65k", "-f", "amr"],
                               "awb"), _TO_WAV16]},
    "social_aac":  {"kind": "codec", "ext": "m4a", "labels": {0, 1},      # upload, then a re-upload
                    "steps": [(["-ar", "44100", "-ac", "1", "-c:a", "aac", "-b:a", "64k"], "m4a"),
                              (["-ar", "44100", "-ac", "1", "-c:a", "aac", "-b:a", "64k"], "m4a")]},
    "mp3_low":     {"kind": "codec", "ext": "mp3", "labels": {0, 1},
                    "steps": [(["-ar", "22050", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k"], "mp3")]},
    "noise_street": {"kind": "noise", "ext": "wav", "labels": {0, 1}, "noise": "street", "snr_db": 10.0},
    "noise_babble": {"kind": "noise", "ext": "wav", "labels": {0, 1}, "noise": "babble", "snr_db": 10.0},
    "music":       {"kind": "noise", "ext": "wav", "labels": {0, 1}, "noise": "music", "snr_db": 10.0},
    "replay":      {"kind": "replay", "ext": "ogg", "labels": {0, 1}, "rt60": 0.3},
    "splice":      {"kind": "splice", "ext": "wav", "labels": {1}},
}
DEFAULT_VARIANTS = [v for v in VARIANTS if v != "music"]


def _encoders_of(spec):
    out = set()
    for step in spec.get("steps", []) + ([_WHATSAPP] if spec["kind"] == "replay" else []):
        args = step[0]
        if "-c:a" in args:
            enc = args[args.index("-c:a") + 1]
            if not enc.startswith("pcm_"):
                out.add(enc)
    return out


def available_encoders() -> set:
    r = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True)
    names = set()
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6:
            names.add(parts[1])
    return names


def _ffmpeg(src, dst, args, in_args=()):
    r = subprocess.run([FFMPEG, "-v", "error", "-y", *in_args, "-i", src, *args, dst],
                       capture_output=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[-300:])


def _chain(src, dst, steps, tmpdir):
    """Each step is (output args, extension[, input args for reading the previous file])."""
    cur = src
    for i, step in enumerate(steps):
        args, ext = step[0], step[1]
        in_args = step[2] if len(step) > 2 else ()
        nxt = dst if i == len(steps) - 1 else os.path.join(tmpdir, f"step{i}.{ext}")
        _ffmpeg(cur, nxt, args, in_args)
        cur = nxt


def _butter_band(x, sr, lo=200.0, hi=7000.0):
    from scipy.signal import butter, sosfilt
    sos = butter(4, [lo, min(hi, sr / 2 * 0.95)], btype="band", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _recipe(variant):
    spec = VARIANTS[variant]
    if spec["kind"] == "clean":
        return "unchanged (decoded to 16 kHz mono WAV)"
    if spec["kind"] == "codec":
        return " | ".join(" ".join(step[0]) for step in spec["steps"])
    if spec["kind"] == "noise":
        return f"{spec['noise']} noise at SNR {spec['snr_db']} dB"
    if spec["kind"] == "replay":
        return f"band-pass 200-7000 Hz + room IR RT60 {spec['rt60']} s + soft limiter | {' '.join(_WHATSAPP[0])}"
    return "2-4 s fake segment inserted into a real clip (10 ms fades)"


def _rng(seed, clip, variant):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}|{clip.sha256}|{variant}".encode()).hexdigest()[:16], 16))


def make_variant(clip: Clip, variant: str, out_root: str, ctx: dict):
    """Write one variant of one clip. Returns a manifest row, or None (already
    exists, or skipped with the reason appended to ctx['skipped'])."""
    spec = VARIANTS[variant]
    src_name = source_name(clip.label, clip.set, variant)
    out_dir = os.path.join(out_root, src_name)
    fname = out_name(clip, variant, spec["ext"])
    dst = os.path.join(out_dir, fname)
    if os.path.exists(dst):
        return None
    rng = _rng(ctx["seed"], clip, variant)
    recipe = _recipe(variant)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            final = dst
            # Build in a temp dir and move into place only when complete, so an
            # interrupted run never leaves a truncated file that a re-run would skip.
            dst = os.path.join(tmp, fname)
            if spec["kind"] == "clean":
                write_wav(dst, read_audio(clip.path))
            elif spec["kind"] == "codec":
                _chain(clip.path, dst, spec["steps"], tmp)
            elif spec["kind"] == "noise":
                x = read_audio(clip.path)
                if spec["noise"] == "street":
                    noise = street_noise(len(x), SR, rng)
                elif spec["noise"] == "babble":
                    noise = babble([o for p, o in ctx["real_pool"] if p != clip.path], len(x), rng)
                else:
                    noise = ctx["music_pool"][int(rng.integers(len(ctx["music_pool"])))]
                write_wav(dst, mix_snr(x, noise, spec["snr_db"]))
            elif spec["kind"] == "replay":
                x = _butter_band(read_audio(clip.path), SR)
                from scipy.signal import fftconvolve
                x = fftconvolve(x, room_ir(SR, spec["rt60"], rng))[: len(x)].astype(np.float32)
                x = np.tanh(2.0 * x / (np.abs(x).max() + 1e-9)) * 0.9          # speaker/AGC compression
                tmp_wav = os.path.join(tmp, "replay.wav")
                write_wav(tmp_wav, x)
                _chain(tmp_wav, dst, [_WHATSAPP], tmp)
            else:   # splice
                # Host must be a real clip from the SAME set (same language/style),
                # or the splice is an easy, misleading fake.
                same = [(p, o) for p, o in ctx["real_pool"]
                        if p in ctx["real_sets"].get(clip.set, set()) and len(o) >= SPLICE_MIN_REAL_S * SR]
                if not same:
                    raise ValueError(f"no real clip of at least 3 s from the same set ('{clip.set}') to splice "
                                     f"into; add a --real folder for '{clip.set}'")
                real_path, real = same[int(rng.integers(len(same)))]
                out = splice(real, read_audio(clip.path), SR, rng)
                if out is None:
                    raise ValueError("fake clip shorter than 2 s")
                write_wav(dst, out)
                recipe += f"; host {os.path.basename(real_path)} (set {clip.set})"
            os.makedirs(out_dir, exist_ok=True)
            shutil.move(dst, final)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        ctx["skipped"].append(f"{variant}: {os.path.basename(clip.path)}: {e}")
        return None
    return {"file": fname, "label": clip.label, "source": src_name, "variant": variant,
            "origin": clip.path, "origin_sha256": clip.sha256, "family": family_id(clip.sha256),
            "recipe": recipe}


MANIFEST_FIELDS = ["file", "label", "source", "variant", "origin", "origin_sha256", "family", "recipe"]


def run(real_dirs: list, fake_dirs: list, out: str, variants: list, per_source: int, seed: int, music_dir) -> dict:
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}; choose from {list(VARIANTS)}")
    os.makedirs(out, exist_ok=True)
    reals, fakes = discover(real_dirs or [], 0), discover(fake_dirs or [], 1)
    skipped, have = [], available_encoders()
    usable = []
    for v in variants:
        missing = _encoders_of(VARIANTS[v]) - have
        if missing:
            skipped.append(f"{v}: skipped, this ffmpeg lacks encoder(s) {sorted(missing)}")
        elif v == "music" and not music_dir:
            skipped.append("music: skipped, pass --music-dir with music you are licensed to use")
        else:
            usable.append(v)

    groups = {}
    for c in reals + fakes:
        groups.setdefault((c.label, c.set), []).append(c)
    chosen = {k: select(g, per_source, seed) for k, g in groups.items()}

    ctx = {"seed": seed, "skipped": skipped, "real_pool": [], "music_pool": [], "real_sets": {}}
    if any(VARIANTS[v]["kind"] in ("noise", "splice") for v in usable):
        by_set = {}
        for c in reals:
            by_set.setdefault(c.set, []).append(c)
        # A few clips PER SET (so every set can host its own splices), first 30 s only.
        pool_clips = [c for s in sorted(by_set) for c in select(by_set[s], POOL_PER_SET, seed)]
        for c in pool_clips:
            try:
                ctx["real_pool"].append((c.path, read_audio(c.path, max_seconds=POOL_SECONDS)))
                ctx["real_sets"].setdefault(c.set, set()).add(c.path)
            except ValueError as e:
                skipped.append(f"pool: {e}")
    if "music" in usable:
        for c in discover([music_dir], 0):
            try:
                ctx["music_pool"].append(read_audio(c.path))
            except ValueError as e:
                skipped.append(f"music: {e}")
        if not ctx["music_pool"]:
            usable.remove("music")
            skipped.append(f"music: skipped, no decodable audio in {music_dir}")

    manifest = os.path.join(out, "manifest.csv")
    new_file = not os.path.exists(manifest)
    written, sources = 0, {}
    with open(manifest, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        for (label, _), clips in sorted(chosen.items()):
            for v in usable:
                if label not in VARIANTS[v]["labels"]:
                    continue
                for c in clips:
                    row = make_variant(c, v, out, ctx)
                    if row:
                        w.writerow(row)
                        written += 1
                        sources[row["source"]] = sources.get(row["source"], 0) + 1
    return {"written": written, "sources": sources, "skipped": skipped}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Make channel/attack variants of labelled clips for the dashboard.")
    ap.add_argument("--real", nargs="*", default=[], help="folders of KNOWN-real clips (one set per folder)")
    ap.add_argument("--fake", nargs="*", default=[], help="folders of KNOWN-fake clips (one engine per folder)")
    ap.add_argument("--out", default="stress_set")
    ap.add_argument("--variants", nargs="*", default=DEFAULT_VARIANTS,
                    help=f"subset of {list(VARIANTS)} (default: all except music)")
    ap.add_argument("--per-source", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--music-dir", default=None, help="music you are licensed to use (enables 'music')")
    a = ap.parse_args(argv)
    if not a.real and not a.fake:
        ap.error("give at least one --real or --fake folder")
    s = run(a.real, a.fake, a.out, a.variants, a.per_source, a.seed, a.music_dir)
    print(f"Wrote {s['written']} new files into {len(s['sources'])} folders under {a.out}/")
    for src, n in sorted(s["sources"].items()):
        print(f"  {src:60s} +{n}")
    if s["skipped"]:
        print(f"Skipped {len(s['skipped'])}:")
        for m in s["skipped"][:30]:
            print("  -", m)
    print("Upload each folder as one dashboard batch: source = folder name, label = real/fake prefix.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
