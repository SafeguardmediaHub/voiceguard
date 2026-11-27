# Channel Stress-Test Set — Design

Date: 2026-11-27 · Status: draft for approval

## Intent

Find VoiceGuard's weak spots so they can be fed back into retraining. The product
catches audio fraud on the internet and on devices, so almost every clip it sees
has passed through an app or a phone line first. The current test audio is mostly
clean. This builds (1) a local script that turns already-labelled clips into
realistic channel/attack variants, and (2) a checklist for what cannot be
simulated. Output is per-type folders that upload straight into the evaluation
dashboard as one batch per source, whose misses become retraining datasets.

## Goals

- `scripts/make_stress_set.py`: input = folders of known-real and known-fake clips;
  output = `stress_set/<source>/` folders, one per (origin label × origin set ×
  variant), plus `stress_set/manifest.csv` (file, label, source, variant,
  origin file, origin sha256, family id, ffmpeg command).
- Variants (ffmpeg, real codecs; runs locally on CPU):
  - `whatsapp` — Opus 16 kHz mono, VBR ~16–24 kbps, voice application.
  - `telegram` — Opus 48 kHz ~32 kbps.
  - `phone_gsm` — 8 kHz GSM-FR; `phone_amrnb` — AMR-NB 12.2 kbps; `phone_g711` — μ-law 8 kHz.
  - `volte_amrwb` — AMR-WB 16 kHz 12.65 kbps.
  - `social_aac` — AAC 64 kbps 44.1 kHz then re-encoded once more (re-upload).
  - `mp3_low` — MP3 32 kbps.
  - `noise_street`, `noise_babble` — background at SNR 10 dB (babble built from
    other *real* clips in the input, so no third-party audio); `music` only if the
    operator supplies a `--music-dir` they are licensed to use.
  - `replay` — simulated loudspeaker → room → phone mic (band-pass 200–7000 Hz,
    synthetic room impulse response, light compression), then `whatsapp`.
  - `splice` (fakes only) — a 2–4 s segment of a fake inserted into a real clip of
    the same language set; labelled **fake**.
- Deterministic (seeded); re-running does not duplicate files; `--per-source N`
  caps clips per output source (default 50).
- Source names `<label>_<set>__<variant>` (e.g. `fake_elevenlabs__whatsapp`,
  `real_studio_podcast__phone_amrnb`), lowercase, dashboard-valid, one label each.
- **Family id** `fam-<8 hex of origin sha256>` embedded in every output filename.
- Collection checklist `docs/STRESS_TEST_CHECKLIST.md`: what to gather by hand
  (current cloning engines and voice conversion, real phone voice notes in the
  target languages, true speaker-to-phone re-recordings), how many, how to name
  sources, consent/licence notes.

## Required change to the retrain pipeline

`vg_retrain.auto_holdout` groups clips by family id (parsed from the export
filename) before selecting, so all variants of one origin land on the same side.
Clips without a family id behave as today. The runbook tells the operator to keep
families together when choosing splits by hand.

## Non-goals

- No model or detector changes; no automatic dashboard upload (folders are uploaded
  through the existing UI).
- No third-party benchmark downloads (licence exposure, see DATASET_INVENTORY §8).
- Does not generate new TTS/clone fakes (provider ToS; done by hand per checklist).

## Approaches

| | | |
|---|---|---|
| A | Collect every type by hand | most realistic, far too slow for channel variants |
| **B (chosen)** | Script for channel/attack variants + checklist for the rest | most coverage per hour; plugs into dashboard + retrain |
| C | Public benchmarks (ASVspoof 2021, MLAAD) | broad but licence-unclear and Western-centric |

## Builder's calls (correctable)

- Variant parameters above; SNR 10 dB; 50 clips per source; seed 42.
- Babble from the input's own real clips; music opt-in only.
- Splice only where a same-set real clip exists; replay = simulation, flagged as
  such in the source name (`__replay`), real re-recordings come from the checklist.
