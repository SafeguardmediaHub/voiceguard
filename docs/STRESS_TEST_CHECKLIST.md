# Stress-test checklist — finding VoiceGuard's weak spots

Goal: test VoiceGuard on the audio it will actually meet (fraud on the internet and
on devices), find where it fails, and feed those failures back into retraining.

Two halves:

1. **Collect by hand** what cannot be simulated (this checklist).
2. **Generate channel versions** of everything you collect with
   `scripts/make_stress_set.py` (an unchanged `clean` copy as baseline, WhatsApp, Telegram, four phone codecs, social-media
   re-encode, low MP3, street noise, crowd babble, simulated speaker re-recording,
   splices). Spec: `docs/superpowers/specs/2026-11-27-channel-stress-test-design.md`.

---

## 1. What to collect (most useful for fraud first)

| Priority | Fakes | Notes |
|---|---|---|
| 1 | **ElevenLabs** — Multilingual v2, v3, Flash; stock voices **and** cloned voices | Clone only people who have agreed in writing |
| 1 | **Another commercial cloner or two** — OpenAI TTS, PlayHT, Cartesia, Resemble, Google / Azure neural | Check each provider's terms for test use |
| 2 | **Open-source cloners** — XTTS-v2, F5-TTS, OpenVoice v2, Fish-Speech | Free to run, so popular with scammers. Check each model's licence |
| 2 | **Voice conversion** — RVC, so-vits-svc (one person's speech in another's voice) | Very different from text-to-speech; likely blind spot |
| 3 | **Nigerian languages / accents** — Nigerian English, Pidgin; Hausa & Yoruba (e.g. Meta MMS-TTS) | Your priority families |
| 4 | **Real re-recordings** — play a fake through a laptop/phone speaker, record it on another phone | The script only *simulates* this (`__replay`) |

| Priority | Reals (false-positive risk) | Notes |
|---|---|---|
| 1 | **Real WhatsApp / Telegram voice notes** from consenting people | Forward the original file; don't screen-record |
| 1 | **Real phone-call recordings** (with consent; check local call-recording law) | |
| 2 | Real clips in **Hausa, Yoruba, Igbo, Pidgin, Nigerian English**, noisy places (market, car, street) | |
| 3 | Children / elderly speakers, strong accents, singing / chanting | |

**How much:** 30–50 clips per engine or per real type, 3–20 s each, several voices or
speakers, mixed languages. That is enough to see a weak spot; more helps retraining.

## 2. How to store it

```
fakes_raw/
  elevenlabs_v3/        README.txt   (engine, version, voices, date, how made)
  xtts_v2/
  rvc_conversion/
reals_raw/
  voice_notes_yoruba/   README.txt   (who, consent, device, date)
  phone_calls_pidgin/
```

- One folder per engine or real type; the folder name becomes the dashboard source.
  Keep it short, lowercase, no spaces (the script tidies it anyway; 80-char limit).
- Keep the **original** download/export (WAV or MP3). Do not re-record or re-upload;
  the script adds the channel effects itself.
- Never mix real and fake in one folder.

## 3. Generate the channel versions

```bash
python scripts/make_stress_set.py \
    --real reals_raw/voice_notes_yoruba studio_clips/podcast bias_audit_fakes/hausa/real \
    --fake fakes_raw/elevenlabs_v3 fakes_raw/xtts_v2 bias_audit_fakes/hausa/fake \
    --out stress_set
```

**Splices** insert a fake segment into a real clip of the **same set** (same folder
name, e.g. `bias_audit_fakes/hausa/fake` + `bias_audit_fakes/hausa/real`, or
`fakes_raw/yoruba_xtts` + `reals_raw/yoruba_xtts`). A fake set with no matching real
folder gets no splices (the script says so), rather than a mismatched language.

Options: `--variants whatsapp phone_amrnb ...` (default: all except music),
`--per-source 50`, `--music-dir <music you are licensed to use>` (enables `music`).
Re-running after adding clips only writes the new files. `stress_set/manifest.csv`
records how every file was made.

## 4. Test on the dashboard

- **Upload a stress-set folder** card: pick `stress_set/`, untick anything you don't
  want, click *Upload ticked folders*. Each subfolder becomes one batch (source = folder
  name, label from the `real_` / `fake_` prefix). Already-scored folders are skipped and
  an interrupted upload resumes, so just run it again. Try a few folders first to see how
  long the worker takes.
- The `__clean` folders are the same clips with no channel effect: the baseline.
- **Weak spots by channel** grid: one row per set and label, one column per channel.
  Red = at least 10 points worse than that set's clean clips (catch rate for fakes,
  false-positive rate for reals). Click a cell to review its clips.

## 5. Feed weak spots into retraining

- Approve the missed fakes / false-positive reals for training and build a dataset.
  In a batch: *Show → Hard cases only*, tick the header box (selects all shown), choose
  **Train** (or Holdout only) in the bulk bar, **Apply to selected**. Listen first (▶).
- **Keep families together.** Every generated file carries `fam-xxxxxxxx` (its
  original). Put all versions of one original in the same split. The retrain notebook
  enforces this anyway: if any version is *holdout only*, its siblings are moved to
  held-out too, and auto-selected held-out clips are whole families.
- Run the Kaggle notebook (`docs/RUNBOOK-kaggle-retrain.md`).

## Consent and licensing

Record consent for every real voice and every cloned voice. Check each TTS / cloning
provider's terms and each open-source model's licence before using its output, and
before training on it for a commercial product (see `docs/DATASET_INVENTORY.md` §8).
