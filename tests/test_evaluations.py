import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def evaluation_store(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DB", str(tmp_path / "evaluations.db"))
    monkeypatch.setenv("VOICEGUARD_EVALUATION_DIR", str(tmp_path / "audio"))
    import evaluations
    evaluations._initialized.discard(str(tmp_path / "evaluations.db"))
    return evaluations


def test_batch_upload_dedup_and_metrics(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "September ElevenLabs", "elevenlabs_v3", 1, "known fake")
    batch_id = batch["batch_id"]

    first = e.add_upload(batch_id, "voice.mp3", io.BytesIO(b"same audio"), 1024)
    assert first["status"] == "uploaded"
    duplicate = e.add_upload(batch_id, "copy.mp3", io.BytesIO(b"same audio"), 1024)
    assert duplicate["status"] == "duplicate"

    queued = e.start_batch(batch_id)
    assert queued["status"] == "queued"
    sample = e.claim_next_sample()
    assert sample["sample_id"] == first["sample_id"]
    e.complete_sample(sample["sample_id"], {"verdict": "AUTO_FAKE", "score": 0.99})

    done = e.get_batch(batch_id, include_samples=True)
    assert done["status"] == "complete"
    assert done["summary"]["done"] == 1
    metric = e.metrics()[0]
    assert metric["source"] == "elevenlabs_v3"
    assert metric["catch_rate"] == 1.0
    assert metric["small_sample"] is True


def test_evaluation_cpu_reservation_is_atomic_and_settled(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_EVAL_CPU_SECONDS_PER_KEY_DAY", "3603")
    monkeypatch.setenv("VOICEGUARD_EVAL_CPU_SECONDS_GLOBAL_DAY", "7200")
    batch = e.create_batch("key-a", "CPU budget", "cpu_budget", 0)
    for name in ("one.wav", "two.wav"):
        e.add_upload(batch["batch_id"], name, io.BytesIO(name.encode()), 1024)
    e.start_batch(batch["batch_id"])
    first = e.claim_next_sample()
    assert first["cpu_reserved_seconds"] == 3600
    assert e.claim_next_sample() is None
    assert e.record_cpu_usage(first["sample_id"], first["attempts"], 2.5)
    assert not e.record_cpu_usage(first["sample_id"], first["attempts"], 2.5)
    e.complete_sample(first["sample_id"], {"verdict": "AUTO_REAL"})
    second = e.claim_next_sample()
    assert second is not None and second["sample_id"] != first["sample_id"]
    e.complete_sample(second["sample_id"], {"verdict": "AUTO_REAL"})
    assert e.claim_next_sample() is None


def test_batch_details_identify_a_hard_case_and_preserve_model_evidence(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Missed fake review", "new_fake_source", 1)
    uploaded = e.add_upload(batch["batch_id"], "missed.mp3", io.BytesIO(b"different audio"), 1024)
    e.start_batch(batch["batch_id"])
    sample = e.claim_next_sample()
    assert sample["sample_id"] == uploaded["sample_id"]
    e.complete_sample(sample["sample_id"], {
        "verdict": "AUTO_REAL", "score": 0.08, "pct": 8.0,
        "lcnn": 7.0, "aasist": 11.0, "w2v": 8.0, "rawnet": 6.0, "ensemble": 8.0,
        "cascade": {"stage1_chunks": 0, "stage2_chunks": 1, "resolution_pct": 0.0},
        "shap": {"aasist": -0.2, "wav2vec": -0.1, "rawnet": -0.3, "base": 0.0},
        "adversarial": {"flag": "attack_suspected", "confidence": 0.62, "threshold": 0.5, "latency_ms": 18.4},
    })

    detail = e.get_batch(batch["batch_id"], include_samples=True)
    reviewed = detail["samples"][0]
    assert reviewed["outcome"]["kind"] == "false_negative"
    assert reviewed["outcome"]["correct"] is False
    assert reviewed["result"]["model_scores"]["lcnn"] == 7.0
    assert reviewed["result"]["fusion_contributions"]["rawnet"] == -0.3
    assert reviewed["result"]["adversarial_risk"]["confidence"] == 0.62
    assert reviewed["guidance"]["kind"] == "category_gap"
    assert "balanced confirmed examples" in reviewed["guidance"]["next_step"]
    assert "stored_path" not in reviewed
    assert e.metrics()[0]["incorrect"] == 1


def test_hard_case_guidance_distinguishes_stage_one_and_fusion_disagreement(evaluation_store):
    e = evaluation_store
    stage_one = e.hard_case_guidance(1, "done", {
        "verdict": "AUTO_REAL", "cascade": {"stage2_chunks": 0},
    })
    assert stage_one["kind"] == "stage1"
    assert "LCNN" in stage_one["next_step"]

    disagreement = e.hard_case_guidance(1, "done", {
        "verdict": "AUTO_REAL", "cascade": {"stage2_chunks": 1},
        "aasist": 76.0, "w2v": 19.0, "rawnet": 24.0,
    })
    assert disagreement["kind"] == "fusion_disagreement"
    assert "AASIST" in disagreement["summary"]
    assert "fusion calibration" in disagreement["next_step"]


def test_source_cannot_mix_ground_truth_labels(evaluation_store):
    e = evaluation_store
    e.create_batch("k_admin", "Known fake", "shared_source", 1)
    with pytest.raises(ValueError, match="mixing real and fake"):
        e.create_batch("k_admin", "Incorrect real", "shared_source", 0)


def test_upload_rejects_unsupported_or_oversize_files(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Phone recordings", "phone_recordings", 0)
    with pytest.raises(ValueError, match="unsupported audio"):
        e.add_upload(batch["batch_id"], "notes.txt", io.BytesIO(b"x"), 100)
    with pytest.raises(ValueError, match="file too large"):
        e.add_upload(batch["batch_id"], "large.wav", io.BytesIO(b"x" * 11), 10)


def test_admin_evaluation_retention_and_batch_limits(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_ACTIVE_BATCHES_PER_KEY", "1")
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_SAMPLES_PER_BATCH", "1")
    monkeypatch.setenv("VOICEGUARD_EVAL_RETAINED_MB_PER_KEY", "1")
    batch = e.create_batch("k_admin", "One", "one", 0)
    with pytest.raises(e.EvaluationLimitExceeded, match="active evaluation batch"):
        e.create_batch("k_admin", "Two", "two", 0)
    e.add_upload(batch["batch_id"], "one.wav", io.BytesIO(b"a"), 2 * 1024 * 1024)
    with pytest.raises(e.EvaluationLimitExceeded, match="sample limit"):
        e.add_upload(batch["batch_id"], "two.wav", io.BytesIO(b"b"), 2 * 1024 * 1024)
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_SAMPLES_PER_BATCH", "3")
    with pytest.raises(e.EvaluationLimitExceeded, match="retained-audio limit"):
        e.add_upload(batch["batch_id"], "large.wav", io.BytesIO(b"b" * 1048576), 2 * 1024 * 1024)
    assert len(e.get_batch(batch["batch_id"], include_samples=True)["samples"]) == 1
    assert len(list((e._root_dir() / batch["batch_id"] / "input").iterdir())) == 1


def test_admin_evaluation_global_retention_limit(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_EVAL_RETAINED_MB_GLOBAL", "1")
    monkeypatch.setenv("VOICEGUARD_EVAL_RETAINED_MB_PER_KEY", "2")
    first = e.create_batch("a", "One", "one", 0)
    second = e.create_batch("b", "Two", "two", 0)
    e.add_upload(first["batch_id"], "one.wav", io.BytesIO(b"a" * 600000), 1000000)
    with pytest.raises(e.EvaluationLimitExceeded, match="service retained-audio"):
        e.add_upload(second["batch_id"], "two.wav", io.BytesIO(b"b" * 600000), 1000000)


def test_admin_retained_audio_cap_is_atomic(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_EVAL_RETAINED_MB_PER_KEY", "1")
    batches = [e.create_batch("k_admin", str(i), f"source_{i}", 0) for i in range(2)]

    def upload(item):
        i, batch = item
        try:
            e.add_upload(batch["batch_id"], f"{i}.wav", io.BytesIO(bytes([65 + i]) * 600000), 1000000)
            return "uploaded"
        except e.EvaluationLimitExceeded:
            return "limited"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(upload, enumerate(batches))) == ["limited", "uploaded"]


def test_admin_evaluation_queue_and_repeat_run_limits(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_QUEUED_SAMPLES", "1")
    monkeypatch.setenv("VOICEGUARD_EVAL_SAMPLES_PER_KEY_DAY", "1")
    batches = [e.create_batch("k_admin", str(i), f"source_{i}", 0) for i in range(2)]
    for i, batch in enumerate(batches):
        e.add_upload(batch["batch_id"], f"{i}.wav", io.BytesIO(f"audio{i}".encode()), 1024)
    e.start_batch(batches[0]["batch_id"], actor_key_id="k_admin")
    with pytest.raises(e.EvaluationLimitExceeded, match="queue capacity"):
        e.start_batch(batches[1]["batch_id"], actor_key_id="k_admin")
    sample = e.claim_next_sample()
    e.complete_sample(sample["sample_id"], {"verdict": "AUTO_REAL", "score": 0.1})
    with pytest.raises(e.EvaluationLimitExceeded, match="daily evaluation"):
        e.start_batch(batches[0]["batch_id"], actor_key_id="k_admin")
    assert e.get_batch(batches[0]["batch_id"])["status"] == "complete"


def test_admin_evaluation_queue_cap_is_atomic(evaluation_store, monkeypatch):
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_QUEUED_SAMPLES", "1")
    batches = [e.create_batch("k_admin", str(i), f"source_{i}", 0) for i in range(2)]
    for i, batch in enumerate(batches):
        e.add_upload(batch["batch_id"], f"{i}.wav", io.BytesIO(f"audio{i}".encode()), 1024)

    def start(batch):
        try:
            e.start_batch(batch["batch_id"])
            return "queued"
        except e.EvaluationLimitExceeded:
            return "limited"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(start, batches)) == ["limited", "queued"]


def test_crashed_evaluation_stops_after_bounded_attempts(evaluation_store, monkeypatch):
    import sqlite3
    e = evaluation_store
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_SAMPLE_ATTEMPTS", "2")
    batch = e.create_batch("k_admin", "Recovery", "recovery", 0)
    e.add_upload(batch["batch_id"], "a.wav", io.BytesIO(b"audio"), 1024)
    e.start_batch(batch["batch_id"])
    for attempt in (1, 2):
        assert e.claim_next_sample()["attempts"] == attempt
        with sqlite3.connect(os.environ["VOICEGUARD_EVALUATION_DB"]) as conn:
            conn.execute("UPDATE evaluation_samples SET started_at='2000-01-01T00:00:00+00:00'")
        assert e.requeue_stale() == (1 if attempt == 1 else 0)
    detail = e.get_batch(batch["batch_id"], include_samples=True)
    assert detail["status"] == "complete_with_errors"
    assert detail["samples"][0]["status"] == "error"
    assert e.claim_next_sample() is None


def test_stale_worker_cannot_overwrite_new_evaluation_attempt(evaluation_store):
    import sqlite3
    e = evaluation_store
    batch = e.create_batch("k_admin", "Recovery", "recovery", 0)
    e.add_upload(batch["batch_id"], "a.wav", io.BytesIO(b"audio"), 1024)
    e.start_batch(batch["batch_id"])
    old = e.claim_next_sample()
    with sqlite3.connect(os.environ["VOICEGUARD_EVALUATION_DB"]) as conn:
        conn.execute("UPDATE evaluation_samples SET started_at='2000-01-01T00:00:00+00:00'")
    assert e.requeue_stale() == 1
    new = e.claim_next_sample()
    assert e.complete_sample(old["sample_id"], {"verdict": "stale"}, old["attempts"]) is False
    assert e.fail_sample(old["sample_id"], "stale", old["attempts"]) is False
    assert e.complete_sample(new["sample_id"], {"verdict": "AUTO_REAL"}, new["attempts"]) is True
    assert e.get_batch(batch["batch_id"], include_samples=True)["status"] == "complete"


def test_human_curation_creates_an_immutable_training_dataset_revision(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Reviewed clips", "reviewed_fake", 1)
    uploaded = [
        e.add_upload(batch["batch_id"], "train.mp3", io.BytesIO(b"train"), 1024),
        e.add_upload(batch["batch_id"], "validation.mp3", io.BytesIO(b"validation"), 1024),
        e.add_upload(batch["batch_id"], "holdout.mp3", io.BytesIO(b"holdout"), 1024),
    ]
    e.start_batch(batch["batch_id"])
    for _ in uploaded:
        sample = e.claim_next_sample()
        e.complete_sample(sample["sample_id"], {"verdict": "AUTO_FAKE", "score": 0.99})

    e.update_curation(uploaded[0]["sample_id"], "approved_for_training", "train", "licence checked")
    e.update_curation(uploaded[1]["sample_id"], "approved_for_training", "validation", "separate speaker")
    e.update_curation(uploaded[2]["sample_id"], "holdout_only", "train", "future certification")
    summary = e.curation_summary()
    assert summary["approved_for_training"] == 2
    assert summary["train"] == 1
    assert summary["validation"] == 1
    assert summary["holdout"] == 1

    revision = e.create_dataset_revision("k_admin", "curated_2026_09_r1", "first reviewed set")
    assert revision["summary"] == {"total": 3, "train": 1, "validation": 1, "holdout": 1, "real": 0, "fake": 3}
    _, members = e.dataset_archive_entries(revision["revision_id"])
    assert {member["dataset_split"] for member in members} == {"train", "validation", "holdout"}

    # Later reviewer changes do not rewrite a sealed historical export.
    e.update_curation(uploaded[0]["sample_id"], "rejected", note="withdrawn")
    saved = e.get_dataset_revision(revision["revision_id"], include_samples=True)
    assert len(saved["samples"]) == 3
    assert {sample["sample_id"] for sample in saved["samples"]} == {item["sample_id"] for item in uploaded}


def test_dataset_archive_rejects_cumulative_source_size(evaluation_store, monkeypatch):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Export", "export_source", 0)
    uploaded = [
        e.add_upload(batch["batch_id"], "a.wav", io.BytesIO(b"a" * 600000), 1000000),
        e.add_upload(batch["batch_id"], "b.wav", io.BytesIO(b"b" * 600000), 1000000),
    ]
    e.start_batch(batch["batch_id"])
    for _ in uploaded:
        sample = e.claim_next_sample()
        e.complete_sample(sample["sample_id"], {"verdict": "AUTO_REAL", "score": 0.1})
    for item in uploaded:
        e.update_curation(item["sample_id"], "approved_for_training", "train")
    revision = e.create_dataset_revision("k_admin", "archive_cap")
    monkeypatch.setenv("VOICEGUARD_MAX_EVAL_ARCHIVE_MB", "1")
    with pytest.raises(e.EvaluationLimitExceeded, match="archive size"):
        e.dataset_archive_entries(revision["revision_id"])


def _scored_batch(e, source, label, flagged, total=10):
    """A completed batch where `flagged` of `total` clips were flagged as fake."""
    batch = e.create_batch("k_admin", "Stress " + source, source, label)
    for i in range(total):
        e.add_upload(batch["batch_id"], f"{i}.wav", io.BytesIO(f"{source}|{i}|{batch['batch_id']}".encode()), 1024)
    e.start_batch(batch["batch_id"])
    for i in range(total):
        sample = e.claim_next_sample()
        verdict = "AUTO_FAKE" if i < flagged else "AUTO_REAL"
        e.record_cpu_usage(sample["sample_id"], sample["attempts"], 0.01)
        e.complete_sample(sample["sample_id"], {"verdict": verdict, "score": 0.99 if i < flagged else 0.01})
    return batch["batch_id"]


def _cell(spots, set_, label, channel):
    row = next(r for r in spots["rows"] if r["set"] == set_ and r["label"] == label)
    return row["cells"].get(channel)


def test_parse_source(evaluation_store):
    e = evaluation_store
    assert e.parse_source("fake_hausa__phone_gsm") == ("hausa", "phone_gsm")
    assert e.parse_source("real_podcast__clean") == ("podcast", "clean")
    assert e.parse_source("elevenlabs_v3") == ("elevenlabs_v3", "clean")


def test_weak_spots_empty(evaluation_store):
    assert evaluation_store.weak_spots() == {"channels": [], "rows": []}


def test_weak_spots_marks_drop_vs_clean(evaluation_store):
    e = evaluation_store
    _scored_batch(e, "fake_hausa__clean", 1, 10)
    _scored_batch(e, "fake_hausa__phone_gsm", 1, 9)
    _scored_batch(e, "fake_hausa__mp3_low", 1, 10)
    _scored_batch(e, "fake_hausa__whatsapp", 1, 8)
    _scored_batch(e, "real_hausa__clean", 0, 0)
    _scored_batch(e, "real_hausa__telegram", 0, 2)
    _scored_batch(e, "real_hausa__replay", 0, 1)
    spots = e.weak_spots()
    assert _cell(spots, "hausa", 1, "phone_gsm")["weak"] is True       # exactly -10 pp
    assert _cell(spots, "hausa", 1, "mp3_low")["weak"] is False
    assert _cell(spots, "hausa", 1, "whatsapp")["weak"] is True        # -20 pp
    assert _cell(spots, "hausa", 1, "whatsapp")["rate"] == 0.8
    assert _cell(spots, "hausa", 0, "telegram")["weak"] is True        # +20 pp false positives
    assert _cell(spots, "hausa", 0, "replay")["weak"] is True          # exactly +10 pp
    assert _cell(spots, "hausa", 1, "clean")["weak"] is False


def test_weak_spots_fallback_without_clean(evaluation_store):
    e = evaluation_store
    _scored_batch(e, "fake_english__whatsapp", 1, 6)
    _scored_batch(e, "fake_english__telegram", 1, 8)
    _scored_batch(e, "real_podcast__whatsapp", 0, 2)
    spots = e.weak_spots()
    assert _cell(spots, "english", 1, "whatsapp")["weak"] is True      # < 70 % catch
    assert _cell(spots, "english", 1, "telegram")["weak"] is False
    assert _cell(spots, "podcast", 0, "whatsapp")["weak"] is True      # > 10 % false positives


def test_weak_spots_latest_batch_per_source_and_order(evaluation_store):
    e = evaluation_store
    _scored_batch(e, "real_hausa__whatsapp", 0, 5)
    latest = _scored_batch(e, "real_hausa__whatsapp", 0, 0)
    _scored_batch(e, "fake_hausa__whatsapp", 1, 10)
    _scored_batch(e, "fake_hausa__clean", 1, 10)
    _scored_batch(e, "fake_arabic__mp3_low", 1, 10)
    spots = e.weak_spots()
    assert spots["channels"] == ["clean", "mp3_low", "whatsapp"]
    assert [(r["set"], r["label"]) for r in spots["rows"]] == [("arabic", 1), ("hausa", 1), ("hausa", 0)]
    cell = _cell(spots, "hausa", 0, "whatsapp")
    assert cell["batch_id"] == latest and cell["rate"] == 0.0 and cell["n"] == 10


def test_weak_spots_all_errors_is_never_weak(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Broken", "fake_igbo__whatsapp", 1)
    e.add_upload(batch["batch_id"], "a.wav", io.BytesIO(b"broken igbo"), 1024)
    e.start_batch(batch["batch_id"])
    sample = e.claim_next_sample()
    e.fail_sample(sample["sample_id"], "decode failed")
    cell = _cell(e.weak_spots(), "igbo", 1, "whatsapp")
    assert cell["n"] == 0 and cell["errors"] == 1 and cell["rate"] is None and cell["weak"] is False


def _sample_ids(e, batch_id):
    return [s["sample_id"] for s in e.get_batch(batch_id, include_samples=True)["samples"]]


def test_bulk_curation_applies_decision_and_keeps_notes(evaluation_store):
    e = evaluation_store
    ids = _sample_ids(e, _scored_batch(e, "fake_hausa__whatsapp", 1, 2, total=3))
    e.update_curation(ids[0], "rejected", note="speaker withdrew")
    out = e.bulk_curation(ids, "train")
    assert out == {"updated": ids, "skipped": []}
    samples = {s["sample_id"]: s for s in e.get_batch(e.get_sample(ids[0])["batch_id"], include_samples=True)["samples"]}
    assert all(samples[i]["curation_status"] == "approved_for_training" and samples[i]["dataset_split"] == "train" for i in ids)
    assert samples[ids[0]]["curation_note"] == "speaker withdrew"         # empty bulk note keeps notes
    e.bulk_curation(ids[:2], "holdout", "future certification")
    samples = {s["sample_id"]: s for s in e.get_batch(e.get_sample(ids[0])["batch_id"], include_samples=True)["samples"]}
    assert samples[ids[0]]["dataset_split"] == "holdout" and samples[ids[0]]["curation_status"] == "holdout_only"
    assert samples[ids[0]]["curation_note"] == "future certification"
    assert samples[ids[2]]["dataset_split"] == "train"
    e.bulk_curation([ids[2]], "not_reviewed")
    assert e.get_sample_public(ids[2])["curation_status"] == "needs_label_review"


def test_bulk_curation_skips_unscored_and_unknown(evaluation_store):
    e = evaluation_store
    scored = _sample_ids(e, _scored_batch(e, "fake_pidgin__clean", 1, 1, total=1))
    pending = e.create_batch("k_admin", "Pending", "fake_pidgin__replay", 1)
    waiting = e.add_upload(pending["batch_id"], "w.wav", io.BytesIO(b"waiting clip"), 1024)["sample_id"]
    out = e.bulk_curation(scored + [waiting, "es_missing"], "validation")
    assert out["updated"] == scored
    assert [s["sample_id"] for s in out["skipped"]] == [waiting, "es_missing"]
    assert "scored" in out["skipped"][0]["reason"] and "not found" in out["skipped"][1]["reason"]


def test_bulk_curation_rejects_bad_decision_and_too_many(evaluation_store):
    e = evaluation_store
    with pytest.raises(ValueError, match="decision"):
        e.bulk_curation(["es_x"], "approve")
    with pytest.raises(ValueError, match="1000"):
        e.bulk_curation(["es_x"] * 1001, "train")


def _res(verdict, w2v=None, aasist=None, rawnet=None, stage2=1):
    return {"verdict": verdict, "w2v": w2v, "aasist": aasist, "rawnet": rawnet, "cascade": {"stage2_chunks": stage2}}


def test_classify_miss_causes(evaluation_store):
    c = evaluation_store.classify_miss
    assert c(1, _res("AUTO_FAKE", 90, 90, 90)) is None                     # correct: not a hard case
    assert c(1, _res("AUTO_REAL", stage2=0)) == "stage1"
    assert c(1, _res("AUTO_REAL", None, 80, 10)) == "incomplete"
    assert c(1, _res("AUTO_REAL", 70, 10, 10)) == "fusion"
    assert c(1, _res("AUTO_REAL", 10, 80, 10)) == "w2v_missed"
    assert c(1, _res("AUTO_REAL", 10, 10, 60)) == "w2v_missed"
    assert c(1, _res("AUTO_REAL", 10, 20, 30)) == "all_missed"
    assert c(0, _res("AUTO_FAKE", stage2=0)) == "stage1"
    assert c(0, _res("AUTO_FAKE", 80, 10, 10)) == "w2v_false_alarm"
    assert c(0, _res("AUTO_FAKE", 20, 90, 10)) == "aasist_false_alarm"
    assert c(0, _res("AUTO_FAKE", 20, 30, 40)) == "fusion"


def _advice_batch(e, source, label, results):
    batch = e.create_batch("k_admin", "Advice " + source, source, label)
    for i, _ in enumerate(results):
        e.add_upload(batch["batch_id"], f"{i}.wav", io.BytesIO(f"adv|{source}|{i}|{batch['batch_id']}".encode()), 1024)
    e.start_batch(batch["batch_id"])
    for result in results:
        sample = e.claim_next_sample()
        e.record_cpu_usage(sample["sample_id"], sample["attempts"], 0.01)
        e.complete_sample(sample["sample_id"], result)
    return batch["batch_id"]


def test_retrain_advice_recommends_wav2vec(evaluation_store):
    e = evaluation_store
    _advice_batch(e, "fake_hausa__phone_gsm", 1, [_res("AUTO_REAL", 10, 85, 20)] * 18 + [_res("AUTO_REAL", 10, 10, 10)] * 4
                  + [_res("AUTO_FAKE", 95, 95, 95)] * 10)
    a = e.retrain_advice()
    assert a["scored"] == 32 and a["hard_cases"] == 22 and a["fake_misses"] == 22 and a["real_false_positives"] == 0
    assert [c["cause"] for c in a["causes"]] == ["w2v_missed", "all_missed"]
    assert a["causes"][0]["count"] == 18 and abs(a["causes"][0]["share"] - 18 / 22) < 1e-9
    assert a["causes"][0]["train"] == "wav2vec" and len(a["causes"][0]["clips"]) == 18
    assert a["recommendation"]["train"] == ["wav2vec"]
    assert 'TRAIN = ["wav2vec"]' in a["recommendation"]["text"]


def test_retrain_advice_aasist_false_alarms(evaluation_store):
    e = evaluation_store
    _advice_batch(e, "real_podcast__whatsapp", 0, [_res("AUTO_FAKE", 20, 90, 10)] * 14 + [_res("AUTO_FAKE", 80, 10, 10)] * 8)
    a = e.retrain_advice()
    assert a["real_false_positives"] == 22
    assert a["recommendation"]["train"] == ["aasist"]
    assert "wav2vec" in a["recommendation"]["text"]                            # 8/22 >= 25%: mentioned as second run


def test_retrain_advice_stage1_dominant(evaluation_store):
    e = evaluation_store
    _advice_batch(e, "fake_english__clean", 1, [_res("AUTO_REAL", stage2=0)] * 15 + [_res("AUTO_REAL", 10, 80, 10)] * 6)
    a = e.retrain_advice()
    assert a["recommendation"]["train"] is None
    assert "screener" in a["recommendation"]["text"].lower()


def test_retrain_advice_not_enough_evidence_and_scope(evaluation_store):
    e = evaluation_store
    assert e.retrain_advice()["recommendation"]["train"] is None
    _advice_batch(e, "fake_hausa__whatsapp", 1, [_res("AUTO_REAL", 10, 85, 20)] * 21)
    _advice_batch(e, "fake_hausa__whatsapp", 1, [_res("AUTO_REAL", 10, 85, 20)] * 3)   # re-test: only this counts
    _advice_batch(e, "fake_arabic__replay", 1, [_res("AUTO_REAL", 10, 85, 20)] * 21)
    assert e.retrain_advice(set_="hausa")["hard_cases"] == 3
    assert "not enough" in e.retrain_advice(set_="hausa")["recommendation"]["text"].lower()
    assert e.retrain_advice(channel="replay")["hard_cases"] == 21
    assert e.retrain_advice(set_="nope")["hard_cases"] == 0
    assert e.retrain_advice()["scope"] == {"set": None, "channel": None}


def test_curation_rejects_unscored_clips_and_bad_training_split(evaluation_store):
    e = evaluation_store
    batch = e.create_batch("k_admin", "Awaiting scoring", "awaiting_scoring", 0)
    uploaded = e.add_upload(batch["batch_id"], "pending.mp3", io.BytesIO(b"pending"), 1024)
    with pytest.raises(ValueError, match="successfully scored"):
        e.update_curation(uploaded["sample_id"], "approved_for_training", "train")

    e.start_batch(batch["batch_id"])
    sample = e.claim_next_sample()
    e.complete_sample(sample["sample_id"], {"verdict": "AUTO_REAL", "score": 0.01})
    with pytest.raises(ValueError, match="train or validation"):
        e.update_curation(sample["sample_id"], "approved_for_training", "holdout")
