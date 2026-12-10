# tests/test_api.py
import json, os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient

pytestmark = pytest.mark.weights

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE_NAME = "fake_noizai_a4cd.mp3"
FAKE = os.path.join(REPO, "tests/golden_clips", FAKE_NAME)

# The expected verdict/score come from the golden manifest — the same source
# test_golden.py pins against — rather than being hardcoded here. Hardcoded
# copies go stale silently: this assertion sat at LIKELY_FAKE/0.8167 while the
# manifest and the detector both said AUTO_FAKE/0.9235, and nothing caught it
# because the weights CI tier never got far enough to run.
with open(os.path.join(REPO, "tests/golden_manifest.json"), encoding="utf-8") as _f:
    _GOLDEN = json.load(_f)
GOLDEN_FAKE = _GOLDEN["clips"][FAKE_NAME]
SCORE_TOL = _GOLDEN.get("score_tol", 1e-3)


@pytest.fixture(scope="module")
def auth_key(tmp_path_factory):
    d = tmp_path_factory.mktemp("c2")
    os.environ["VOICEGUARD_AUTH_KEYS"] = str(d / "keys.json")
    os.environ["VOICEGUARD_JOBS_DB"] = str(d / "jobs.db")
    os.environ["VOICEGUARD_JOBS_INPUT"] = str(d / "jobs_input")
    import auth
    _, key = auth.create_key("test-client")
    return key


@pytest.fixture(scope="module")
def other_key(auth_key):
    import auth
    _, key = auth.create_key("other-client")
    return key


@pytest.fixture(scope="module")
def admin_key(auth_key):
    import auth
    _, key = auth.create_key("evaluation-admin", scopes=["admin"])
    return key


@pytest.fixture(scope="module")
def client(auth_key):
    import api
    with TestClient(api.app) as c:
        yield c


def _hdr(key):
    return {"Authorization": f"Bearer {key}"}


def test_ping_open(client):
    r = client.get("/ping")                       # no key — health endpoint is open
    assert r.status_code == 200 and r.json()["version"] == "V9"


def test_detect_requires_key(client):
    with open(FAKE, "rb") as f:
        r = client.post("/detect", files={"file": ("fake.mp3", f, "audio/mpeg")})
    assert r.status_code == 401


def test_detect_bad_key(client):
    with open(FAKE, "rb") as f:
        r = client.post("/detect", files={"file": ("fake.mp3", f, "audio/mpeg")},
                        headers=_hdr("vg_wrong"))
    assert r.status_code == 401


def test_detect_valid_key_returns_202(client, auth_key):
    with open(FAKE, "rb") as f:
        r = client.post("/detect", files={"file": ("fake.mp3", f, "audio/mpeg")},
                        headers=_hdr(auth_key))
    assert r.status_code == 202
    j = r.json()
    assert j["status"] == "queued" and j["job_id"].startswith("j_")
    assert j["status_url"] == f"/jobs/{j['job_id']}"


def test_jobs_requires_key(client):
    assert client.get("/jobs/j_deadbeef").status_code == 401


def test_jobs_wrong_owner_404(client, auth_key, other_key):
    with open(FAKE, "rb") as f:
        job_id = client.post("/detect", files={"file": ("fake.mp3", f, "audio/mpeg")},
                             headers=_hdr(auth_key)).json()["job_id"]
    assert client.get(f"/jobs/{job_id}", headers=_hdr(other_key)).status_code == 404   # not owner
    assert client.get(f"/jobs/{job_id}", headers=_hdr(auth_key)).status_code == 200    # owner


def test_detect_async_e2e(client, auth_key):
    with open(FAKE, "rb") as f:
        job_id = client.post("/detect", files={"file": ("fake.mp3", f, "audio/mpeg")},
                             headers=_hdr(auth_key)).json()["job_id"]
    # queued before the worker runs
    assert client.get(f"/jobs/{job_id}", headers=_hdr(auth_key)).json()["status"] == "queued"
    # drive the worker (FIFO), draining any jobs earlier tests left queued in the
    # shared module-scoped DB, until THIS job reaches a terminal state.
    import worker
    for _ in range(20):
        r = client.get(f"/jobs/{job_id}", headers=_hdr(auth_key))
        if r.json()["status"] in ("done", "error"):
            break
        assert worker.process_one() is True   # a job was available to process
    r = client.get(f"/jobs/{job_id}", headers=_hdr(auth_key))
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "done"
    assert j["result"]["verdict"] == GOLDEN_FAKE["verdict"]
    assert abs(j["result"]["score"] - GOLDEN_FAKE["score"]) < SCORE_TOL


@pytest.mark.parametrize("path", ["/drift", "/drift/latest", "/drift/history", "/drift/baseline"])
def test_drift_requires_operator_scope(client, auth_key, admin_key, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=_hdr(auth_key)).status_code == 403
    assert client.get(path, headers=_hdr(admin_key)).status_code in (200, 404)
    if path == "/drift":
        assert "output_dir" not in client.get(path, headers=_hdr(admin_key)).json()


@pytest.mark.parametrize("path", ["/admin%2Fevaluations", "/admin%2fevaluations",
                                  "/admin%2Fevaluations%2Fapi%2Fbatches", "/admin%252Fevaluations"])
def test_encoded_slash_paths_are_refused(client, path):
    # A proxy (Cloudflare Access on /admin) sees '/admin%2Fevaluations' as a different
    # path; the server must not decode it into '/admin/evaluations' and serve it.
    r = client.get(path)
    assert r.status_code == 404
    assert "Evaluation Dashboard" not in r.text


def test_normal_paths_still_served(client):
    assert client.get("/ping").status_code == 200
    assert client.get("/admin/evaluations").status_code == 200


def test_evaluation_dashboard_requires_admin_scope(client, auth_key, admin_key):
    assert client.get("/admin/evaluations").status_code == 200  # UI shell contains no data
    assert client.get("/admin/evaluations/api/batches", headers=_hdr(auth_key)).status_code == 403
    assert client.get("/admin/evaluations/api/batches", headers=_hdr(admin_key)).status_code == 200


def test_weak_spots_requires_admin(client, auth_key, admin_key):
    assert client.get("/admin/evaluations/api/weak-spots", headers=_hdr(auth_key)).status_code == 403
    r = client.get("/admin/evaluations/api/weak-spots", headers=_hdr(admin_key))
    assert r.status_code == 200 and set(r.json()) == {"channels", "rows"}


def test_retrain_advice_requires_admin(client, auth_key, admin_key):
    url = "/admin/evaluations/api/retrain-advice?set=hausa&channel=whatsapp"
    assert client.get(url, headers=_hdr(auth_key)).status_code == 403
    r = client.get(url, headers=_hdr(admin_key))
    assert r.status_code == 200 and r.json()["scope"] == {"set": "hausa", "channel": "whatsapp"}


def test_bulk_curation_endpoint(client, auth_key, admin_key):
    url = "/admin/evaluations/api/curation/bulk"
    body = {"sample_ids": ["es_missing"], "decision": "train"}
    assert client.post(url, json=body, headers=_hdr(auth_key)).status_code == 403
    r = client.post(url, json=body, headers=_hdr(admin_key))
    assert r.status_code == 200 and r.json()["updated"] == [] and r.json()["skipped"][0]["sample_id"] == "es_missing"
    assert client.post(url, json={**body, "decision": "approve"}, headers=_hdr(admin_key)).status_code == 400


def test_evaluation_batch_upload_and_queue(client, admin_key):
    r = client.post("/admin/evaluations/api/batches", headers=_hdr(admin_key), data={
        "name": "CI evaluation batch", "source": "ci_fake", "label": "1", "notes": "test only",
    })
    assert r.status_code == 201
    batch_id = r.json()["batch_id"]
    r = client.post(f"/admin/evaluations/api/batches/{batch_id}/files", headers=_hdr(admin_key),
                    files=[("files", ("sample.mp3", b"not a real mp3", "audio/mpeg"))])
    assert r.status_code == 200 and len(r.json()["uploaded"]) == 1
    r = client.post(f"/admin/evaluations/api/batches/{batch_id}/run", headers=_hdr(admin_key))
    assert r.status_code == 202 and r.json()["status"] == "queued"

    # The protected dashboard APIs expose a review manifest and the original
    # evidence file without leaking the volume's stored_path in JSON.
    import evaluations
    claimed = evaluations.claim_next_sample()
    evaluations.complete_sample(claimed["sample_id"], {"verdict": "AUTO_REAL", "score": 0.1,
                                                         "lcnn": 8.0, "ensemble": 10.0})
    detail = client.get(f"/admin/evaluations/api/batches/{batch_id}", headers=_hdr(admin_key))
    sample = detail.json()["samples"][0]
    assert detail.status_code == 200 and sample["outcome"]["kind"] == "false_negative"
    assert "stored_path" not in sample
    export = client.get(f"/admin/evaluations/api/batches/{batch_id}/hard-cases.csv", headers=_hdr(admin_key))
    assert export.status_code == 200 and "false_negative" in export.text
    audio = client.get(f"/admin/evaluations/api/samples/{sample['sample_id']}/audio", headers=_hdr(admin_key))
    assert audio.status_code == 200 and audio.content == b"not a real mp3"


def test_detect_missing_file_400(client, auth_key):
    r = client.post("/detect", headers=_hdr(auth_key))     # valid key, no file
    assert r.status_code == 400
    assert "No file provided" in r.json().get("error", "")


def test_detect_oversize_413(client, auth_key, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_MAX_UPLOAD_MB", "1")     # 1 MB limit for this test
    blob = b"\0" * 1_200_000                                # ~1.2 MB > 1 MB
    r = client.post("/detect", files={"file": ("big.wav", blob, "audio/wav")},
                    headers=_hdr(auth_key))
    assert r.status_code == 413
    assert r.json().get("max_mb") == 1


def test_cors_is_not_wildcard_by_default(client):
    r = client.get("/ping", headers={"Origin": "https://evil.example"})
    assert r.headers.get("access-control-allow-origin") != "*"
