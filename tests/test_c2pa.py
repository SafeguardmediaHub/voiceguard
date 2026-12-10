import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import c2pa_validation as cv
import json
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CLIP = os.path.join(HERE, "golden_clips", "fake_noizai_a4cd.mp3")


def test_no_manifest_is_neutral():
    r = cv.validate_c2pa(CLIP)
    assert r["available"] is True
    assert r["format_supported"] is True
    assert r["has_credentials"] is False
    assert r["lean"] == "neutral"


def test_unsupported_format():
    r = cv.validate_c2pa("clip.xyz")
    assert r["format_supported"] is False
    assert r["has_credentials"] is False
    assert r["lean"] == "neutral"


def test_scan_detects_ai_source_type():
    store = {"active_manifest": "m1", "manifests": {"m1": {"assertions": [
        {"label": "c2pa.actions", "data": {"actions": [
            {"action": "c2pa.created",
             "digitalSourceType":
                 "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"}]}}]}}}
    types = cv._scan_source_types(store)
    assert "trainedalgorithmicmedia" in types
    assert any(t in cv._AI_SOURCE_TYPES for t in types)


def test_scan_detects_capture_source_type():
    store = {"m": [{"digital_source_type":
                    "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"}]}
    types = cv._scan_source_types(store)
    assert "digitalcapture" in types
    assert any(t in cv._CAPTURE_SOURCE_TYPES for t in types)


@pytest.mark.parametrize("valid,expected_lean,expected_ai", [
    (True, "toward_real", False), (False, "neutral", False),
    (None, "neutral", False),
])
def test_capture_claim_requires_valid_signature(monkeypatch, valid, expected_lean, expected_ai):
    store = {"active_manifest": "active", "manifests": {"active": {
        "assertions": [{"digitalSourceType": "http://example.test/digitalCapture"}]}}}

    class Reader:
        @staticmethod
        def try_create(_path):
            return Reader()

        def is_valid(self):
            if valid is None:
                raise RuntimeError("synthetic validation uncertainty")
            return valid

        def get_validation_state(self):
            return "Valid" if valid else "Unknown"

        def json(self):
            return json.dumps(store)

        def close(self):
            pass

    monkeypatch.setattr(cv, "_C2PA_LIB", True)
    monkeypatch.setattr(cv, "c2pa", type("FakeC2PA", (), {"Reader": Reader}))
    result = cv.validate_c2pa("synthetic.wav")
    assert result["lean"] == expected_lean
    assert result["ai_generated"] is expected_ai
    if valid is not True:
        assert "untrusted" in result["summary"]


def test_inactive_manifest_ai_claim_is_ignored(monkeypatch):
    store = {"active_manifest": "active", "manifests": {
        "active": {"assertions": [], "ingredients": [
            {"digitalSourceType": "trainedAlgorithmicMedia"}]},
        "inactive": {"assertions": [{"digitalSourceType": "trainedAlgorithmicMedia"}]}}}

    class Reader:
        @staticmethod
        def try_create(_path):
            return Reader()

        def is_valid(self):
            return True

        def get_validation_state(self):
            return "Valid"

        def json(self):
            return json.dumps(store)

        def close(self):
            pass

    monkeypatch.setattr(cv, "_C2PA_LIB", True)
    monkeypatch.setattr(cv, "c2pa", type("FakeC2PA", (), {"Reader": Reader}))
    result = cv.validate_c2pa("synthetic.wav")
    assert result["lean"] == "neutral"
    assert result["ai_generated"] is False
