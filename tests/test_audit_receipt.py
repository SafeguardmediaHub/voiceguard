"""Audit failures must be explicit and never claim a durable reference."""

import audit_receipt


def test_recorded_receipt_uses_durable_entry(monkeypatch):
    captured = {}

    class Log:
        def append(self, **kwargs):
            captured.update(kwargs)
            return {"audit_id": kwargs["audit_id"], "entry_hash": "f" * 64,
                    "timestamp": "2026-12-08T00:00:00+00:00"}

    monkeypatch.setattr(audit_receipt.governance, "AuditLog", Log)
    result = audit_receipt.record_detection("aud_test", "a" * 64, "AUTO_FAKE", 0.9,
                                            {"bundle": "v9i"}, "b" * 64)
    assert result["audit_status"] == "recorded"
    assert result["audit_id"] == "aud_test"
    assert result["audit_entry_hash"] == "f" * 64
    assert captured["extra"] == {"bundle_sha256": "b" * 64}


def test_failed_append_has_no_audit_id_or_receipt(monkeypatch):
    class BrokenLog:
        def append(self, **_kwargs):
            raise OSError("synthetic audit storage failure")

    monkeypatch.setattr(audit_receipt.governance, "AuditLog", BrokenLog)
    result = audit_receipt.record_detection("aud_test", "a" * 64, "AUTO_REAL", 0.1,
                                            {"bundle": "v9i"}, "b" * 64)
    assert result == {"audit_status": "unavailable", "audit_id": None,
                      "audit_entry_hash": None, "audit_timestamp": None}
