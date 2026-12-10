import os, sys
from datetime import datetime, timezone, timedelta
import json
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_AUTH_KEYS", str(tmp_path / "keys.json"))
    import auth
    return auth, str(tmp_path / "keys.json")


def test_create_and_verify(store):
    auth, _ = store
    key_id, plaintext = auth.create_key("Acme Bank")
    rec = auth.verify_key(plaintext)
    assert rec is not None
    assert rec["client"] == "Acme Bank"
    assert rec["key_id"] == key_id
    assert rec["account_id"] == key_id  # old one-key clients remain isolated
    assert "key_sha256" not in rec           # hash never returned to callers


def test_wrong_and_empty_key_rejected(store):
    auth, _ = store
    auth.create_key("Acme")
    assert auth.verify_key("vg_not_a_real_key") is None
    assert auth.verify_key("") is None


def test_revoke(store):
    auth, _ = store
    key_id, plaintext = auth.create_key("Acme")
    assert auth.verify_key(plaintext) is not None
    assert auth.revoke_key(key_id) is True
    assert auth.verify_key(plaintext) is None   # revoked → rejected


def test_plaintext_never_stored(store):
    auth, path = store
    _, plaintext = auth.create_key("Acme")
    raw = open(path, encoding="utf-8").read()
    assert plaintext not in raw               # only the hash is on disk
    assert "key_sha256" in raw


def test_list_omits_hash(store):
    auth, _ = store
    auth.create_key("Acme")
    keys = auth.list_keys()
    assert len(keys) == 1 and "key_sha256" not in keys[0]


def test_explicit_account_groups_keys_without_using_client_label(store):
    auth, _ = store
    _, first = auth.create_key("Acme", account_id="acct_acme")
    _, second = auth.create_key("Acme new label", account_id="acct_acme")
    assert auth.verify_key(first)["account_id"] == "acct_acme"
    assert auth.verify_key(second)["account_id"] == "acct_acme"
    with pytest.raises(ValueError):
        auth.create_key("Bad", account_id="../other")


def test_existing_key_can_be_assigned_to_an_account(store, tmp_path, monkeypatch):
    auth, _ = store
    monkeypatch.setenv("VOICEGUARD_JOBS_DB", str(tmp_path / "jobs.db"))
    key_id, plaintext = auth.create_key("Acme")
    assert auth.assign_account(key_id, "acct_acme") is True
    assert auth.verify_key(plaintext)["account_id"] == "acct_acme"
    assert auth.assign_account("missing", "acct_acme") is False


def test_new_key_expires_at_utc_boundary_and_malformed_expiry_fails_closed(store, monkeypatch):
    auth, path = store
    started = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
    clock = [started]
    monkeypatch.setattr(auth, "_utc_now", lambda: clock[0])
    key_id, plaintext = auth.create_key("Acme", ttl_days=1)
    assert auth.verify_key(plaintext)["key_id"] == key_id
    assert auth.list_keys()[0]["expires_at"] == (started + timedelta(days=1)).isoformat()
    clock[0] = started + timedelta(days=1) - timedelta(microseconds=1)
    assert auth.verify_key(plaintext)
    clock[0] = started + timedelta(days=1)
    assert auth.verify_key(plaintext) is None
    assert auth.list_keys()[0]["expired"] is True
    records = json.loads(open(path, encoding="utf-8").read())
    records[0]["expires_at"] = "2027-01-01T00:00:00"  # no timezone
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(records, stream)
    assert auth.verify_key(plaintext) is None
    records[0]["expires_at"] = "2027-01-01T00:00:00+00:00"
    records[0]["active"] = "true"  # malformed truthy status must fail closed
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(records, stream)
    assert auth.verify_key(plaintext) is None


def test_legacy_key_can_be_given_expiry_without_extension(store, monkeypatch):
    auth, path = store
    started = datetime(2026, 12, 9, tzinfo=timezone.utc)
    clock = [started]
    monkeypatch.setattr(auth, "_utc_now", lambda: clock[0])
    key_id, plaintext = auth.create_key("Legacy")
    records = json.loads(open(path, encoding="utf-8").read())
    del records[0]["expires_at"]
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(records, stream)
    assert auth.verify_key(plaintext)
    assert auth.set_expiry(key_id, 1) is True
    assert auth.set_expiry(key_id, 30) is True
    assert auth.list_keys()[0]["expires_at"] == (started + timedelta(days=1)).isoformat()
    clock[0] = started + timedelta(days=1)
    assert auth.verify_key(plaintext) is None
    assert auth.set_expiry(key_id, 10) is False  # no accidental resurrection


def test_rotation_preserves_account_and_scopes_with_bounded_overlap(store, monkeypatch):
    auth, path = store
    started = datetime(2026, 12, 9, tzinfo=timezone.utc)
    clock = [started]
    monkeypatch.setattr(auth, "_utc_now", lambda: clock[0])
    old_id, old_key = auth.create_key("Acme", ["detect", "evaluations:admin"],
                                      account_id="acct_acme", ttl_days=1)
    new_id, new_key = auth.rotate_key(old_id, overlap_minutes=60, ttl_days=90)
    assert auth.rotate_key(old_id) is None
    assert auth.verify_key(old_key)["key_id"] == old_id
    replacement = auth.verify_key(new_key)
    assert replacement["account_id"] == "acct_acme"
    assert replacement["scopes"] == ["detect", "evaluations:admin"]
    assert replacement["rotated_from"] == old_id
    raw = open(path, encoding="utf-8").read()
    assert old_key not in raw and new_key not in raw
    clock[0] = started + timedelta(minutes=60)
    assert auth.verify_key(old_key) is None
    assert auth.verify_key(new_key)
    assert auth.revoke_key(new_id)
    assert auth.verify_key(new_key) is None


def test_emergency_rotation_revokes_old_key_immediately(store):
    auth, _ = store
    old_id, old_key = auth.create_key("Acme")
    new_id, new_key = auth.rotate_key(old_id, overlap_minutes=0)
    assert auth.verify_key(old_key) is None
    assert auth.verify_key(new_key)["key_id"] == new_id
    assert auth.list_keys()[0]["active"] is False


def test_invalid_ttl_and_corrupt_store_do_not_replace_key_file(store):
    auth, path = store
    for ttl in (0, -1, 3651, 1.5, "1.5"):
        with pytest.raises(ValueError):
            auth.create_key("Bad", ttl_days=ttl)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("not json")
    with pytest.raises(json.JSONDecodeError):
        auth.create_key("Acme")
    assert open(path, encoding="utf-8").read() == "not json"
