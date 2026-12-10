#!/usr/bin/env python3
"""auth.py — VoiceGuard API-key authentication (Phase 7 / C1).

Keys are stored HASHED (SHA-256) in a JSON file; the plaintext is shown once at
creation and never stored. Store path from $VOICEGUARD_AUTH_KEYS (default
auth_keys.json), read per call.

CLI:
    python auth.py create --client "Acme Bank"
    python auth.py set-expiry <key_id> --ttl-days 90
    python auth.py rotate <key_id> --overlap-minutes 60
    python auth.py list
    python auth.py revoke <key_id>
"""
import os, sys, json, hashlib, hmac, secrets, argparse, re, tempfile
from datetime import datetime, timezone, timedelta
from filelock import FileLock


def _path():
    return os.environ.get("VOICEGUARD_AUTH_KEYS", "auth_keys.json")


def _now():
    return _utc_now().isoformat()


def _utc_now():
    return datetime.now(timezone.utc)


def _ttl_days(value=None):
    raw = os.environ.get("VOICEGUARD_API_KEY_TTL_DAYS", "90") if value is None else value
    if isinstance(raw, bool):
        raise ValueError("API key TTL must be an integer from 1 to 3650 days")
    try:
        days = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("API key TTL must be an integer from 1 to 3650 days") from exc
    if str(raw).strip() != str(days) or not 1 <= days <= 3650:
        raise ValueError("API key TTL must be an integer from 1 to 3650 days")
    return days


def _parse_expiry(value):
    if not isinstance(value, str):
        raise ValueError("expiry must be a timezone-aware ISO 8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("expiry must be a timezone-aware ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("expiry must be a timezone-aware ISO 8601 timestamp")
    return parsed.astimezone(timezone.utc)


def _is_current(rec, now=None):
    if rec.get("active") is not True:
        return False
    if "expires_at" not in rec:  # legacy keys stay valid until assigned a TTL
        return True
    try:
        return (now or _utc_now()) < _parse_expiry(rec["expires_at"])
    except (TypeError, ValueError, OverflowError):
        return False  # malformed expiry fails closed


def _hash(plaintext):
    return hashlib.sha256(plaintext.encode()).hexdigest()


def _read():
    p = _path()
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding="utf-8") as f:
            records = json.load(f)
        return records if isinstance(records, list) and all(isinstance(r, dict) for r in records) else []
    except Exception:
        return []                       # missing/corrupt store → no keys (all invalid)


def _read_for_update():
    """Do not overwrite a corrupt key store with an empty replacement."""
    if not os.path.exists(_path()):
        return []
    with open(_path(), encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("API key store must contain a list of records")
    return records


def _write(records):
    p = _path()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(p) or ".",
                                         prefix=".auth-", delete=False) as stream:
            tmp = stream.name
            json.dump(records, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def _account_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,79}", value):
        raise ValueError("account_id must be a stable 3-80 character identifier")
    return value


def create_key(client, scopes=None, account_id=None, ttl_days=None):
    plaintext = "vg_" + secrets.token_urlsafe(32)
    key_id = "k_" + secrets.token_hex(8)  # 64-bit: avoids revoke targeting a colliding id
    if account_id is not None:
        _account_id(account_id)
    now = _utc_now()
    rec = {"key_id": key_id, "client": client, "key_sha256": _hash(plaintext),
           "created_at": now.isoformat(), "expires_at": (now + timedelta(days=_ttl_days(ttl_days))).isoformat(),
           "active": True, "scopes": list(scopes or []), "account_id": account_id or key_id}
    with FileLock(_path() + ".lock", timeout=10):
        records = _read_for_update()
        if any(item.get("key_id") == key_id for item in records):
            raise RuntimeError("generated API key identifier collision")
        records.append(rec)
        _write(records)
    return key_id, plaintext


def verify_key(plaintext):
    if not plaintext:
        return None
    h = _hash(plaintext)
    for rec in _read():
        digest = rec.get("key_sha256")
        if (isinstance(digest, str) and isinstance(rec.get("key_id"), str)
                and isinstance(rec.get("client"), str)
                and hmac.compare_digest(digest, h) and _is_current(rec)):
            public = {k: v for k, v in rec.items() if k != "key_sha256"}
            public["account_id"] = public.get("account_id") or public["key_id"]
            return public
    return None


def list_keys():
    return [{**{k: v for k, v in rec.items() if k != "key_sha256"},
             "expired": rec.get("active", False) and not _is_current(rec)} for rec in _read()]


def revoke_key(key_id):
    with FileLock(_path() + ".lock", timeout=10):
        records = _read_for_update()
        changed = False
        for rec in records:
            if rec.get("key_id") == key_id and rec.get("active"):
                rec["active"] = False
                changed = True
        if changed:
            _write(records)
        return changed


def assign_account(key_id, account_id):
    """Group an existing key with its customer's other keys for shared quotas."""
    _account_id(account_id)
    with FileLock(_path() + ".lock", timeout=10):
        records = _read_for_update()
        for rec in records:
            if rec.get("key_id") == key_id:
                import jobs
                jobs.reassign_key_account(key_id, account_id)
                rec["account_id"] = account_id
                _write(records)
                return True
    return False


def set_expiry(key_id, ttl_days):
    """Assign a finite lifetime to a live legacy key without extending one."""
    days = _ttl_days(ttl_days)
    with FileLock(_path() + ".lock", timeout=10):
        records = _read_for_update()
        now = _utc_now()
        cutoff = now + timedelta(days=days)
        for rec in records:
            if rec.get("key_id") == key_id and _is_current(rec, now):
                if "expires_at" in rec:
                    cutoff = min(cutoff, _parse_expiry(rec["expires_at"]))
                rec["expires_at"] = cutoff.isoformat()
                _write(records)
                return True
    return False


def rotate_key(key_id, overlap_minutes=60, ttl_days=None):
    """Atomically issue a replacement and bound the old key's overlap window.

    The replacement has a new key ID but keeps the account and scopes. Old
    key-owned jobs remain accessible only with the old key during overlap.
    """
    if isinstance(overlap_minutes, bool):
        raise ValueError("overlap must be 0-1440 whole minutes")
    try:
        overlap = int(overlap_minutes)
    except (TypeError, ValueError) as exc:
        raise ValueError("overlap must be 0-1440 whole minutes") from exc
    if str(overlap_minutes).strip() != str(overlap) or not 0 <= overlap <= 1440:
        raise ValueError("overlap must be 0-1440 whole minutes")
    days = _ttl_days(ttl_days)
    with FileLock(_path() + ".lock", timeout=10):
        records = _read_for_update()
        now = _utc_now()
        old = next((rec for rec in records if rec.get("key_id") == key_id), None)
        if old is None or not _is_current(old, now) or old.get("rotated_to"):
            return None
        plaintext = "vg_" + secrets.token_urlsafe(32)
        new_id = "k_" + secrets.token_hex(8)
        if any(rec.get("key_id") == new_id for rec in records):
            raise RuntimeError("generated API key identifier collision")
        cutoff = now + timedelta(minutes=overlap)
        if "expires_at" in old:
            cutoff = min(cutoff, _parse_expiry(old["expires_at"]))
        new = {"key_id": new_id, "client": old["client"],
               "key_sha256": _hash(plaintext), "created_at": now.isoformat(),
               "expires_at": (now + timedelta(days=days)).isoformat(),
               "active": True, "scopes": list(old.get("scopes") or []),
               "account_id": old.get("account_id") or old["key_id"],
               "rotated_from": key_id}
        old["expires_at"] = cutoff.isoformat()
        old["rotated_to"] = new_id
        old["rotated_at"] = now.isoformat()
        if overlap == 0:
            old["active"] = False
        records.append(new)
        _write(records)
        return new_id, plaintext


def main(argv=None):
    p = argparse.ArgumentParser(description="VoiceGuard API-key management")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--client", required=True)
    c.add_argument("--scope", action="append", default=[])
    c.add_argument("--account-id", help="stable account ID shared by this customer's keys")
    c.add_argument("--ttl-days", type=int, help="lifetime for the new key (default: VOICEGUARD_API_KEY_TTL_DAYS or 90)")
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("key_id")
    a = sub.add_parser("assign-account")
    a.add_argument("key_id")
    a.add_argument("account_id")
    e = sub.add_parser("set-expiry")
    e.add_argument("key_id")
    e.add_argument("--ttl-days", type=int, required=True)
    rot = sub.add_parser("rotate")
    rot.add_argument("key_id")
    rot.add_argument("--overlap-minutes", type=int, default=60)
    rot.add_argument("--ttl-days", type=int, help="lifetime for the replacement key")
    args = p.parse_args(argv)
    if args.cmd == "create":
        key_id, plaintext = create_key(args.client, args.scope, args.account_id, args.ttl_days)
        print(f"key_id: {key_id}")
        print(f"API key (shown ONCE — store it now): {plaintext}")
    elif args.cmd == "list":
        for rec in list_keys():
            state = "REVOKED" if not rec["active"] else ("EXPIRED" if rec["expired"] else "active ")
            print(f"  {rec['key_id']}  {state}  {rec['client']}  {rec['created_at'][:19]}"
                  f"  expires={rec.get('expires_at', 'legacy-unset')}")
    elif args.cmd == "revoke":
        print("revoked" if revoke_key(args.key_id) else "no active key with that id")
    elif args.cmd == "assign-account":
        print("assigned" if assign_account(args.key_id, args.account_id) else "key not found")
    elif args.cmd == "set-expiry":
        print("assigned" if set_expiry(args.key_id, args.ttl_days) else "key not found or inactive")
    elif args.cmd == "rotate":
        replacement = rotate_key(args.key_id, args.overlap_minutes, args.ttl_days)
        if replacement is None:
            print("key not found, inactive, expired, or already rotated", file=sys.stderr)
            return 1
        key_id, plaintext = replacement
        print(f"key_id: {key_id}")
        print(f"API key (shown ONCE — store it now): {plaintext}")
        print(f"Old key expires within {args.overlap_minutes} minute(s)")


if __name__ == "__main__":
    raise SystemExit(main())
