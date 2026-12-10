"""VoiceGuard model-flow hub: bundles, registry, active pointer.

A *bundle* is the atomic deployable unit — the 7 co-calibrated V9 artifacts
plus a bundle.json manifest. See docs/superpowers/specs/2026-07-07-model-flow-hub-design.md.
"""
import os, sys, json, shutil, argparse, hashlib, re
from datetime import datetime, timezone

from governance import sha256_file, sha256_bytes, canonical_json
import remote_store

STORE_DIR      = os.environ.get("VOICEGUARD_MODEL_STORE", "model_store")
REGISTRY_FILE  = "registry.jsonl"     # under STORE_DIR
ACTIVE_FILE    = "ACTIVE.json"        # under STORE_DIR
APPROVED_FILE  = "APPROVED.json"      # source-controlled release approval, never from Spaces

BUNDLE_FILES = {
    "aasist.pt", "wav2vec.pt", "rawnet.pt",
    "xgb.json", "cal.json", "thresholds.json", "lcnn.pt",
}

# Versions that must never become active again, with the reason (shown on refusal).
# v9: its aasist.pt is the from-scratch V9 architecture (bn0 / sinc.hamming /
# sinc.n_ shape [1,63]); the current detector.py AASIST class expects the V8 shape,
# so loading v9 raises at startup — a rollback to it would CRASH the service, not
# merely serve a weak model. See docs/MODEL_INVENTORY.md §9 and REMEDIATION_PLAN M7.
BLOCKED_VERSIONS = {
    "v9": "aasist.pt is the collapsed from-scratch V9 arch; current detector.py "
          "cannot load it (would crash on startup). See REMEDIATION_PLAN M7.",
}

# Generic/placeholder actors are rejected: promotion and rollback are production
# changes and ISO 42001 change control expects a named, accountable human.
_GENERIC_ACTORS = {"", "cli", "unknown", "none", "n/a", "na", "admin", "root", "user"}


class BundleError(Exception):
    pass


def _safe_version(value):
    if (not isinstance(value, str) or
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value) or
            ".." in value):
        raise BundleError("invalid model bundle version")
    return value


def _require_named_actor(actor):
    """Raise unless `actor` looks like a real, named approver (not a placeholder)."""
    a = (actor or "").strip()
    if a.lower() in _GENERIC_ACTORS or len(a) < 3:
        raise BundleError(
            f"a named human approver is required (got {actor!r}); "
            "pass --actor \"firstname.lastname\" — promotion/rollback is a production "
            "change and must be attributable (ISO 42001 change control).")


def _now():
    return datetime.now(timezone.utc).isoformat()


def write_manifest(bundle_dir, meta):
    """Compute sha256 of each of the 7 files, merge into meta['files'],
    write bundle.json, return its path."""
    files = {}
    for name in sorted(BUNDLE_FILES):
        p = os.path.join(bundle_dir, name)
        if not os.path.exists(p):
            raise BundleError(f"cannot write manifest: missing {name} in {bundle_dir}")
        files[name] = {"sha256": sha256_file(p)}
    manifest = dict(meta)
    manifest["files"] = files
    manifest.setdefault("created_at", _now())
    path = os.path.join(bundle_dir, "bundle.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def read_manifest(bundle_dir):
    with open(os.path.join(bundle_dir, "bundle.json"), encoding="utf-8") as f:
        return json.load(f)


def validate_bundle(bundle_dir):
    """Raise BundleError unless all 7 files + bundle.json are present and each
    file's sha256 matches the manifest."""
    if not os.path.exists(os.path.join(bundle_dir, "bundle.json")):
        raise BundleError(f"no bundle.json in {bundle_dir}")
    manifest = read_manifest(bundle_dir)
    recorded = manifest.get("files", {})
    for name in BUNDLE_FILES:
        p = os.path.join(bundle_dir, name)
        if not os.path.exists(p):
            raise BundleError(f"missing bundle file: {name}")
        if name not in recorded:
            raise BundleError(f"manifest has no hash for: {name}")
        actual = sha256_file(p)
        if actual != recorded[name]["sha256"]:
            raise BundleError(f"sha256 mismatch for {name} "
                              f"(disk {actual[:12]} != manifest {recorded[name]['sha256'][:12]})")


def verify_approved_bundle(bundle_dir, store_dir=STORE_DIR):
    """Require a digest approved outside the remote model artifact store.

    APPROVED.json is reviewed with application source. The remote bundle may
    supply its own file hashes, but cannot change this expected manifest digest.
    The caller must also run validate_bundle to check every artifact against the
    approved manifest. Fail closed when approval is missing or malformed.
    """
    approval_path = os.path.join(store_dir, APPROVED_FILE)
    try:
        with open(approval_path, encoding="utf-8") as stream:
            approval = json.load(stream)
        version = approval["version"]
        expected = approval["bundle_sha256"]
        if (not isinstance(version, str) or not version or
                not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("invalid approved bundle fields")
        with open(os.path.join(bundle_dir, "bundle.json"), "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if read_manifest(bundle_dir).get("version") != version or actual != expected:
            raise BundleError("model bundle does not match the source-approved digest")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise BundleError("source-approved model bundle is missing or invalid") from exc
    validate_bundle(bundle_dir)


class Registry:
    def __init__(self, store_dir=STORE_DIR):
        self.store_dir = store_dir
        os.makedirs(self.store_dir, exist_ok=True)
        self.registry_path = os.path.join(self.store_dir, REGISTRY_FILE)
        self.active_path = os.path.join(self.store_dir, ACTIVE_FILE)

    # ── registry.jsonl ──
    def _read_registry(self):
        if not os.path.exists(self.registry_path):
            return []
        out = []
        with open(self.registry_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def register_bundle(self, bundle_dir):
        validate_bundle(bundle_dir)
        manifest = read_manifest(bundle_dir)
        version = manifest["version"]
        if any(e["version"] == version for e in self._read_registry()):
            raise BundleError(f"version already registered: {version}")
        entry = {
            "version": version,
            "registered_at": _now(),
            "dir": os.path.abspath(bundle_dir),
            "files": {n: v["sha256"] for n, v in manifest["files"].items()},
            "manifest": manifest,
        }
        with open(self.registry_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return version

    def list_bundles(self):
        return list(reversed(self._read_registry()))

    def get_bundle(self, version):
        for e in self._read_registry():
            if e["version"] == version:
                return e
        return None

    def integrity_problems(self, version):
        """Recompute every artifact's SHA-256 and compare with the hash recorded in
        registry.jsonl. Returns a list of human-readable problems; empty means the
        bundle on disk is exactly what was registered.

        registry.jsonl is the reference, not the bundle's own bundle.json: an
        attacker who rewrote the weights could rewrite bundle.json alongside them,
        but the registry entry is a separate, append-only record.

        Returns None if `version` is not registered at all — a distinct outcome
        from "registered and intact" that callers must not conflate.
        """
        e = self.get_bundle(version)
        if e is None:
            return None
        # Registry entries preserve the directory from the machine that pulled
        # or registered the bundle.  A bundle baked into a Docker image therefore
        # has a stale build-host path; verify it from this registry's local store
        # instead when that original directory is unavailable.
        bundle_dir = e["dir"]
        local_bundle_dir = os.path.join(self.store_dir, version)
        if not os.path.isdir(bundle_dir) and os.path.isdir(local_bundle_dir):
            bundle_dir = local_bundle_dir
        problems = []
        for name, recorded_sha in sorted(e["files"].items()):
            p = os.path.join(bundle_dir, name)
            if not os.path.exists(p):
                problems.append(f"{name}: missing from {bundle_dir}")
                continue
            actual = sha256_file(p)
            if actual != recorded_sha:
                problems.append(
                    f"{name}: sha256 {actual[:12]} != registered {recorded_sha[:12]}")
        return problems

    def verify_integrity(self, version):
        return self.integrity_problems(version) == []

    # ── ACTIVE.json (pointer) ──
    def _read_active_log(self):
        if not os.path.exists(self.active_path):
            return []
        with open(self.active_path, encoding="utf-8") as f:
            return json.load(f)

    def get_active(self):
        log = self._read_active_log()
        return log[-1]["version"] if log else None

    def _append_active(self, version, prev_version, actor, reason):
        log = self._read_active_log()
        prev_sha = log[-1]["entry_sha"] if log else "GENESIS"
        entry = {
            "seq": len(log),
            "version": version,
            "prev_version": prev_version,
            "activated_at": _now(),
            "actor": actor,
            "reason": reason,
            "prev_sha": prev_sha,
        }
        entry["entry_sha"] = sha256_bytes(
            (canonical_json({k: entry[k] for k in entry if k != "entry_sha"})
             + prev_sha).encode())
        log.append(entry)
        # Atomic write: write to a temp file then os.replace (atomic on the same
        # filesystem, POSIX + Windows), so a crash mid-write can never corrupt
        # the existing tamper-evident pointer log — you get either the old
        # complete file or the new complete file, never a partial one.
        tmp_path = self.active_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
        os.replace(tmp_path, self.active_path)

    def promote(self, version, actor="cli", reason=""):
        _require_named_actor(actor)
        if version in BLOCKED_VERSIONS:
            raise BundleError(f"{version} is blocked from activation: {BLOCKED_VERSIONS[version]}")
        if self.get_bundle(version) is None:
            raise BundleError(f"cannot promote unregistered version: {version}")
        if not self.verify_integrity(version):
            raise BundleError(f"integrity check failed for {version}; refusing to promote")
        prev = self.get_active()
        self._append_active(version, prev_version=prev, actor=actor, reason=reason)

    def rollback(self, actor="cli", reason=""):
        _require_named_actor(actor)
        log = self._read_active_log()
        if not log or log[-1].get("prev_version") is None:
            raise BundleError("no previous active version to roll back to")
        target = log[-1]["prev_version"]
        if target in BLOCKED_VERSIONS:
            raise BundleError(
                f"cannot roll back to {target}: {BLOCKED_VERSIONS[target]} "
                f"Promote a specific safe version explicitly instead.")
        self._append_active(target, prev_version=log[-1]["version"],
                            actor=actor, reason=reason or "rollback")
        return target

    def verify_active_chain(self):
        prev_sha = "GENESIS"
        for entry in self._read_active_log():
            expect = sha256_bytes(
                (canonical_json({k: entry[k] for k in entry if k != "entry_sha"})
                 + prev_sha).encode())
            if expect != entry.get("entry_sha") or entry.get("prev_sha") != prev_sha:
                return False
            prev_sha = entry["entry_sha"]
        return True

    # ── remote store (DigitalOcean Spaces) ──
    def push(self, version, client=None):
        """Upload bundle <version> (7 files + bundle.json) to Spaces and refresh the remote
        ACTIVE.json + registry.jsonl. Verifies local integrity first — never push a corrupt
        bundle."""
        entry = self.get_bundle(version)
        if entry is None:
            raise BundleError(f"cannot push unregistered version: {version}")
        if not self.verify_integrity(version):
            raise BundleError(f"integrity check failed for {version}; refusing to push")
        if client is None:
            client = remote_store.make_client()
        bucket, prefix = remote_store.bucket_prefix()
        for name in sorted(BUNDLE_FILES | {"bundle.json"}):
            remote_store.upload_file(client, bucket, f"{prefix}/bundles/{version}/{name}",
                                     os.path.join(entry["dir"], name))
        if os.path.exists(self.active_path):
            remote_store.upload_file(client, bucket, f"{prefix}/ACTIVE.json", self.active_path)
        if os.path.exists(self.registry_path):
            remote_store.upload_file(client, bucket, f"{prefix}/registry.jsonl", self.registry_path)
        return version

    def push_active(self, client=None):
        active = self.get_active()
        if active is None:
            raise BundleError("no active version to push")
        return self.push(active, client=client)

    def pull(self, version=None, client=None):
        """Download a bundle from Spaces into store_dir, verify every file's sha256 against its
        manifest, register it locally (correct local dir), and — when it is the remote-active
        version — write ACTIVE.json verbatim so the tamper-evident chain still verifies.
        Fails closed: a sha256 mismatch raises BundleError and never activates the bundle."""
        if version is not None:
            _safe_version(version)
        if client is None:
            client = remote_store.make_client()
        bucket, prefix = remote_store.bucket_prefix()

        active_bytes = remote_store.download_bytes(client, bucket, f"{prefix}/ACTIVE.json")
        remote_active = json.loads(active_bytes)[-1]["version"] if active_bytes else None
        if version is None:
            if remote_active is None:
                raise BundleError("remote store has no active pointer (ACTIVE.json); pass a version")
            version = remote_active
        _safe_version(version)

        bundle_dir = os.path.join(self.store_dir, version)
        os.makedirs(bundle_dir, exist_ok=True)
        for name in sorted(BUNDLE_FILES | {"bundle.json"}):
            remote_store.download_file(client, bucket, f"{prefix}/bundles/{version}/{name}",
                                       os.path.join(bundle_dir, name))
        validate_bundle(bundle_dir)                        # raises BundleError on sha256 mismatch
        if read_manifest(bundle_dir).get("version") != version:
            raise BundleError("downloaded bundle version differs from requested version")
        if os.environ.get("VOICEGUARD_REQUIRE_APPROVED_BUNDLE") == "1":
            verify_approved_bundle(bundle_dir, self.store_dir)

        if self.get_bundle(version) is None:
            self.register_bundle(bundle_dir)               # local entry with correct local dir
        if active_bytes is not None and version == remote_active:
            # verbatim bytes (keeps verify_active_chain valid), written atomically via
            # temp + os.replace — same crash-safe pattern as _append_active, so a crash
            # mid-write can't corrupt the tamper-evident pointer log.
            tmp_path = self.active_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(active_bytes)
            os.replace(tmp_path, self.active_path)
        return version


def _build_cli():
    p = argparse.ArgumentParser(description="VoiceGuard model-flow registry")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("active")
    r = sub.add_parser("register"); r.add_argument("bundle_dir")
    pr = sub.add_parser("promote"); pr.add_argument("version")
    pr.add_argument("--actor", default="cli",
                    help="named human approver, e.g. \"firstname.lastname\" (REQUIRED — "
                         "generic values like 'cli' are rejected)")
    pr.add_argument("--reason", default="")
    pr.add_argument("--restart", action="store_true",
                    help="run $VOICEGUARD_RESTART_CMD after promoting")
    pr.add_argument("--skip-health", action="store_true",
                    help="skip the per-sub-model health gate (records the skip in the reason)")
    pr.add_argument("--health-min-spread", type=float, default=0.05,
                    help="collapse floor passed to the health gate (default 0.05)")
    rb = sub.add_parser("rollback")
    rb.add_argument("--actor", default="cli",
                    help="named human approver, e.g. \"firstname.lastname\" (REQUIRED)")
    rb.add_argument("--reason", default=""); rb.add_argument("--restart", action="store_true")
    vf = sub.add_parser("verify"); vf.add_argument("version")
    ps = sub.add_parser("push"); ps.add_argument("version", nargs="?"); ps.add_argument("--active", action="store_true")
    pl = sub.add_parser("pull"); pl.add_argument("version", nargs="?"); pl.add_argument("--active", action="store_true")
    dt = sub.add_parser("derive-thresholds",
                        help="clone a registered bundle with a reviewed threshold-only policy candidate")
    dt.add_argument("source_version")
    dt.add_argument("version")
    dt.add_argument("--likely-real", type=float, default=0.30)
    dt.add_argument("--to-review", type=float, default=0.45)
    sub.add_parser("migrate-v9")
    lg = sub.add_parser("log"); lg.add_argument("version")
    return p


def _run_health_gate(version, min_spread=0.05):
    """Run the per-sub-model health check against `version` as a CANDIDATE, before
    it is promoted. Loads the candidate via $VOICEGUARD_FORCE_BUNDLE (no live-pointer
    flip) in a subprocess (detector loads its models at import).

    Returns (ok: bool, detail: str). ok is False on a collapsed sub-model; a
    missing probe set is a distinct "cannot certify" outcome the caller must
    decide on. This exists because the AASIST V9 collapse passed every existing
    gate — all of which check ENSEMBLE output, not per-sub-model contribution.
    See docs/GRC_CONTROL_PACK.md G1/R4 and scripts/submodel_health.py.
    """
    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "scripts", "submodel_health.py")
    if not os.path.exists(script):
        return False, f"health script not found: {script}"
    env = dict(os.environ, VOICEGUARD_FORCE_BUNDLE=version)
    proc = subprocess.run(
        [sys.executable, script, "--json", "--min-spread", str(min_spread)],
        env=env, capture_output=True, text=True)
    # The health script emits one sentinel-prefixed JSON line on stdout (even on a
    # FAIL exit); detector's import prints a lot of other noise there, so we grep
    # for the prefix rather than parsing the whole stream. Absent prefix => the
    # candidate did not even produce a result (failed to load, or no probe data).
    prefix = "HEALTH_RESULT_JSON "
    error_prefix = "HEALTH_ERROR "
    result = None
    reported_error = None
    for line in proc.stdout.splitlines():
        if line.startswith(prefix):
            try:
                result = json.loads(line[len(prefix):])
            except Exception:
                result = None
            break
        if line.startswith(error_prefix):
            reported_error = line[len(error_prefix):].strip()
    if result is None:
        # Prefer the script's own sentinel-marked reason. Falling back to raw
        # stderr buries it under the transformers/model-loading banner, which is
        # what an operator would otherwise have to read to learn that ffmpeg is
        # missing.
        return None, (reported_error or proc.stderr.strip() or proc.stdout.strip()
                      or "health check produced no result")
    if result.get("passed"):
        weak = ", ".join(result.get("weak", [])) or "none"
        return True, (f"all sub-models varied (no collapse); weak-but-alive: {weak} "
                      f"[probe {result['n_real']}real/{result['n_fake']}fake]")
    return False, f"COLLAPSED sub-model(s): {', '.join(result.get('collapsed', []))}"


def _maybe_restart(do_restart):
    if not do_restart:
        return
    cmd = os.environ.get("VOICEGUARD_RESTART_CMD")
    if not cmd:
        print("  (--restart given but VOICEGUARD_RESTART_CMD is unset; restart the server manually)")
        return
    print(f"  restarting server: {cmd}")
    os.system(cmd)


def derive_threshold_bundle(source_version, version, likely_real=0.30, to_review=0.45,
                            store_dir=STORE_DIR):
    """Create a new registered bundle with unchanged weights and new policy bands.

    Thresholds are part of the atomic bundle because changing them changes what
    production returns. This helper never promotes the candidate; an operator must
    evaluate it and approve promotion separately.
    """
    if not (0.0 <= likely_real < to_review <= 1.0):
        raise BundleError("thresholds must satisfy 0 <= likely_real < to_review <= 1")
    reg = Registry(store_dir=store_dir)
    source = reg.get_bundle(source_version)
    if source is None:
        raise BundleError(f"unknown source bundle: {source_version}")
    if reg.get_bundle(version) is not None or os.path.exists(os.path.join(store_dir, version)):
        raise BundleError(f"candidate version already exists: {version}")
    source_dir = source.get("dir") or os.path.join(store_dir, source_version)
    if not os.path.isdir(source_dir):
        source_dir = os.path.join(store_dir, source_version)
    if not os.path.isdir(source_dir):
        raise BundleError(f"source bundle directory not found: {source_dir}")
    candidate_dir = os.path.join(store_dir, version)
    shutil.copytree(source_dir, candidate_dir)
    try:
        thresholds_path = os.path.join(candidate_dir, "thresholds.json")
        with open(thresholds_path, encoding="utf-8") as f:
            thresholds = json.load(f)
        if not all(name in thresholds for name in ("auto_fake", "likely_fake", "to_review")):
            raise BundleError("source thresholds.json is missing the standard fake thresholds")
        if to_review >= float(thresholds["likely_fake"]):
            raise BundleError("to_review must remain below likely_fake")
        thresholds["likely_real"] = float(likely_real)
        thresholds["to_review"] = float(to_review)
        with open(thresholds_path, "w", encoding="utf-8") as f:
            json.dump(thresholds, f, indent=2)
            f.write("\n")
        meta = read_manifest(candidate_dir)
        meta["version"] = version
        meta["notes"] = ((meta.get("notes", "").rstrip() +
                          f" Threshold-only policy candidate derived from {source_version}: "
                          f"LIKELY_REAL {likely_real:.2f}-{to_review:.2f}, REVIEW {to_review:.2f}-"
                          f"{float(thresholds['likely_fake']):.2f}.").strip())
        meta["verdict_thresholds"] = thresholds
        write_manifest(candidate_dir, meta)
        reg.register_bundle(candidate_dir)
    except Exception:
        shutil.rmtree(candidate_dir, ignore_errors=True)
        raise
    return version


def main(argv=None):
    args = _build_cli().parse_args(argv)
    reg = Registry()
    if args.cmd == "list":
        for b in reg.list_bundles():
            active = " (ACTIVE)" if b["version"] == reg.get_active() else ""
            print(f"  {b['version']:8s} registered {b['registered_at'][:19]}{active}")
    elif args.cmd == "active":
        print(reg.get_active() or "(none)")
    elif args.cmd == "register":
        print("registered:", reg.register_bundle(args.bundle_dir))
    elif args.cmd == "promote":
        reason = args.reason
        if args.skip_health:
            print("  [health gate] SKIPPED (--skip-health)")
            reason = (reason + " [health-gate:skipped]").strip()
        else:
            ok, detail = _run_health_gate(args.version, min_spread=args.health_min_spread)
            if ok is None:
                # Could not certify (usually: probe data absent). Fail closed —
                # the operator must supply probe data or pass --skip-health.
                print(f"  [health gate] CANNOT CERTIFY: {detail}", file=sys.stderr)
                print("  Provide the probe folders (studio_clips, bias_audit_fakes, ...) "
                      "or re-run with --skip-health to promote without the gate.",
                      file=sys.stderr)
                raise SystemExit(2)
            if not ok:
                print(f"  [health gate] FAILED: {detail}", file=sys.stderr)
                print(f"  Refusing to promote {args.version}. A collapsed sub-model feeds the "
                      "fusion a dead feature (the AASIST V9 failure). Fix the candidate or "
                      "override with --skip-health.", file=sys.stderr)
                raise SystemExit(1)
            print(f"  [health gate] PASSED: {detail}")
            reason = (reason + " [health-gate:passed]").strip()
        reg.promote(args.version, actor=args.actor, reason=reason)
        print(f"promoted {args.version} (active). Restart the server to apply.")
        _maybe_restart(args.restart)
    elif args.cmd == "rollback":
        tgt = reg.rollback(actor=args.actor, reason=args.reason)
        print(f"rolled back to {tgt}. Restart the server to apply.")
        _maybe_restart(args.restart)
    elif args.cmd == "verify":
        print("OK" if reg.verify_integrity(args.version) else "FAILED")
    elif args.cmd == "push":
        v = reg.push_active() if (args.active or not args.version) else reg.push(args.version)
        print("pushed:", v)
    elif args.cmd == "pull":
        v = reg.pull(None if (args.active or not args.version) else args.version)
        print("pulled:", v, "(active)" if reg.get_active() == v else "")
    elif args.cmd == "derive-thresholds":
        print("derived:", derive_threshold_bundle(args.source_version, args.version,
                                                    args.likely_real, args.to_review))
    elif args.cmd == "log":
        import tracking
        entry = reg.get_bundle(args.version)
        if entry is None:
            print("unknown version"); return
        run_id = tracking.log_bundle(entry["dir"])
        print("mlflow run:", run_id)
    elif args.cmd == "migrate-v9":
        migrate_v9()   # defined in Task 4


_V9_SOURCE = {
    "aasist.pt":       "models/aasist_v9_best.pt",
    "wav2vec.pt":      "models/wav2vec_v9_best.pt",
    "rawnet.pt":       "models/rawnet3.pt",
    "xgb.json":        "models/xgb_v9.json",
    "cal.json":        "models/cal_v9_params.json",
    "thresholds.json": "models/thresholds_v9.json",
    "lcnn.pt":         "models/lcnn_screener_v9.pt",
}


def migrate_v9(store_dir=STORE_DIR):
    from safe_model_load import load_checkpoint
    bundle_dir = os.path.join(store_dir, "v9")
    os.makedirs(bundle_dir, exist_ok=True)
    for dst, src in _V9_SOURCE.items():
        if not os.path.exists(src):
            raise BundleError(f"migration source missing: {src}")
        shutil.copy2(src, os.path.join(bundle_dir, dst))

    with open("models/thresholds_v9.json") as f:
        thresholds = json.load(f)
    lcnn_ck = load_checkpoint("models/lcnn_screener_v9.pt")
    cascade = {
        "low_thresh":  float(lcnn_ck["cascade_thresholds"]["low_thresh"]),
        "high_thresh": float(lcnn_ck["cascade_thresholds"]["high_thresh"]),
        "platt": {"coef": float(lcnn_ck["platt_calibration"]["coef"]),
                  "intercept": float(lcnn_ck["platt_calibration"]["intercept"])},
    }
    write_manifest(bundle_dir, {
        "version": "v9",
        "git_sha": os.popen("git rev-parse --short HEAD").read().strip() or None,
        "mlflow_run_id": None,
        # Provenance metrics (from Handoff_Summary_V9_Phase7.md; refit_ensemble held-out)
        "metrics": {
            "val_eer": 0.1325, "studio_fp": 0.12, "noizai_catch": 0.833,
            "per_language_fpr": {"yoruba": 0.02, "igbo": 0.04, "pidgin": 0.0,
                                 "hausa": 0.0, "arabic": 0.16},
        },
        "train_manifest_hash": None,
        "preprocessing": {"ensemble_peak_norm": True, "lcnn_peak_norm": False,
                          "notes": "LCNN mel per-sample standardized (scale-invariant); "
                                   "ensemble peak-normalizes."},
        "cascade": cascade,
        "verdict_thresholds": thresholds,
        # Startup smoke-check: this clip must score a fake verdict on load.
        "smoke_check": {"clip": "tests/golden_clips/fake_noizai_a4cd.mp3",
                        "expected_verdicts": ["LIKELY_FAKE", "AUTO_FAKE"]},
    })

    reg = Registry(store_dir=store_dir)
    reg.register_bundle(bundle_dir)
    reg.promote("v9", actor="migration", reason="initial V9 bundle")
    return "v9"


if __name__ == "__main__":
    main()
