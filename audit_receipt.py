"""Write a detection audit entry and describe its verified persistence state."""

import logging

import governance


log = logging.getLogger("voiceguard.audit")


def record_detection(audit_id, intake_sha256, verdict, score, model_versions,
                     bundle_sha256=None):
    """Return a receipt only after AuditLog.append has flushed and fsynced.

    Inference can still return a clearly marked degraded result if evidence
    storage is unavailable. Exception details stay in operator logs rather than
    crossing the API boundary.
    """
    try:
        entry = governance.AuditLog().append(
            audit_id=audit_id,
            intake_sha256=intake_sha256,
            model_versions=model_versions,
            score=round(float(score), 4),
            verdict=verdict,
            extra={"bundle_sha256": bundle_sha256} if bundle_sha256 else {},
        )
    except Exception as exc:
        log.error("audit append failed: %s", type(exc).__name__)
        return {"audit_status": "unavailable", "audit_id": None,
                "audit_entry_hash": None, "audit_timestamp": None}
    return {"audit_status": "recorded", "audit_id": entry["audit_id"],
            "audit_entry_hash": entry["entry_hash"],
            "audit_timestamp": entry["timestamp"]}
