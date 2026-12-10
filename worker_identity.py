"""A worker identity unique across processes and container PID namespaces."""
import os
import secrets


WORKER_ID = os.environ.get("VOICEGUARD_WORKER_ID") or secrets.token_hex(16)
