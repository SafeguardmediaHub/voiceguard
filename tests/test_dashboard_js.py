"""Runs the Node tests for the dashboard's browser-side helpers."""
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dashboard_helpers():
    r = subprocess.run(["node", "--test", os.path.join(HERE, "dashboard_helpers.test.mjs")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
