"""Tests run against an isolated data directory so they never touch the shipped evidence."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = tempfile.mkdtemp(prefix="camtrap-test-")
os.environ["CAMTRAP_DATA"] = _TMP
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


@pytest.fixture(scope="session")
def reference_run():
    """Small but complete one-command reproduction (fixtures -> train -> evaluate -> oracle)."""
    from camtrap.experiment import reproduce
    return reproduce(n_per_site=40, latency_trials=30)
