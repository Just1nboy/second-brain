"""Test setup: point the app at a throwaway data directory BEFORE any
secondbrain module is imported (paths are resolved at import time), and give
every test a clean database."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SECONDBRAIN_DATA_DIR",
                      tempfile.mkdtemp(prefix="secondbrain-tests-"))

import pytest  # noqa: E402

from secondbrain import db  # noqa: E402


@pytest.fixture(autouse=True)
def clean_db():
    db.init_db()
    with db.get_conn() as conn:
        # Deleting from chunks fires the FTS delete trigger, keeping the
        # keyword index consistent with an empty database.
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM documents")
        conn.execute("DELETE FROM files_seen")
        conn.execute("DELETE FROM query_log")
    yield
