import os
import shutil
import tempfile
from pathlib import Path

_TEST_LOG_DIR = Path(tempfile.gettempdir()) / f"babel-tests-{os.getpid()}"
os.environ.setdefault("BABEL_ENV", "test")
os.environ.setdefault("BABEL_LOG_DIR", str(_TEST_LOG_DIR))
os.environ.setdefault("BABEL_JSON_LOGS", "false")
os.environ.setdefault("BABEL_LOG_LEVEL", "WARNING")


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_LOG_DIR, ignore_errors=True)
