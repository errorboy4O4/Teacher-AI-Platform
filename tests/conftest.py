import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TKP_OFFLINE", "1")          # no network in tests
os.environ.setdefault("TKP_CACHE_DIR", "/tmp/tkp-test-cache")
os.environ.setdefault("TKP_OUTPUT_DIR", "/tmp/tkp-test-out")

import pytest  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def stem_doc() -> Path:
    return FIXTURES / "stem_life_processes.txt"


@pytest.fixture
def humanities_doc() -> Path:
    return FIXTURES / "humanities_nationalism.txt"
