import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TKP_OFFLINE", "1")          # no network in tests
# Use the test runner's writable temp location, including on Windows.
_test_dir = tempfile.TemporaryDirectory(prefix="tkp-tests-")
os.environ["TKP_CACHE_DIR"] = str(Path(_test_dir.name) / "cache")
os.environ["TKP_OUTPUT_DIR"] = str(Path(_test_dir.name) / "out")
# No shared step store in tests, even if a developer's .env names one: set empty
# before app.config loads .env, which never overrides a variable already set.
for _name in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN",
              "KV_REST_API_URL", "KV_REST_API_TOKEN"):
    os.environ[_name] = ""

import pytest  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def stem_doc() -> Path:
    return FIXTURES / "stem_life_processes.txt"


@pytest.fixture
def humanities_doc() -> Path:
    return FIXTURES / "humanities_nationalism.txt"
