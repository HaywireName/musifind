import os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).parent
os.environ.setdefault("MUSIFIND_DATA_DIR", tempfile.mkdtemp(prefix="musifind-test-"))
os.environ.setdefault("MUSIFIND_PIPELINE_PATH", str(HERE / "stubs"))
os.environ.setdefault("MUSIFIND_UPLOADS_PER_WINDOW", "1000")
sys.path.insert(0, str(HERE.parent))
