import os
import tempfile

# Keep tests away from the real data/ folder (must run before agent.config is imported).
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="faceless-test-")
