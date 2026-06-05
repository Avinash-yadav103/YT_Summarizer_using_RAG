"""
Pytest configuration - sets up test paths so `app.*` imports resolve.
"""
import os
import sys
from pathlib import Path

# Ensure `backend/` is on the import path
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Set a dummy HF token if not present (so Settings can be instantiated
# in tests that don't actually call the API).
os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", "test-token-for-config")
