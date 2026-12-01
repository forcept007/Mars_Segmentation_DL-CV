import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_DIR = os.path.join(REPO, "demo")
CACHE_DIR = os.environ.get("DEMO_CACHE", os.path.join(DEMO_DIR, "cache"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
