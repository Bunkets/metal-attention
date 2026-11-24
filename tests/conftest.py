import sys
from pathlib import Path

# Make `bench` importable from tests (it lives at the repo root, not in src/).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
