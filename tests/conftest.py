import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for part in ("player", "referee", "tools", "tests"):
    sys.path.insert(0, str(ROOT / part))
