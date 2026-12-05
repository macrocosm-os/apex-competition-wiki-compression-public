"""Writes a few megabytes of generated pages in the dump's XML layout, for building a throwaway pool.

    python tools/make_synthetic_source.py /tmp/dump.xml

Used by CI and by anyone who wants to exercise the two-container loop without real text. Scores
on such a pool say nothing about a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from helpers import synthetic_dump  # noqa: E402

if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(synthetic_dump(int(sys.argv[2]) if len(sys.argv) > 2 else 8_000_000))
