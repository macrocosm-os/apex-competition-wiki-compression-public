"""The evaluation text pool and the per-round draw.

The pool is a flat file of fixed-size blocks plus, per block, the size a fixed reference model
reaches on it. Blocks are grouped into strata by reference size, and every round draws the same
number of blocks from every stratum, so rounds differ in text but not in how compressible that
text is.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POOL_DIR = Path("/app/pool")
REGIONS = ("live", "holdout")


@dataclass(frozen=True)
class Chunk:
    index: int
    stratum: int
    data: bytes
    reference_bytes: int


class Pool:
    def __init__(self, root: Path = POOL_DIR) -> None:
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.block_bytes: int = self.manifest["block_bytes"]
        self.num_strata: int = self.manifest["num_strata"]
        self._path = root / "pool.bin"
        if self._path.stat().st_size != self.manifest["pool_bytes"]:
            raise RuntimeError("pool.bin does not match its manifest")
        self._reference = np.fromfile(root / "reference.u16", dtype="<u2")
        self._stratum = np.fromfile(root / "strata.u8", dtype=np.uint8)
        if not len(self._reference) == len(self._stratum) == self.manifest["num_blocks"]:
            raise RuntimeError("pool index files do not match the manifest")
        self._salt = (root / "salt").read_bytes().strip()

    def _region_blocks(self, region: str) -> np.ndarray:
        boundary = self.manifest["live_blocks"]
        every = np.arange(self.manifest["num_blocks"])
        return every[:boundary] if region == "live" else every[boundary:]

    def draw(self, seed: int, num_chunks: int, region: str = "live") -> list[Chunk]:
        """Draw `num_chunks` blocks, the same number from every stratum, as a function of the seed."""
        if region not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        if num_chunks <= 0 or num_chunks % self.num_strata:
            raise ValueError(f"num_chunks must be a positive multiple of {self.num_strata}")
        key = hmac.new(self._salt, f"{region}:{int(seed)}".encode(), hashlib.sha256).digest()
        rng = np.random.default_rng(int.from_bytes(key, "big"))
        blocks = self._region_blocks(region)
        strata = self._stratum[blocks]
        per_stratum = num_chunks // self.num_strata
        picked: list[tuple[int, int]] = []
        for stratum in range(self.num_strata):
            members = blocks[strata == stratum]
            if len(members) < per_stratum:
                raise RuntimeError(f"stratum {stratum} of region {region} holds fewer than {per_stratum} blocks")
            picked += [(stratum, int(b)) for b in rng.choice(members, size=per_stratum, replace=False)]
        order = rng.permutation(len(picked))
        chunks = []
        with self._path.open("rb") as f:
            for position, slot in enumerate(order):
                stratum, block = picked[slot]
                f.seek(block * self.block_bytes)
                chunks.append(Chunk(position, stratum, f.read(self.block_bytes), int(self._reference[block])))
        return chunks
