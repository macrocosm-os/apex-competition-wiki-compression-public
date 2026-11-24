"""Builds the referee's text pool from a Wikipedia dump in the enwik format.

    python tools/build_pool.py --source enwik9 --skip-bytes 100000000 --max-pool-bytes 400000000 \
        --out referee/pool

The first `--skip-bytes` of the source are left out (for enwik9 that is exactly enwik8, the public
development set) and used to fit the reference model in reference.py. The rest is cut into fixed
blocks; each block gets the size the reference model reaches on it and a stratum from where that
size falls in the pool-wide distribution. The last `--holdout-fraction` of the blocks is set aside
and never drawn in a live round.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-bytes", type=int, default=100_000_000)
    parser.add_argument("--max-pool-bytes", type=int, help="use at most this much of the source after the skip")
    parser.add_argument("--block-bytes", type=int, default=4096)
    parser.add_argument("--num-strata", type=int, default=64)
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--expect-source-bytes", type=int)
    parser.add_argument("--expect-skipped-sha256", help="sha256 of the skipped prefix (enwik8 for enwik9)")
    parser.add_argument("--expect-pool-sha256", help="sha256 of the resulting pool.bin")
    parser.add_argument("--salt-hex", help="draw salt; a random one is generated when omitted")
    args = parser.parse_args()

    source_bytes = args.source.stat().st_size
    if args.expect_source_bytes is not None and source_bytes != args.expect_source_bytes:
        raise SystemExit(f"source is {source_bytes} bytes, expected {args.expect_source_bytes}")
    usable = source_bytes - args.skip_bytes
    if args.max_pool_bytes is not None:
        usable = min(usable, args.max_pool_bytes)
    num_blocks = usable // args.block_bytes
    pool_bytes = num_blocks * args.block_bytes
    if not 1 <= args.num_strata <= 256:
        raise SystemExit("--num-strata must be between 1 and 256")
    if num_blocks < 1 or args.skip_bytes < 4:
        raise SystemExit("source is too small, or nothing was skipped to fit the reference on")
    args.out.mkdir(parents=True, exist_ok=True)

    prefix_hash, pool_hash = hashlib.sha256(), hashlib.sha256()
    with args.source.open("rb") as src, (args.out / "pool.bin").open("wb") as dst:
        remaining = args.skip_bytes
        while remaining:
            piece = src.read(min(remaining, 1 << 24))
            prefix_hash.update(piece)
            remaining -= len(piece)
        remaining = pool_bytes
        while remaining:
            piece = src.read(min(remaining, 1 << 24))
            pool_hash.update(piece)
            dst.write(piece)
            remaining -= len(piece)
    if args.expect_skipped_sha256 and prefix_hash.hexdigest() != args.expect_skipped_sha256:
        raise SystemExit(f"skipped prefix sha256 is {prefix_hash.hexdigest()}, expected {args.expect_skipped_sha256}")
    if args.expect_pool_sha256 and pool_hash.hexdigest() != args.expect_pool_sha256:
        raise SystemExit(f"pool sha256 is {pool_hash.hexdigest()}, expected {args.expect_pool_sha256}")

    model = reference.Reference(np.fromfile(args.source, dtype=np.uint8, count=args.skip_bytes))
    pool = np.memmap(args.out / "pool.bin", dtype=np.uint8, mode="r").reshape(num_blocks, args.block_bytes)
    span = 4096
    sizes = np.concatenate([model.cost_bytes(pool[start : start + span]) for start in range(0, num_blocks, span)])
    del pool
    # The index stores sizes as 16-bit values.
    sizes = np.minimum(sizes, 65_535)

    # Strata are quantiles of the reference size, taken separately inside the live and the holdout
    # region so both hold every stratum; ties are broken by block order.
    live_blocks = int(num_blocks * (1 - args.holdout_fraction))
    strata = np.empty(num_blocks, dtype=np.uint8)
    for region in (slice(0, live_blocks), slice(live_blocks, num_blocks)):
        rank = np.argsort(np.argsort(sizes[region], kind="stable"), kind="stable")
        strata[region] = rank * args.num_strata // max(len(rank), 1)
    sizes.astype("<u2").tofile(args.out / "reference.u16")
    strata.tofile(args.out / "strata.u8")
    salt = args.salt_hex or secrets.token_hex(32)
    (args.out / "salt").write_text(salt)

    manifest = {
        "format": "wiki-pool/1",
        "block_bytes": args.block_bytes,
        "num_blocks": int(num_blocks),
        "live_blocks": live_blocks,
        "num_strata": args.num_strata,
        "pool_bytes": int(pool_bytes),
        "pool_sha256": pool_hash.hexdigest(),
        "skipped_bytes": args.skip_bytes,
        "skipped_sha256": prefix_hash.hexdigest(),
        "reference": reference.NAME,
        "reference_total_bytes": int(sizes.sum()),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
