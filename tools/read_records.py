"""Reads an evaluation's record file (`bands.jsonl`) and re-derives the score from it.

    python tools/read_records.py out/history/bands.jsonl

Works on files downloaded from a submission after its round completes and on files written by a
local run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SUPPORTED = "wiki-bands/1"


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for row in rows:
        if row.get("format") != SUPPORTED:
            raise ValueError(f"unsupported record format {row.get('format')!r}; this reader handles {SUPPORTED}")
    return rows


def summarise(rows: list[dict]) -> dict:
    chunks = sum(r["chunks"] for r in rows)
    exact = sum(r["exact_chunks"] for r in rows)
    original = sum(r["original_bytes"] for r in rows)
    reference = sum(r["reference_bytes"] for r in rows)
    compressed = sum(r["compressed_bytes"] for r in rows)
    complete = bool(rows) and exact == chunks and 0 < compressed < original
    return {
        "raw_score": original / compressed if complete else 0.0,
        "chunks": chunks,
        "exact_chunks": exact,
        "original_bytes": original,
        "reference_bytes": reference,
        "compressed_bytes": compressed,
        "bits_per_byte": 8 * compressed / original if complete else 0.0,
        "reference_ratio": original / reference if reference else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--worst", type=int, default=5, help="list this many of the least compressed bands")
    args = parser.parse_args()
    rows = load(args.path)
    for key, value in summarise(rows).items():
        print(f"{key:18} {value:.4f}" if isinstance(value, float) else f"{key:18} {value}")

    print("\nband  chunks  exact  reference_ratio  compression_ratio")
    for row in sorted(rows, key=lambda r: r["band"]):
        complete = row["exact_chunks"] == row["chunks"] and row["compressed_bytes"]
        ratio = f"{row['original_bytes'] / row['compressed_bytes']:17.3f}" if complete else f"{'-':>17}"
        print(f"{row['band']:4}  {row['chunks']:6}  {row['exact_chunks']:5}  "
              f"{row['original_bytes'] / row['reference_bytes']:15.3f}  {ratio}")

    scored = sorted((r for r in rows if r["bits_per_byte"] is not None),
                    key=lambda r: -r["compressed_bytes"] / r["reference_bytes"])
    if scored and args.worst:
        print(f"\nbands furthest behind the reference model (of {len(scored)} fully exact):")
        for row in scored[: args.worst]:
            print(f"  band {row['band']:2}  {row['bits_per_byte']:.3f} bits/byte"
                  f"  ({row['compressed_bytes']} bytes, reference {row['reference_bytes']})")
    failed = [r for r in rows if r["exact_chunks"] != r["chunks"]]
    if failed:
        print(f"\n{sum(r['chunks'] - r['exact_chunks'] for r in failed)} chunk(s) not restored exactly, in band(s) "
              + ", ".join(str(r["band"]) for r in failed[:20]))


if __name__ == "__main__":
    main()
