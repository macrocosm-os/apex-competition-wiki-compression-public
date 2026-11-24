"""Reads an evaluation's per-chunk record file (`chunks.jsonl`) and re-derives the score from it.

    python tools/read_records.py out/history/chunks.jsonl

Works on files downloaded from a submission after its round completes and on files written by a
local run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SUPPORTED = "wiki-chunks/1"


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for row in rows:
        if row.get("format") != SUPPORTED:
            raise ValueError(f"unsupported record format {row.get('format')!r}; this reader handles {SUPPORTED}")
    return rows


def summarise(rows: list[dict]) -> dict:
    exact = [r for r in rows if r["outcome"] == "exact"]
    original = sum(r["original_bytes"] for r in rows)
    reference = sum(r["reference_bytes"] for r in rows)
    compressed = sum(r["compressed_bytes"] for r in exact)
    complete = bool(rows) and len(exact) == len(rows) and 0 < compressed < original
    return {
        "raw_score": original / compressed if complete else 0.0,
        "chunks": len(rows),
        "exact_chunks": len(exact),
        "original_bytes": original,
        "reference_bytes": reference,
        "compressed_bytes": compressed,
        "bits_per_byte": 8 * compressed / original if complete else 0.0,
        "reference_ratio": original / reference if reference else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--worst", type=int, default=5, help="list this many of the least compressed chunks")
    args = parser.parse_args()
    rows = load(args.path)
    for key, value in summarise(rows).items():
        print(f"{key:18} {value:.4f}" if isinstance(value, float) else f"{key:18} {value}")

    print("\nband  chunks  exact  reference_ratio  compression_ratio")
    for stratum in sorted({r["stratum"] for r in rows}):
        members = [r for r in rows if r["stratum"] == stratum]
        exact = [r for r in members if r["outcome"] == "exact"]
        original = sum(r["original_bytes"] for r in members)
        compressed = sum(r["compressed_bytes"] for r in exact)
        ratio = f"{sum(r['original_bytes'] for r in exact) / compressed:17.3f}" if compressed else f"{'-':>17}"
        print(f"{stratum:4}  {len(members):6}  {len(exact):5}  "
              f"{original / sum(r['reference_bytes'] for r in members):15.3f}  {ratio}")

    scored = sorted((r for r in rows if r["outcome"] == "exact"), key=lambda r: -r["compressed_bytes"])
    if scored and args.worst:
        print(f"\nleast compressed chunks (of {len(scored)} exact):")
        for row in scored[: args.worst]:
            print(f"  chunk {row['index']:4}  band {row['stratum']:2}  {row['bits_per_byte']:.3f} bits/byte"
                  f"  ({row['compressed_bytes']} bytes, reference {row['reference_bytes']})")
    failed = [r for r in rows if r["outcome"] != "exact"]
    if failed:
        print(f"\n{len(failed)} chunk(s) not restored exactly: " + ", ".join(str(r["index"]) for r in failed[:20]))


if __name__ == "__main__":
    main()
