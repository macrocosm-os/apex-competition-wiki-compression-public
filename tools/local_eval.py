"""Scores a model on your own text with the same coder the evaluation uses. No Docker needed.

    pip install numpy==2.3.4 onnxruntime==1.28.0 onnx==1.23.2
    python tools/local_eval.py my_model.onnx --text enwik8 --offset 95000000 --chunks 512

It checks the model rules (see the README) and prints the model's work per byte, then cuts
`--chunks` blocks of 4096 bytes out of `--text`, compresses them, decompresses the result and
checks it against the original, re-compresses a subset on its own the way the referee does, and
prints the compression ratio and how long each direction took on this machine. The evaluation gives each direction `deadline_ms` (see fixtures/input.json)
on one CPU core, so leave yourself room: shared evaluation hardware is slower than a workstation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "player"), str(ROOT / "referee"), str(ROOT / "tools")]
import codec  # noqa: E402
import graph_rules  # noqa: E402
import onnx  # noqa: E402
from model import Predictor  # noqa: E402
from referee import INDEPENDENCE_CHUNKS, MAX_RELATIVE_GAP  # noqa: E402

CHUNK_BYTES = 4096


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--text", type=Path, required=True, help="any file; enwik8 is the usual choice")
    parser.add_argument("--offset", type=int, default=0, help="only draw chunks from this byte offset onwards")
    parser.add_argument("--chunks", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    predictor = Predictor(args.model)
    try:
        work = graph_rules.check(onnx.load(str(args.model), load_external_data=False), args.chunks)
    except graph_rules.RuleViolation as e:
        raise SystemExit(f"breaks the model rules, so it would be rejected at upload: {e}") from e
    data = np.fromfile(args.text, dtype=np.uint8)[args.offset :]
    blocks = len(data) // CHUNK_BYTES
    if blocks < args.chunks:
        raise SystemExit(f"{args.text} holds only {blocks} chunks after --offset")
    picked = np.random.default_rng(args.seed).choice(blocks, size=args.chunks, replace=False)
    chunks = np.stack([data[b * CHUNK_BYTES : (b + 1) * CHUNK_BYTES] for b in picked])

    started = time.monotonic()
    bits = np.zeros(len(chunks))
    payloads = codec.compress(chunks, predictor.step, predictor.initial_state(len(chunks)), bits=bits)
    compress_s = time.monotonic() - started
    started = time.monotonic()
    decoded = codec.decompress(payloads, CHUNK_BYTES, predictor.step, predictor.initial_state(len(chunks)))
    decompress_s = time.monotonic() - started

    # The referee's chunk-independence check: a random subset, re-run as its own batch.
    subset = np.random.default_rng(args.seed + 1).permutation(len(chunks))[: min(INDEPENDENCE_CHUNKS, len(chunks) // 2)]
    alone = np.zeros(len(subset))
    if len(subset):
        codec.compress(chunks[subset], predictor.step, predictor.initial_state(len(subset)), bits=alone)
    gap = float(np.max(np.abs(bits[subset] - alone) / np.maximum(alone, 1.0))) if len(subset) else 0.0

    compressed = sum(len(p) for p in payloads)
    exact = int((decoded == chunks).all(axis=1).sum())
    megabytes = args.model.stat().st_size / 1e6
    print(f"model            {args.model} ({megabytes:.2f} MB, state_size {predictor.state_size})")
    print(f"work             {work.per_byte:,} per byte (limit {graph_rules.MAX_WORK_PER_BYTE:,})")
    print(f"chunks           {args.chunks} x {CHUNK_BYTES} bytes")
    print(f"restored exactly {exact}/{args.chunks}")
    print(f"compression      {chunks.size / compressed:.4f}x  ({8 * compressed / chunks.size:.4f} bits/byte)")
    print(f"compress         {compress_s:.1f} s")
    print(f"decompress       {decompress_s:.1f} s")
    print(f"independence     {len(subset)} chunks re-run alone, max gap {gap:.2e} (limit {MAX_RELATIVE_GAP:.0e})")
    if exact != args.chunks:
        raise SystemExit("not lossless: this model would score 0")
    if gap > MAX_RELATIVE_GAP:
        raise SystemExit("chunks depend on each other: this model would score 0 (chunk_dependence)")


if __name__ == "__main__":
    main()
