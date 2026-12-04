"""Scoring for wiki_compression.

An evaluation is a fixed set of chunks. A chunk is `exact` when the stream the player produced
for it decodes back to the original bytes. The score is defined only when every chunk is exact:

    raw_score = sum(original_bytes) / sum(compressed_bytes)

the compression ratio over the whole evaluation. An evaluation with a chunk that is not exact, or
whose streams are not smaller than the text, scores 0.
"""

from __future__ import annotations

from dataclasses import dataclass

EXACT = "exact"
MISMATCH = "mismatch"
MISSING = "missing"


@dataclass(frozen=True)
class ChunkResult:
    index: int
    stratum: int
    original_bytes: int
    reference_bytes: int
    compressed_bytes: int
    outcome: str


def band_rows(results: list[ChunkResult]) -> list[dict]:
    """One row per compressibility band, totalled over its chunks; streams count only when exact."""
    rows = []
    for band in sorted({r.stratum for r in results}):
        members = [r for r in results if r.stratum == band]
        exact = [r for r in members if r.outcome == EXACT]
        original = sum(r.original_bytes for r in members)
        compressed = sum(r.compressed_bytes for r in exact)
        rows.append({
            "band": band,
            "chunks": len(members),
            "exact_chunks": len(exact),
            "original_bytes": original,
            "reference_bytes": sum(r.reference_bytes for r in members),
            "compressed_bytes": compressed,
            "bits_per_byte": round(8 * compressed / original, 4) if len(exact) == len(members) else None,
        })
    return rows


@dataclass(frozen=True)
class Score:
    raw_score: float
    bits_per_byte: float
    reference_ratio: float
    exact_chunks: int
    total_chunks: int
    original_bytes: int
    compressed_bytes: int
    reference_bytes: int


def score(results: list[ChunkResult]) -> Score:
    original = sum(r.original_bytes for r in results)
    reference = sum(r.reference_bytes for r in results)
    exact = [r for r in results if r.outcome == EXACT]
    compressed = sum(r.compressed_bytes for r in exact)
    complete = bool(results) and len(exact) == len(results) and 0 < compressed < original
    return Score(
        raw_score=original / compressed if complete else 0.0,
        bits_per_byte=8 * compressed / original if complete else 0.0,
        reference_ratio=original / reference if reference else 0.0,
        exact_chunks=len(exact),
        total_chunks=len(results),
        original_bytes=original,
        compressed_bytes=compressed,
        reference_bytes=reference,
    )
