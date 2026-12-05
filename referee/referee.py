"""wiki_compression REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Draws the round's chunks from the text pool, asks the player to compress them, then hands the
streams back and asks for the text. A chunk counts when the text that comes back is identical to
the text that went in. Then it compresses a random subset of the chunks again as a batch of their
own: a chunk whose code length changes with the company it keeps scores the evaluation 0.
Scoring rules are in scoring.py.

Alongside /data/result.json the referee writes /data/history/bands.jsonl: one row per
compressibility band with its chunks' total size, the total size of their streams and how many
were restored exactly. tools/read_records.py reads that file.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import math
import secrets
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from gym_v1.client import PlayerClient, PlayerError  # vendored; see referee/gym_v1/
from gym_v1.referee import RESULT_PATH, GameResult, Referee, RefereeContext
from pool import Chunk, Pool
from scoring import EXACT, MISMATCH, MISSING, ChunkResult, band_rows, score

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "wiki-bands/1"
DEFAULT_NUM_CHUNKS = 512
MAX_NUM_CHUNKS = 1024
DEFAULT_DEADLINE_MS = 240_000
MAX_DEADLINE_MS = 600_000
# Each chunk must be modelled on its own: a random subset, re-run as its own batch, must give every
# chunk the same code length to within MAX_RELATIVE_GAP.
INDEPENDENCE_CHUNKS = 64
MAX_RELATIVE_GAP = 1e-4


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _byte_strings(value: Any, key: str, count: int, max_bytes: int) -> list[bytes | None] | None:
    """Read `count` base64 strings from a player response; an unusable entry becomes None."""
    items = value.get(key) if isinstance(value, dict) else None
    if not isinstance(items, list) or len(items) != count:
        return None
    out: list[bytes | None] = []
    for item in items:
        decoded = None
        if isinstance(item, str) and len(item) <= 4 * (max_bytes // 3 + 1):
            try:
                decoded = base64.b64decode(item, validate=True)
            except (binascii.Error, ValueError):
                decoded = None
        out.append(decoded if decoded is not None and len(decoded) <= max_bytes else None)
    return out


def _code_bits(value: Any, count: int) -> list[float] | None:
    """The player's per-chunk code lengths, or None if they are not `count` finite numbers."""
    items = value.get("bits") if isinstance(value, dict) else None
    if not isinstance(items, list) or len(items) != count:
        return None
    if not all(isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b) for b in items):
        return None
    return [float(b) for b in items]


class CompressionReferee(Referee):
    def __init__(self, pool: Pool | None = None, history_dir: Path = HISTORY_DIR) -> None:
        self._pool = pool
        self._history_dir = history_dir

    def _call(self, player: PlayerClient, observation: dict[str, Any], deadline_ms: int) -> tuple[Any, str, float]:
        started = time.monotonic()
        try:
            action, status = player.act(observation=observation, deadline_ms=deadline_ms), "ok"
        except PlayerError:
            action, status = None, "no_response"
        except (ValueError, OSError, http.client.HTTPException):
            action, status = None, "unreadable_response"
        latency = time.monotonic() - started
        if status == "ok" and latency * 1000 > deadline_ms:
            action, status = None, "deadline_exceeded"
        return action, status, latency

    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        pool = self._pool or Pool()
        cfg = ctx.config or {}
        # The round input is authoritative; the platform SEED is the fallback so the draw still
        # rotates if the input carries no seed.
        seed = int(cfg.get("seed", ctx.seed))
        num_chunks = min(int(cfg.get("num_chunks", DEFAULT_NUM_CHUNKS)), MAX_NUM_CHUNKS)
        deadline_ms = min(int(cfg.get("deadline_ms", DEFAULT_DEADLINE_MS)), MAX_DEADLINE_MS)
        chunks: list[Chunk] = pool.draw(seed, num_chunks, str(cfg.get("region", "live")))
        size = pool.block_bytes
        player = players[0]
        calls: list[dict[str, Any]] = []

        action, status, latency = self._call(
            player, {"op": "compress", "chunks": [_b64(c.data) for c in chunks]}, deadline_ms
        )
        calls.append({"call": "compress", "status": status, "latency_s": round(latency, 3)})
        payloads = _byte_strings(action, "payloads", len(chunks), 2 * size)
        full_bits = _code_bits(action, len(chunks))
        terminal_reason = "completed"
        if payloads is None:
            payloads = [None] * len(chunks)
            terminal_reason = "compress_failed"

        decoded: list[bytes | None] = [None] * len(chunks)
        if terminal_reason == "completed":
            # A stream the player did not produce is sent as an empty one so the batch keeps its shape.
            action, status, latency = self._call(
                player,
                {"op": "decompress", "payloads": [_b64(p or b"") for p in payloads], "chunk_bytes": size},
                deadline_ms,
            )
            calls.append({"call": "decompress", "status": status, "latency_s": round(latency, 3)})
            answered = _byte_strings(action, "chunks", len(chunks), size)
            if answered is None:
                terminal_reason = "decompress_failed"
            else:
                decoded = answered

        results = []
        for chunk, payload, text in zip(chunks, payloads, decoded):
            if payload is None or text is None:
                outcome = MISSING
            else:
                outcome = EXACT if text == chunk.data else MISMATCH
            results.append(
                ChunkResult(
                    index=chunk.index,
                    stratum=chunk.stratum,
                    original_bytes=len(chunk.data),
                    reference_bytes=chunk.reference_bytes,
                    compressed_bytes=len(payload) if payload is not None else 0,
                    outcome=outcome,
                )
            )
        total = score(results)
        if terminal_reason == "completed" and total.exact_chunks != total.total_chunks:
            terminal_reason = "not_lossless"
        elif terminal_reason == "completed" and total.raw_score == 0.0:
            terminal_reason = "no_compression"
        independence = None
        if terminal_reason == "completed":
            independence = self._independence(player, chunks, full_bits, deadline_ms, calls)
            if not independence["passed"]:
                terminal_reason = "chunk_dependence"
        raw_score = total.raw_score if terminal_reason == "completed" else 0.0

        records_written = self._write_records(results) if cfg.get("record_history", True) else 0
        strata = []
        for stratum in range(pool.num_strata):
            members = [r for r in results if r.stratum == stratum]
            exact = [r for r in members if r.outcome == EXACT]
            original = sum(r.original_bytes for r in exact)
            compressed = sum(r.compressed_bytes for r in exact)
            strata.append(
                {
                    "id": f"stratum-{stratum}",
                    "type": "subset",
                    "index": stratum,
                    "label": f"Compressibility band {stratum + 1}/{pool.num_strata}",
                    "outcome": "exact" if len(exact) == len(members) else "failed",
                    "sample_count": len(members),
                    "details": {
                        "exact_chunks": len(exact),
                        "reference_ratio": round(
                            sum(r.original_bytes for r in members) / sum(r.reference_bytes for r in members), 4
                        ),
                        "compression_ratio": round(original / compressed, 4) if compressed else None,
                    },
                }
            )
        metadata = {
            "schema_version": 1,
            "summary": [
                {"key": "compression_ratio", "label": "Compression ratio", "value": round(raw_score, 4)},
                {"key": "bits_per_byte", "label": "Bits per byte", "value": round(total.bits_per_byte, 4)},
                {"key": "exact_chunks", "label": "Chunks restored exactly", "value": total.exact_chunks},
                {"key": "reference_ratio", "label": "Reference ratio", "value": round(total.reference_ratio, 4)},
            ],
            "units": strata,
            "metrics": [
                {"key": "compression_ratio", "label": "Compression ratio",
                 "value": s["details"]["compression_ratio"], "unit_id": s["id"]}
                for s in strata
                if s["details"]["compression_ratio"] is not None
            ],
            "capabilities": {
                "outcome_breakdown": True,
                "score_distribution": any(s["details"]["compression_ratio"] is not None for s in strata),
            },
            "details": {
                "record_format": RECORD_FORMAT,
                "terminal_reason": terminal_reason,
                "raw_score": raw_score,
                "total_chunks": total.total_chunks,
                "chunk_bytes": size,
                "original_bytes": total.original_bytes,
                "compressed_bytes": total.compressed_bytes,
                "reference_bytes": total.reference_bytes,
                "region": str(cfg.get("region", "live")),
                "deadline_ms": deadline_ms,
                "calls": calls,
                "independence": independence,
                "history_rows": records_written,
                "eval_time_in_seconds": round(time.monotonic() - started, 3),
            },
        }
        return GameResult(
            raw_scores=[raw_score],
            winner=0 if raw_score > 0 else -1,
            terminal_reason=terminal_reason,
            steps=len(calls),
            metadata=metadata,
        )

    def _independence(
        self, player: PlayerClient, chunks: list[Chunk], full_bits: list[float] | None, deadline_ms: int,
        calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Re-compress a random subset, in random order, and compare each chunk's code length."""
        count = min(INDEPENDENCE_CHUNKS, len(chunks) // 2)
        if count < 1:
            return {"passed": True, "chunks": 0, "max_relative_gap": 0.0}
        subset = secrets.SystemRandom().sample(range(len(chunks)), count)
        action, status, latency = self._call(
            player, {"op": "compress", "chunks": [_b64(chunks[i].data) for i in subset]}, deadline_ms
        )
        calls.append({"call": "independence", "status": status, "latency_s": round(latency, 3)})
        alone = _code_bits(action, count)
        if full_bits is None or alone is None:
            return {"passed": False, "chunks": count, "max_relative_gap": None}
        gap = max(abs(full_bits[i] - b) / max(b, 1.0) for i, b in zip(subset, alone))
        return {"passed": gap <= MAX_RELATIVE_GAP, "chunks": count, "max_relative_gap": round(gap, 8)}

    def run(self) -> None:
        """Same contract as Referee.run, except that a player that never becomes ready is scored."""
        ctx = RefereeContext.from_env()
        players = [PlayerClient(url) for url in ctx.player_urls]
        try:
            for player in players:
                player.wait_until_ready(self.readiness_timeout_s)
            result = self.play_game(ctx, players)
        except PlayerError:
            result = GameResult(
                raw_scores=[0.0],
                winner=-1,
                terminal_reason="player_not_ready",
                steps=0,
                metadata={"details": {"record_format": RECORD_FORMAT, "terminal_reason": "player_not_ready"}},
            )
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULT_PATH.write_text(json.dumps(asdict(result)))

    def _write_records(self, results: list[ChunkResult]) -> int:
        # A record is a debugging artifact: failing to write one must not change a scored evaluation.
        try:
            self._history_dir.mkdir(parents=True, exist_ok=True)
            rows = band_rows(results)
            with (self._history_dir / "bands.jsonl").open("w") as f:
                for row in rows:
                    f.write(json.dumps({"format": RECORD_FORMAT, **row}) + "\n")
            return len(rows)
        except OSError as e:
            print(f"history write failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 0


if __name__ == "__main__":
    CompressionReferee().run()
