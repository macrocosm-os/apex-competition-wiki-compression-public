"""wiki_compression PLAYER server (the image's `entrypoints.evaluate.command`).

Serves the submitted ONNX predictor behind the gym_v1 HTTP API. The referee sends two kinds of
`/act` observation:

    {"op": "compress",   "chunks":   [<base64 chunk>, ...]}
        -> {"payloads": [<base64 stream>, ...], "bits": [<code length of each chunk>, ...]}
    {"op": "decompress", "payloads": [<base64 stream>, ...], "chunk_bytes": <int>}
        -> {"chunks":   [<base64 chunk>, ...]}

The predictor is the only thing that models the text; the entropy coder in codec.py is fixed.
Each call prints one line to stdout — call, batch, latency, status — so a submission's own
timing is visible in its logs.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

import codec
from gym_v1.player import Player, serve  # vendored; see player/gym_v1/
from model import InvalidModel, Predictor

SUBMISSION_PATH = Path("/app/submission.onnx")
MAX_CHUNKS = 1024
MAX_CHUNK_BYTES = 65_536


def _log(**fields: Any) -> None:
    print(json.dumps({"ts": round(time.time(), 3), **fields}), flush=True)


def _decode_list(items: Any, max_item_bytes: int) -> list[bytes]:
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_CHUNKS:
        raise ValueError(f"expected a list of 1..{MAX_CHUNKS} base64 strings")
    out = []
    for item in items:
        if not isinstance(item, str) or len(item) > 4 * (max_item_bytes // 3 + 1):
            raise ValueError("each entry must be a base64 string within the size limit")
        try:
            out.append(base64.b64decode(item, validate=True))
        except binascii.Error as e:
            raise ValueError("each entry must be valid base64") from e
    return out


def _encode_list(items: list[bytes]) -> list[str]:
    return [base64.b64encode(item).decode("ascii") for item in items]


class CompressionPlayer(Player):
    def __init__(self, path: Path) -> None:
        self._error: str | None = None
        self._predictor: Predictor | None = None
        # The coder is a single-stream-of-control program; calls are served one at a time.
        self._lock = threading.Lock()
        try:
            self._predictor = Predictor(path)
            _log(event="model_loaded", state_size=self._predictor.state_size)
        except InvalidModel as e:
            self._error = str(e)
            _log(event="model_rejected", reason=self._error)

    def is_ready(self) -> bool:
        return self._predictor is not None

    def reset(self, match_id: str, player_index: int, seed: int, config: dict[str, Any]) -> None:
        pass  # every call starts from the zero state; nothing carries between calls

    def act(self, observation: Any, deadline_ms: int) -> Any:  # noqa: ARG002
        started = time.monotonic()
        op = observation.get("op") if isinstance(observation, dict) else None
        status, batch = "ok", 0
        try:
            if self._predictor is None:
                raise ValueError(f"model rejected: {self._error}")
            with self._lock:
                if op == "compress":
                    raw = _decode_list(observation.get("chunks"), MAX_CHUNK_BYTES)
                    batch = len(raw)
                    if len({len(c) for c in raw}) != 1 or not raw[0]:
                        raise ValueError("chunks must be non-empty and of equal length")
                    chunks = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(batch, len(raw[0]))
                    bits = np.zeros(batch)
                    payloads = codec.compress(
                        chunks, self._predictor.step, self._predictor.initial_state(batch), bits=bits
                    )
                    return {"payloads": _encode_list(payloads), "bits": [round(float(b), 3) for b in bits]}
                if op == "decompress":
                    length = observation.get("chunk_bytes")
                    if not isinstance(length, int) or isinstance(length, bool) or not 1 <= length <= MAX_CHUNK_BYTES:
                        raise ValueError(f"chunk_bytes must be an integer in 1..{MAX_CHUNK_BYTES}")
                    payloads = _decode_list(observation.get("payloads"), 2 * MAX_CHUNK_BYTES)
                    batch = len(payloads)
                    chunks = codec.decompress(
                        payloads, length, self._predictor.step, self._predictor.initial_state(batch)
                    )
                    return {"chunks": _encode_list([row.tobytes() for row in chunks])}
                raise ValueError(f"unknown op {op!r}")
        except Exception as e:
            status = f"error: {type(e).__name__}: {e}"
            return {"error": status}
        finally:
            _log(call=str(op), batch=batch, latency_s=round(time.monotonic() - started, 3), status=status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=SUBMISSION_PATH)
    args = parser.parse_args()
    serve(CompressionPlayer(args.model), port=args.port, readiness_path="/health")
