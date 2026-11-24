"""The fixed entropy coder: a batched rANS coder driven by a next-byte predictor.

Every chunk is its own stream. The predictor is stepped once per byte position for the whole
batch; the coder turns each predicted distribution into bits. Decoding replays the same
predictor on the bytes decoded so far, so the stream carries only what the predictor could
not foresee.

The coder is 64-bit rANS with 32-bit renormalisation and 16-bit frequencies. A stream is
`8 bytes final state (little endian)` followed by 32-bit little-endian words in the order the
decoder consumes them.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

ALPHABET = 256
START_TOKEN = 256
PRECISION = 16
TOTAL = 1 << PRECISION
RANS_L = 1 << 31
STATE_BYTES = 8

_U = np.uint64
_PREC = _U(PRECISION)
_MASK = _U(TOTAL - 1)
_L = _U(RANS_L)
_W = _U(32)
_WMASK = _U(0xFFFFFFFF)

# step(tokens[int64 B], state[float32 B,S]) -> (logits[float32 B,256], state[float32 B,S])
StepFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def quantize(logits: np.ndarray) -> np.ndarray:
    """Turn logits [B,256] into integer frequencies [B,256]: each >= 1, each row summing to TOTAL.

    A row holding a non-finite logit is coded with the uniform distribution.
    """
    x = np.array(logits, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != ALPHABET:
        raise ValueError(f"logits must have shape [batch, {ALPHABET}], got {list(x.shape)}")
    x[~np.isfinite(x).all(axis=1)] = 0.0
    x -= x.max(axis=1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=1, keepdims=True)
    freq = np.floor(p * (TOTAL - ALPHABET)).astype(np.int64) + 1
    freq[np.arange(len(freq)), p.argmax(axis=1)] += TOTAL - freq.sum(axis=1)
    return freq.astype(_U)


def _lanes(batch: int) -> np.ndarray:
    return np.arange(batch)


def compress(chunks: np.ndarray, step: StepFn, state: np.ndarray, bits: np.ndarray | None = None) -> list[bytes]:
    """Compress uint8 chunks [B,L] into one rANS stream per chunk.

    If `bits` (float64 [B]) is given, each chunk's ideal code length in bits under the quantised
    predictions is written into it.
    """
    batch, length = chunks.shape
    lanes = _lanes(batch)
    starts = np.empty((length, batch), dtype=_U)
    freqs = np.empty((length, batch), dtype=_U)

    tokens = np.full(batch, START_TOKEN, dtype=np.int64)
    for t in range(length):
        logits, state = step(tokens, state)
        freq = quantize(logits)
        symbols = chunks[:, t]
        cdf = np.cumsum(freq, axis=1) - freq
        freqs[t] = freq[lanes, symbols]
        starts[t] = cdf[lanes, symbols]
        tokens = symbols.astype(np.int64)
    if bits is not None:
        bits[:] = (PRECISION - np.log2(freqs.astype(np.float64))).sum(axis=0)

    # rANS is last-in first-out: encode back to front so the decoder runs front to back.
    x = np.full(batch, RANS_L, dtype=_U)
    emitted = np.zeros((length, batch), dtype=bool)
    words = np.zeros((length, batch), dtype=np.uint32)
    for t in range(length - 1, -1, -1):
        f = freqs[t]
        flush = x >= (f << _U(47))  # ((RANS_L >> PRECISION) << 32) * f
        emitted[t] = flush
        words[t] = np.where(flush, x & _WMASK, 0).astype(np.uint32)
        x = np.where(flush, x >> _W, x)
        x = ((x // f) << _PREC) + (x % f) + starts[t]

    return [
        int(x[b]).to_bytes(STATE_BYTES, "little") + words[emitted[:, b], b].astype("<u4").tobytes()
        for b in range(batch)
    ]


def decompress(payloads: list[bytes], length: int, step: StepFn, state: np.ndarray) -> np.ndarray:
    """Decode one rANS stream per chunk back into uint8 chunks [B,length].

    A stream that is short or carries stray bytes decodes to whatever its readable bits say.
    """
    batch = len(payloads)
    lanes = _lanes(batch)
    x = np.empty(batch, dtype=_U)
    max_words = max((max(len(p) - STATE_BYTES, 0) // 4 for p in payloads), default=0)
    # One spare all-zero column so a stream that runs dry keeps reading zeros.
    feed = np.zeros((batch, max_words + 1), dtype=_U)
    available = np.zeros(batch, dtype=np.int64)
    for b, payload in enumerate(payloads):
        head = payload[:STATE_BYTES].ljust(STATE_BYTES, b"\0")
        x[b] = int.from_bytes(head, "little")
        body = payload[STATE_BYTES:]
        n = len(body) // 4
        feed[b, :n] = np.frombuffer(body[: n * 4], dtype="<u4")
        available[b] = n
    position = np.zeros(batch, dtype=np.int64)

    out = np.empty((batch, length), dtype=np.uint8)
    tokens = np.full(batch, START_TOKEN, dtype=np.int64)
    for t in range(length):
        logits, state = step(tokens, state)
        freq = quantize(logits)
        ends = np.cumsum(freq, axis=1)
        slot = x & _MASK
        symbols = np.minimum((ends <= slot[:, None]).sum(axis=1), ALPHABET - 1)
        f = freq[lanes, symbols]
        start = ends[lanes, symbols] - f
        x = f * (x >> _PREC) + slot - start
        refill = x < _L
        x = np.where(refill, (x << _W) | feed[lanes, np.minimum(position, available)], x)
        position += refill
        out[:, t] = symbols
        tokens = symbols.astype(np.int64)
    return out
