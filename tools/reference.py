"""The reference compressor: a fixed order-3 byte model with back-off, fitted once on public text.

`cost_bytes(block)` is the size an ideal entropy coder would reach on the block when driven by
this model. It is used only to describe how compressible a block is; it does not adapt and it is
deliberately far weaker than a trained network.
"""

from __future__ import annotations

import numpy as np

NAME = "order3-backoff/1"
BACKOFF = 2.0


class Reference:
    def __init__(self, text: np.ndarray) -> None:
        t = np.asarray(text, dtype=np.uint8).astype(np.uint32)
        if len(t) < 4:
            raise ValueError("the reference needs text to fit on")
        self._c0 = np.bincount(t, minlength=256).astype(np.float64)
        self._c1 = np.bincount((t[:-1] << 8) | t[1:], minlength=1 << 16).astype(np.float64)
        self._c2 = np.bincount((t[:-2] << 16) | (t[1:-1] << 8) | t[2:], minlength=1 << 24).astype(np.float32)
        self._keys3, counts3 = np.unique(
            (t[:-3] << 24) | (t[1:-2] << 16) | (t[2:-1] << 8) | t[3:], return_counts=True
        )
        self._c3 = counts3.astype(np.float32)

    def _count3(self, keys: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(self._keys3, keys), len(self._keys3) - 1)
        return np.where(self._keys3[at] == keys, self._c3[at], 0.0).astype(np.float64)

    def cost_bytes(self, blocks: np.ndarray) -> np.ndarray:
        """Ideal coded size in bytes of each row of `blocks` (uint8 [n, length]), rounded up."""
        b = np.asarray(blocks, dtype=np.uint8).astype(np.uint32)
        p = (self._c0[b] + 1.0) / (self._c0.sum() + 256.0)
        k1 = (b[:, :-1] << 8) | b[:, 1:]
        p[:, 1:] = (self._c1[k1] + BACKOFF * p[:, 1:]) / (self._c0[b[:, :-1]] + BACKOFF)
        k2 = (b[:, :-2] << 16) | (b[:, 1:-1] << 8) | b[:, 2:]
        p[:, 2:] = (self._c2[k2] + BACKOFF * p[:, 2:]) / (self._c1[k1[:, :-1]] + BACKOFF)
        k3 = (b[:, :-3] << 24) | (b[:, 1:-2] << 16) | (b[:, 2:-1] << 8) | b[:, 3:]
        p[:, 3:] = (self._count3(k3) + BACKOFF * p[:, 3:]) / (self._c2[k2[:, :-1]] + BACKOFF)
        return np.ceil(-np.log2(p).sum(axis=1) / 8.0).astype(np.int64)
