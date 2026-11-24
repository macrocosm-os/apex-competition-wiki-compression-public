import numpy as np
import pytest

import codec
from helpers import bigram_model, nan_model, save, synthetic_text, uniform_model
from model import Predictor


def _chunks(batch: int, length: int, seed: int = 3) -> np.ndarray:
    return np.frombuffer(synthetic_text(batch * length, seed), dtype=np.uint8).reshape(batch, length)


def _roundtrip(predictor: Predictor, chunks: np.ndarray) -> tuple[list[bytes], np.ndarray]:
    payloads = codec.compress(chunks, predictor.step, predictor.initial_state(len(chunks)))
    decoded = codec.decompress(payloads, chunks.shape[1], predictor.step, predictor.initial_state(len(chunks)))
    return payloads, decoded


def test_quantize_rows_are_valid_distributions():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 20, size=(64, 256)).astype(np.float32)
    logits[3] = np.nan
    logits[4, 7] = np.inf
    logits[5] = 3.0e38
    freq = codec.quantize(logits)
    assert freq.dtype == np.uint64 and (freq >= 1).all() and (freq.sum(axis=1) == codec.TOTAL).all()
    assert (freq[3] == codec.TOTAL // 256).all() and (freq[4] == codec.TOTAL // 256).all()


def test_roundtrip_is_exact_and_smaller(tmp_path):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = _chunks(32, 300)
    payloads, decoded = _roundtrip(predictor, chunks)
    assert (decoded == chunks).all()
    assert sum(map(len, payloads)) < chunks.size * 0.75


def test_roundtrip_is_exact_for_arbitrary_bytes(tmp_path):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = np.random.default_rng(5).integers(0, 256, size=(8, 200), dtype=np.uint8)
    _, decoded = _roundtrip(predictor, chunks)
    assert (decoded == chunks).all()


@pytest.mark.parametrize("build", [uniform_model, nan_model])
def test_uninformative_predictor_roundtrips_without_saving_bytes(tmp_path, build):
    predictor = Predictor(save(build(), tmp_path / "m.onnx"))
    chunks = _chunks(4, 128)
    payloads, decoded = _roundtrip(predictor, chunks)
    assert (decoded == chunks).all()
    assert all(len(p) >= chunks.shape[1] for p in payloads)


def test_same_input_gives_same_streams(tmp_path):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = _chunks(8, 200)
    assert _roundtrip(predictor, chunks)[0] == _roundtrip(predictor, chunks)[0]


@pytest.mark.parametrize("damage", ["empty", "short", "truncated", "odd_length", "flipped"])
def test_damaged_streams_decode_to_something_else(tmp_path, damage):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = _chunks(4, 200)
    payloads, _ = _roundtrip(predictor, chunks)
    first = payloads[0]
    payloads[0] = {
        "empty": b"",
        "short": first[:3],
        "truncated": first[: len(first) // 2],
        "odd_length": first[:-1],
        "flipped": bytes([first[0] ^ 0xFF]) + first[1:],
    }[damage]
    decoded = codec.decompress(payloads, chunks.shape[1], predictor.step, predictor.initial_state(4))
    assert decoded.shape == chunks.shape
    assert not (decoded[0] == chunks[0]).all()
    assert (decoded[1:] == chunks[1:]).all()


def test_reported_code_lengths_match_the_streams(tmp_path):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = _chunks(16, 300)
    bits = np.zeros(len(chunks))
    payloads = codec.compress(chunks, predictor.step, predictor.initial_state(len(chunks)), bits=bits)
    assert payloads == codec.compress(chunks, predictor.step, predictor.initial_state(len(chunks)))
    # The stream is the ideal code length plus the 8-byte final state, rounded up to 32-bit words.
    for b, payload in zip(bits, payloads):
        assert 0 < b <= 8 * (len(payload) - codec.STATE_BYTES) + 32
        assert 8 * (len(payload) - codec.STATE_BYTES) <= b + 64


def test_a_chunks_code_length_does_not_depend_on_its_batch(tmp_path):
    predictor = Predictor(save(bigram_model(synthetic_text(60_000, 1)), tmp_path / "m.onnx"))
    chunks = _chunks(16, 300)
    together, alone = np.zeros(16), np.zeros(4)
    codec.compress(chunks, predictor.step, predictor.initial_state(16), bits=together)
    codec.compress(chunks[[9, 2, 14, 5]], predictor.step, predictor.initial_state(4), bits=alone)
    assert np.allclose(together[[9, 2, 14, 5]], alone, rtol=1e-9)
