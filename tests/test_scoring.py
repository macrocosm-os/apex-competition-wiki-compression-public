import pytest

from scoring import EXACT, MISMATCH, MISSING, ChunkResult, score


def _chunk(index, compressed, outcome=EXACT, reference=2000, original=4096):
    return ChunkResult(index, index % 4, original, reference, compressed, outcome)


def test_score_is_the_compression_ratio():
    total = score([_chunk(0, 1000), _chunk(1, 1500, reference=2500)])
    assert total.raw_score == pytest.approx(8192 / 2500)
    assert total.reference_ratio == pytest.approx(8192 / 4500)
    assert total.bits_per_byte == pytest.approx(8 * 2500 / 8192)


def test_smaller_streams_always_score_higher():
    scores = [score([_chunk(0, size), _chunk(1, 1200)]).raw_score for size in (1400, 1200, 1000, 800)]
    assert scores == sorted(scores) and len(set(scores)) == len(scores)


@pytest.mark.parametrize("outcome", [MISMATCH, MISSING])
def test_one_chunk_that_is_not_exact_scores_zero(outcome):
    results = [_chunk(i, 900) for i in range(15)] + [_chunk(15, 1, outcome)]
    assert score(results).raw_score == 0.0


def test_no_shrinkage_scores_zero():
    assert score([_chunk(0, 4096), _chunk(1, 4096)]).raw_score == 0.0
    assert score([_chunk(0, 5000), _chunk(1, 3200)]).raw_score == 0.0


def test_empty_streams_and_no_chunks_score_zero():
    assert score([_chunk(0, 0), _chunk(1, 0)]).raw_score == 0.0
    assert score([]).raw_score == 0.0
