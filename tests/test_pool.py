import collections
import json

import pytest

from helpers import build_pool
from pool import Pool


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return Pool(build_pool(tmp_path_factory.mktemp("pool")))


def test_same_seed_same_chunks_different_seed_different_chunks(pool):
    a, b, c = pool.draw(1, 32), pool.draw(1, 32), pool.draw(2, 32)
    assert [x.data for x in a] == [x.data for x in b]
    assert {x.data for x in a} != {x.data for x in c}


def test_every_stratum_contributes_equally(pool):
    for seed in range(5):
        counts = collections.Counter(chunk.stratum for chunk in pool.draw(seed, 48))
        assert set(counts.values()) == {3} and len(counts) == pool.num_strata


def test_strata_are_ordered_by_reference_size(pool):
    chunks = pool.draw(3, 96)
    mean = [
        sum(c.reference_bytes for c in chunks if c.stratum == s) / sum(1 for c in chunks if c.stratum == s)
        for s in range(pool.num_strata)
    ]
    assert mean == sorted(mean)


def test_holdout_and_live_regions_do_not_overlap(pool):
    raw = pool._path.read_bytes()
    boundary = pool.manifest["live_blocks"] * pool.block_bytes
    for seed in range(3):
        assert all(raw.index(c.data) < boundary for c in pool.draw(seed, 16, "live"))
        assert all(raw.index(c.data) >= boundary for c in pool.draw(seed, 16, "holdout"))


def test_bad_requests_are_refused(pool):
    with pytest.raises(ValueError):
        pool.draw(1, 20)
    with pytest.raises(ValueError):
        pool.draw(1, 16, "elsewhere")


def test_truncated_pool_is_refused(tmp_path):
    root = build_pool(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    (root / "pool.bin").write_bytes((root / "pool.bin").read_bytes()[: manifest["pool_bytes"] - 1])
    with pytest.raises(RuntimeError):
        Pool(root)
