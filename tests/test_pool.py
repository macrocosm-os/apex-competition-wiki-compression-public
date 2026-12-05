import collections
import io
import json

import pytest

from build_pool import PAGE_END, PAGE_START
from helpers import build_pool, synthetic_dump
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


def _small_pool(root, **kwargs):
    root.mkdir()
    return build_pool(root, num_blocks=128, dump=synthetic_dump(200_000, 3), **kwargs)


def test_the_salt_decides_the_sample(tmp_path):
    a = _small_pool(tmp_path / "a")
    b = _small_pool(tmp_path / "b")
    c = _small_pool(tmp_path / "c", salt_hex="11" * 32)
    assert (a / "pool.bin").read_bytes() == (b / "pool.bin").read_bytes()
    assert (a / "pool.bin").read_bytes() != (c / "pool.bin").read_bytes()


def test_the_dump_name_decides_the_sample_too(tmp_path):
    a = _small_pool(tmp_path / "a", dump_name="enwiki-1.xml.bz2")
    b = _small_pool(tmp_path / "b", dump_name="enwiki-2.xml.bz2")
    assert (a / "pool.bin").read_bytes() != (b / "pool.bin").read_bytes()


@pytest.mark.parametrize("source", ["bz2", "stdin"])
def test_every_way_of_reading_the_dump_gives_the_same_pool(tmp_path, source):
    plain = _small_pool(tmp_path / "plain")
    other = _small_pool(tmp_path / source, source=source)
    assert (plain / "pool.bin").read_bytes() == (other / "pool.bin").read_bytes()
    assert (plain / "manifest.json").read_text() == (other / "manifest.json").read_text()


def test_a_read_boundary_anywhere_in_the_last_line_is_fine(tmp_path, monkeypatch):
    import build_pool

    dump = synthetic_dump(20_000, 5)
    for size in range(1, 40):
        monkeypatch.setattr(build_pool, "READ_BYTES", size)
        pages = list(build_pool.iter_pages(io.BytesIO(dump)))
        assert len(pages) == dump.count(PAGE_START)


def test_the_pool_is_whole_pages_of_the_dump(tmp_path):
    root = _small_pool(tmp_path / "p")
    dump = (tmp_path / "p" / "dump.xml").read_bytes()
    pages = [PAGE_START + p for p in (root / "pool.bin").read_bytes().split(PAGE_START)[1:]]
    assert (root / "pool.bin").read_bytes().startswith(PAGE_START) and len(pages) > 2
    assert len(set(pages)) == len(pages)
    assert all(page.endswith(PAGE_END) and page in dump for page in pages[:-1])
    assert pages[-1] in dump  # the last page is cut where the pool ends
    assert len(pages) < dump.count(PAGE_START)


def test_a_sample_smaller_than_the_pool_is_refused(tmp_path):
    (tmp_path / "p").mkdir()
    root = build_pool(tmp_path / "p", num_blocks=128, dump=synthetic_dump(200_000, 3), sample_rate=0.01, check=False)
    assert not (root / "pool.bin").exists()


def test_a_truncated_dump_is_refused(tmp_path):
    dump = synthetic_dump(200_000, 3)
    for cut in (dump[: len(dump) // 2], dump[: dump.rindex(b"</mediawiki>")]):
        root = tmp_path / str(len(cut))
        root.mkdir()
        assert not (build_pool(root, num_blocks=16, dump=cut, sample_rate=1.0, check=False) / "pool.bin").exists()


def test_manifest_fields(tmp_path):
    manifest = json.loads((_small_pool(tmp_path / "p") / "manifest.json").read_text())
    assert set(manifest) == {
        "format", "block_bytes", "num_blocks", "live_blocks", "num_strata", "pool_bytes", "pool_sha256",
        "pool_pages", "dump", "dump_pages", "dump_page_bytes", "sample_rate", "reference",
        "reference_text_sha256", "reference_total_bytes",
    }
