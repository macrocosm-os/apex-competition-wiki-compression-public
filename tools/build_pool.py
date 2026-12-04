"""Builds the referee's text pool: a keyed sample of pages from a Wikipedia XML dump.

    lbzip2 -dc enwiki-20261101-pages-articles.xml.bz2 | python tools/build_pool.py --dump - \
        --dump-name enwiki-20261101-pages-articles.xml.bz2 --reference-text enwik8 \
        --salt-hex <64 hex characters> --out referee/pool

Every `<page>` of the dump gets a key from the salt, the dump's name and the page id. The pages
with the smallest keys, in key order, are joined until the pool holds `--pool-bytes`, then cut into
fixed blocks. Each block gets the size the reference model (tools/reference.py, fitted on
`--reference-text`) reaches on it and a stratum from where that size falls in the pool-wide
distribution. The last `--holdout-fraction` of the blocks is set aside and never drawn in a live
round. The same dump, salt and options always give the same pool.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import hmac
import json
import re
import secrets
import sys
import tempfile
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference  # noqa: E402

FORMAT = "wiki-pool/2"
PAGE_START = b"  <page>\n"
PAGE_END = b"  </page>\n"
DUMP_END = b"</mediawiki>"
PAGE_ID = re.compile(rb"<id>(\d+)</id>")
READ_BYTES = 1 << 26
PROGRESS_BYTES = 5 * 10**9


class DumpError(ValueError):
    """The input is not a complete dump."""


def iter_pages(stream: BinaryIO) -> Iterator[bytes]:
    """Yield each `<page>` element of a dump, opening line through closing line."""
    buf, pos = b"", 0
    while True:
        start = buf.find(PAGE_START, pos)
        end = buf.find(PAGE_END, start) if start >= 0 else -1
        if end >= 0:
            pos = end + len(PAGE_END)
            yield buf[start:pos]
            continue
        more = stream.read(READ_BYTES)
        if not more:
            break
        # Keep enough of an unfinished tail for a page start or the dump's end split across reads.
        keep = start if start >= 0 else max(pos, len(buf) - 64)
        buf, pos = buf[keep:] + more, 0
    tail = buf[pos:]
    if PAGE_START in tail:
        raise DumpError("the dump ends inside a page")
    if DUMP_END not in tail:
        raise DumpError(f"the dump does not end with {DUMP_END.decode()}; it may be truncated")


def page_key(salt: bytes, dump_name: str, page: bytes) -> tuple[int, int]:
    """(key, page id): the key orders pages for the sample."""
    found = PAGE_ID.search(page, 0, 4096)
    if found is None:
        raise DumpError("a page has no <id>")
    page_id = int(found.group(1))
    digest = hmac.new(salt, b"page:%s:%d" % (dump_name.encode(), page_id), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big"), page_id


def open_dump(path: str) -> BinaryIO:
    if path == "-":
        return sys.stdin.buffer
    return bz2.open(path, "rb") if path.endswith(".bz2") else open(path, "rb")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True, help="pages-articles XML: a path (.bz2 or plain) or - for stdin")
    parser.add_argument("--dump-name", help="the dump's file name; part of every page's key (default: the --dump file name)")
    parser.add_argument("--reference-text", type=Path, required=True, help="public text the reference is fitted on")
    parser.add_argument("--reference-bytes", type=int, help="fit on only the first this many bytes")
    parser.add_argument("--expect-reference-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--salt-hex", help="keys the sample and the draw; a random one is generated when omitted")
    parser.add_argument("--sample-rate", type=float, default=0.01, help="share of pages kept as candidates")
    parser.add_argument("--pool-bytes", type=int, default=400_000_000)
    parser.add_argument("--block-bytes", type=int, default=4096)
    parser.add_argument("--num-strata", type=int, default=64)
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--expect-pool-sha256", help="sha256 of the resulting pool.bin")
    parser.add_argument("--work-dir", type=Path, help="where the candidate pages are spooled")
    args = parser.parse_args()

    dump_name = args.dump_name or ("" if args.dump == "-" else Path(args.dump).name)
    if not dump_name:
        raise SystemExit("--dump-name is required when the dump comes from stdin")
    if not 0 < args.sample_rate <= 1:
        raise SystemExit("--sample-rate must be in (0, 1]")
    if not 1 <= args.num_strata <= 256:
        raise SystemExit("--num-strata must be between 1 and 256")
    num_blocks = args.pool_bytes // args.block_bytes
    pool_bytes = num_blocks * args.block_bytes
    if num_blocks < args.num_strata:
        raise SystemExit("--pool-bytes holds fewer blocks than there are strata")

    reference_text = np.fromfile(args.reference_text, dtype=np.uint8, count=args.reference_bytes or -1)
    reference_sha256 = hashlib.sha256(reference_text.tobytes()).hexdigest()
    if args.expect_reference_sha256 and reference_sha256 != args.expect_reference_sha256:
        raise SystemExit(f"reference text sha256 is {reference_sha256}, expected {args.expect_reference_sha256}")
    if len(reference_text) < 4:
        raise SystemExit("the reference text is too small to fit on")

    salt_hex = args.salt_hex or secrets.token_hex(32)
    # The referee keys its draw with these same bytes (referee/pool.py), under a different message.
    salt = salt_hex.encode()
    threshold = min(int(args.sample_rate * 2**64), 2**64)

    args.out.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[int, int, int, int]] = []  # key, page id, spool offset, length
    seen_pages = seen_bytes = spooled = 0
    next_report = PROGRESS_BYTES
    with tempfile.TemporaryFile(dir=args.work_dir) as spool:
        try:
            for page in iter_pages(open_dump(args.dump)):
                seen_pages += 1
                seen_bytes += len(page)
                key, page_id = page_key(salt, dump_name, page)
                if key < threshold:
                    candidates.append((key, page_id, spooled, len(page)))
                    spool.write(page)
                    spooled += len(page)
                if seen_bytes >= next_report:
                    print(f"read {seen_bytes / 1e9:.0f} GB of pages, {seen_pages} pages", file=sys.stderr, flush=True)
                    next_report += PROGRESS_BYTES
        except DumpError as e:
            raise SystemExit(str(e)) from e
        if spooled < pool_bytes:
            raise SystemExit(
                f"the sample holds {spooled} bytes, fewer than --pool-bytes {pool_bytes}; raise --sample-rate"
            )

        candidates.sort()
        pool_hash = hashlib.sha256()
        written = pool_pages = 0
        with (args.out / "pool.bin").open("wb") as dst:
            for _, _, offset, length in candidates:
                spool.seek(offset)
                piece = spool.read(min(length, pool_bytes - written))
                dst.write(piece)
                pool_hash.update(piece)
                written += len(piece)
                pool_pages += 1
                if written == pool_bytes:
                    break
    if args.expect_pool_sha256 and pool_hash.hexdigest() != args.expect_pool_sha256:
        raise SystemExit(f"pool sha256 is {pool_hash.hexdigest()}, expected {args.expect_pool_sha256}")

    model = reference.Reference(reference_text)
    del reference_text
    pool = np.memmap(args.out / "pool.bin", dtype=np.uint8, mode="r").reshape(num_blocks, args.block_bytes)
    span = 4096
    sizes = np.concatenate([model.cost_bytes(pool[start : start + span]) for start in range(0, num_blocks, span)])
    del pool
    # The index stores sizes as 16-bit values.
    sizes = np.minimum(sizes, 65_535)

    # Strata are quantiles of the reference size, taken separately inside the live and the holdout
    # region so both hold every stratum; ties are broken by block order.
    live_blocks = int(num_blocks * (1 - args.holdout_fraction))
    strata = np.empty(num_blocks, dtype=np.uint8)
    for region in (slice(0, live_blocks), slice(live_blocks, num_blocks)):
        rank = np.argsort(np.argsort(sizes[region], kind="stable"), kind="stable")
        strata[region] = rank * args.num_strata // max(len(rank), 1)
    sizes.astype("<u2").tofile(args.out / "reference.u16")
    strata.tofile(args.out / "strata.u8")
    (args.out / "salt").write_text(salt_hex)

    manifest = {
        "format": FORMAT,
        "block_bytes": args.block_bytes,
        "num_blocks": int(num_blocks),
        "live_blocks": live_blocks,
        "num_strata": args.num_strata,
        "pool_bytes": int(pool_bytes),
        "pool_sha256": pool_hash.hexdigest(),
        "pool_pages": pool_pages,
        "dump": dump_name,
        "dump_pages": seen_pages,
        "dump_page_bytes": seen_bytes,
        "sample_rate": args.sample_rate,
        "reference": reference.NAME,
        "reference_text_sha256": reference_sha256,
        "reference_total_bytes": int(sizes.sum()),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
