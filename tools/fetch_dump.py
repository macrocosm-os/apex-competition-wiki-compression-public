"""Streams one large file over HTTP to stdout, in order, fetching its ranges over a few connections.

    python tools/fetch_dump.py URL --bytes N --sha1 HEX --user-agent "name (contact)" \
        | lbzip2 -dc | python tools/build_pool.py --dump - ...

Each range is retried and resumed on its own, so a dropped or stalled connection costs one range,
not the download, and nothing is written to disk. Exits non-zero, after the last byte, if the
file's size or sha1 is not the one given.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

READ_BYTES = 1 << 20
PROGRESS_BYTES = 10**9
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class WrongFile(Exception):
    """The server holds a different file; retrying cannot help."""


class Fetcher:
    def __init__(self, url: str, total: int, user_agent: str, range_bytes: int, connections: int,
                 attempts: int, retry_wait: float, timeout: float, min_rate: float) -> None:
        self.url, self.total, self.user_agent = url, total, user_agent
        self.attempts, self.retry_wait, self.timeout = attempts, retry_wait, timeout
        self.connections = connections
        self.range_deadline = max(timeout, range_bytes / min_rate)
        self.ranges = [(start, min(start + range_bytes, total)) for start in range(0, total, range_bytes)]
        self.next = 0
        self.done: dict[int, bytes] = {}
        self.error: BaseException | None = None
        self.cond = threading.Condition()
        # Ranges fetched ahead of the writer are held in memory; this bounds how many.
        self.slots = threading.Semaphore(2 * connections)

    def _get(self, start: int, end: int) -> bytes:
        got = bytearray()
        for attempt in range(1, self.attempts + 1):
            first = start + len(got)
            request = urllib.request.Request(
                self.url, headers={"User-Agent": self.user_agent, "Range": f"bytes={first}-{end - 1}"}
            )
            began = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    found = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                    if response.status != 206 or found is None:
                        raise OSError(f"no partial content: {response.status} {response.headers.get('Content-Range')!r}")
                    if int(found[3]) != self.total:
                        raise WrongFile(f"the server's file is {found[3]} bytes, expected {self.total}")
                    if (int(found[1]), int(found[2])) != (first, end - 1):
                        raise OSError(f"asked for bytes {first}-{end - 1}, got {found[0]}")
                    while len(got) < end - start:
                        piece = response.read(min(READ_BYTES, end - start - len(got)))
                        if not piece:
                            break
                        got += piece
                        if time.monotonic() - began > self.range_deadline:
                            raise TimeoutError("range is arriving too slowly")
                if len(got) == end - start:
                    return bytes(got)
            except urllib.error.HTTPError as e:
                if e.code in (404, 410, 416):
                    raise WrongFile(f"{e.code} {e.reason}") from e
                reason = f"{e.code} {e.reason}"
            except (OSError, http.client.HTTPException) as e:
                reason = f"{type(e).__name__}: {e}"
            else:
                reason = "connection closed early"
            print(f"bytes {start}-{end - 1}: attempt {attempt} failed ({reason}); {len(got)} bytes kept",
                  file=sys.stderr, flush=True)
            time.sleep(min(self.retry_wait * attempt, 120))
        raise RuntimeError(f"bytes {start}-{end - 1}: gave up after {self.attempts} attempts")

    def _worker(self) -> None:
        while True:
            self.slots.acquire()
            with self.cond:
                if self.next >= len(self.ranges) or self.error is not None:
                    return
                index, self.next = self.next, self.next + 1
            try:
                data = self._get(*self.ranges[index])
            except BaseException as e:  # noqa: BLE001 - handed to the writer
                with self.cond:
                    self.error = self.error or e
                    self.cond.notify_all()
                return
            with self.cond:
                self.done[index] = data
                self.cond.notify_all()

    def stream(self, out) -> str:
        """Write the whole file to `out` in order; returns its sha1."""
        for _ in range(self.connections):
            threading.Thread(target=self._worker, daemon=True).start()
        digest, written, began = hashlib.sha1(), 0, time.monotonic()
        next_report = PROGRESS_BYTES
        for index in range(len(self.ranges)):
            with self.cond:
                while index not in self.done and self.error is None:
                    self.cond.wait()
                if index not in self.done:
                    raise self.error
                data = self.done.pop(index)
            out.write(data)
            digest.update(data)
            written += len(data)
            self.slots.release()
            if written >= next_report:
                rate = written / max(time.monotonic() - began, 1e-9) / 1e6
                print(f"fetched {written / 1e9:.0f} of {self.total / 1e9:.1f} GB, {rate:.1f} MB/s",
                      file=sys.stderr, flush=True)
                next_report += PROGRESS_BYTES
        out.flush()
        return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--bytes", type=int, required=True, help="the file's size")
    parser.add_argument("--sha1", required=True, help="the file's sha1")
    parser.add_argument("--user-agent", required=True, help="who is downloading, with a way to reach them")
    parser.add_argument("--connections", type=int, default=2)
    parser.add_argument("--range-bytes", type=int, default=32 << 20)
    parser.add_argument("--attempts", type=int, default=30, help="per range")
    parser.add_argument("--retry-wait", type=float, default=5.0, help="seconds, times the attempt number")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds without data before a retry")
    parser.add_argument("--min-rate", type=float, default=100_000, help="bytes/s below which a range is retried")
    args = parser.parse_args()

    fetcher = Fetcher(args.url, args.bytes, args.user_agent, args.range_bytes, args.connections,
                      args.attempts, args.retry_wait, args.timeout, args.min_rate)
    try:
        sha1 = fetcher.stream(sys.stdout.buffer)
    except BrokenPipeError:
        print("the reader stopped before the end of the file", file=sys.stderr, flush=True)
        os._exit(1)
    except (WrongFile, RuntimeError) as e:
        print(f"download failed: {e}", file=sys.stderr, flush=True)
        os._exit(1)
    if sha1 != args.sha1:
        print(f"sha1 is {sha1}, expected {args.sha1}", file=sys.stderr, flush=True)
        os._exit(1)


if __name__ == "__main__":
    main()
