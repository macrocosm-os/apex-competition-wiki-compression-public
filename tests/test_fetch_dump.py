import hashlib
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from helpers import ROOT

BLOB = np.random.default_rng(7).integers(0, 256, size=1_000_003, dtype=np.uint8).tobytes()
SHA1 = hashlib.sha1(BLOB).hexdigest()


class FlakyFile(BaseHTTPRequestHandler):
    """Serves BLOB by range. Request 2 is cut off halfway, 3 gets a 503 and 4 stalls."""

    count = 0
    lock = threading.Lock()

    def do_GET(self):  # noqa: N802
        with FlakyFile.lock:
            FlakyFile.count += 1
            number = FlakyFile.count
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
        body = BLOB[first : last + 1]
        if number == 3:
            self.send_error(503)
            return
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(BLOB)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if number == 2:
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        if number == 4:
            time.sleep(2)
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    FlakyFile.count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyFile)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/dump.xml.bz2"
    server.shutdown()
    server.server_close()


def _fetch(url, size=len(BLOB), sha1=SHA1):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / "fetch_dump.py"), url, "--bytes", str(size), "--sha1", sha1,
         "--user-agent", "test", "--connections", "3", "--range-bytes", "65536", "--retry-wait", "0.01",
         "--timeout", "0.5"],
        capture_output=True, timeout=60,
    )


def test_the_file_arrives_whole_and_in_order_despite_failures(url):
    run = _fetch(url)
    assert run.returncode == 0, run.stderr.decode()
    assert run.stdout == BLOB
    assert run.stderr.decode().count("failed") >= 3


def test_a_different_sha1_fails(url):
    run = _fetch(url, sha1="0" * 40)
    assert run.returncode != 0 and b"sha1" in run.stderr


def test_a_different_size_fails(url):
    run = _fetch(url, size=len(BLOB) + 1)
    assert run.returncode != 0 and b"expected" in run.stderr
