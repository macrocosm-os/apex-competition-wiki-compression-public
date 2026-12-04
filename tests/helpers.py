"""Small ONNX graphs and a synthetic text pool for the tests. No torch, no network."""

from __future__ import annotations

import bz2
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
FIT_BYTES = 100_000
WORDS = (
    "the of and in to a is was for as by with on that from at his it an were are which this be or had "
    "first one their not but has new also who its two after other they have been [[ ]] {{ }} == '' "
    "<title> </title> <page> </page> <text> &quot; &lt; &gt; | # * history category image thumb ref"
).split()


def synthetic_text(num_bytes: int, seed: int = 0) -> bytes:
    """Word soup with a skewed word distribution; some stretches are noisier than others."""
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, len(WORDS) + 1)
    weights /= weights.sum()
    out = bytearray()
    while len(out) < num_bytes:
        if rng.random() < 0.15:
            out += rng.integers(48, 123, size=int(rng.integers(8, 200)), dtype=np.uint8).tobytes()
        out += " ".join(rng.choice(WORDS, size=40, p=weights)).encode() + b"\n"
    return bytes(out[:num_bytes])


def _escape(text: bytes) -> bytes:
    return text.replace(b"&", b"&amp;").replace(b"<", b"&lt;").replace(b">", b"&gt;").replace(b'"', b"&quot;")


def synthetic_dump(num_bytes: int, seed: int = 0) -> bytes:
    """A pages-articles-style XML dump of at least `num_bytes`, its page text made by synthetic_text."""
    rng = np.random.default_rng(seed)
    out = bytearray(b'<mediawiki xml:lang="en">\n  <siteinfo>\n    <sitename>Synthetic</sitename>\n  </siteinfo>\n')
    page_id = 10
    while len(out) < num_bytes:
        body = _escape(synthetic_text(int(rng.integers(100, 4000)), seed * 1_000_003 + page_id))
        out += (
            f"  <page>\n    <title>Page {page_id}</title>\n    <ns>0</ns>\n    <id>{page_id}</id>\n"
            f"    <revision>\n      <id>{page_id * 7 + 3}</id>\n"
            f'      <text bytes="{len(body)}" xml:space="preserve">'
        ).encode() + body + b"</text>\n    </revision>\n  </page>\n"
        page_id += int(rng.integers(1, 20))
    return bytes(out + b"</mediawiki>\n")


def build_pool(root: Path, num_blocks: int = 1024, block_bytes: int = 256, seed: int = 0,
               salt_hex: str = "00" * 32, sample_rate: float = 0.5, dump: bytes | None = None,
               check: bool = True, source: str = "file", dump_name: str = "dump.xml") -> Path:
    """Builds a pool from a synthetic dump about three times its size; returns the pool directory.

    `source` is how the builder reads the dump: "file" (plain XML), "bz2" or "stdin".
    """
    dump = dump if dump is not None else synthetic_dump(3 * num_blocks * block_bytes, seed)
    (root / "dump.xml").write_bytes(dump)
    if source == "bz2":
        (root / "dump.xml.bz2").write_bytes(bz2.compress(dump))
    (root / "reference.txt").write_bytes(synthetic_text(FIT_BYTES, seed + 1000))
    out = root / "pool"
    dump_arg = {"file": str(root / "dump.xml"), "bz2": str(root / "dump.xml.bz2"), "stdin": "-"}[source]
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_pool.py"), "--dump", dump_arg, "--dump-name", dump_name,
         "--reference-text", str(root / "reference.txt"), "--out", str(out),
         "--pool-bytes", str(num_blocks * block_bytes), "--block-bytes", str(block_bytes), "--num-strata", "16",
         "--sample-rate", str(sample_rate), "--salt-hex", salt_hex, "--work-dir", str(root)],
        input=dump if source == "stdin" else None, check=check, capture_output=True,
    )
    return out


def _model(nodes: list, initializers: list, state: int = 1, batch: Any = "batch", token_type: int = TensorProto.INT64,
           inputs: tuple[str, str] = ("tokens", "state_in"), outputs: tuple[str, str] = ("logits", "state_out"),
           ) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "predictor",
        [helper.make_tensor_value_info(inputs[0], token_type, [batch]),
         helper.make_tensor_value_info(inputs[1], TensorProto.FLOAT, [batch, state])],
        [helper.make_tensor_value_info(outputs[0], TensorProto.FLOAT, [batch, 256]),
         helper.make_tensor_value_info(outputs[1], TensorProto.FLOAT, [batch, state])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model


def table_model(table: np.ndarray, **kwargs: Any) -> onnx.ModelProto:
    """logits = table[token]: a predictor that looks only at the previous byte."""
    return _model(
        [helper.make_node("Gather", ["table", "tokens"], ["logits"], axis=0),
         helper.make_node("Identity", ["state_in"], ["state_out"])],
        [numpy_helper.from_array(table.astype(np.float32), "table")],
        **kwargs,
    )


def bigram_model(text: bytes, **kwargs: Any) -> onnx.ModelProto:
    data = np.frombuffer(text, dtype=np.uint8)
    counts = np.ones((257, 256))
    np.add.at(counts, (data[:-1], data[1:]), 1)
    counts[256] = np.bincount(data, minlength=256) + 1
    return table_model(np.log(counts / counts.sum(axis=1, keepdims=True)), **kwargs)


def uniform_model() -> onnx.ModelProto:
    return table_model(np.zeros((257, 256)))


def constant_model(text: bytes) -> onnx.ModelProto:
    counts = np.bincount(np.frombuffer(text, dtype=np.uint8), minlength=256) + 1.0
    return table_model(np.tile(np.log(counts / counts.sum()), (257, 1)))


def random_weights_model(seed: int = 0) -> onnx.ModelProto:
    return table_model(np.random.default_rng(seed).normal(0, 4, size=(257, 256)))


def nan_model() -> onnx.ModelProto:
    return table_model(np.full((257, 256), np.nan))


def infinite_model() -> onnx.ModelProto:
    table = np.zeros((257, 256))
    table[:, 0] = np.inf
    return table_model(table)


def noisy_model(text: bytes) -> onnx.ModelProto:
    """A bigram predictor whose logits carry fresh random noise on every call."""
    base = bigram_model(text)
    table = numpy_helper.to_array(base.graph.initializer[0])
    return _model(
        [helper.make_node("Gather", ["table", "tokens"], ["clean"], axis=0),
         helper.make_node("RandomNormalLike", ["clean"], ["noise"], scale=0.5),
         helper.make_node("Add", ["clean", "noise"], ["logits"]),
         helper.make_node("Identity", ["state_in"], ["state_out"])],
        [numpy_helper.from_array(table, "table")],
    )


def table_plus_model(text: bytes, nodes: list, initializers: list, term: str, state: int = 1) -> onnx.ModelProto:
    """logits = bigram_table[token] + `term`, where `nodes` compute `term` from "base" (the bigram logits)."""
    table = numpy_helper.to_array(bigram_model(text).graph.initializer[0])
    return _model(
        [helper.make_node("Gather", ["table", "tokens"], ["base"], axis=0), *nodes,
         helper.make_node("Add", ["base", term], ["logits"]),
         helper.make_node("Identity", ["state_in"], ["state_out"])],
        [numpy_helper.from_array(table, "table"), *initializers],
        state=state,
    )


def loop_model(text: bytes) -> onnx.ModelProto:
    """A bigram predictor routed through a Loop."""
    body = helper.make_graph(
        [helper.make_node("Identity", ["c"], ["c_out"]), helper.make_node("Identity", ["v"], ["v_out"])],
        "body",
        [helper.make_tensor_value_info("i", TensorProto.INT64, []),
         helper.make_tensor_value_info("c", TensorProto.BOOL, []),
         helper.make_tensor_value_info("v", TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info("c_out", TensorProto.BOOL, []),
         helper.make_tensor_value_info("v_out", TensorProto.FLOAT, None)],
    )
    return table_plus_model(
        text,
        [helper.make_node("Loop", ["trips", "yes", "zero"], ["looped"], body=body)],
        [numpy_helper.from_array(np.array(3, np.int64), "trips"), numpy_helper.from_array(np.array(True), "yes"),
         numpy_helper.from_array(np.array(0.0, np.float32), "zero")],
        "looped",
    )


def shared_rows_model(text: bytes) -> onnx.ModelProto:
    """A bigram predictor plus half the batch-wide mean of its logits."""
    return table_plus_model(
        text,
        [helper.make_node("ReduceMean", ["base"], ["shared"], axes=[0]),
         helper.make_node("Mul", ["shared", "half"], ["mix"])],
        [numpy_helper.from_array(np.array(0.5, np.float32), "half")],
        "mix",
    )


def save(model: onnx.ModelProto, path: Path) -> Path:
    path.write_bytes(model.SerializeToString())
    return path


class FakePlayer:
    """An HTTP server that answers /act with whatever `respond(observation)` returns."""

    def __init__(self, respond: Any) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._send(200, b'{"ready": true}')

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                fake.observations.append(body.get("observation"))
                answer = respond(body.get("observation"))
                if isinstance(answer, bytes):
                    self._send(200, answer)
                else:
                    self._send(200, json.dumps({"action": answer}).encode())

        self.observations: list[Any] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
