"""Loads a submitted ONNX predictor and checks it against the interface.

    tokens    int64   [batch]            previous byte of each stream (256 at the first position)
    state_in  float32 [batch, S]         all zeros at the first position
    logits    float32 [batch, 256]       unnormalised scores for the next byte
    state_out float32 [batch, S]         fed back as state_in at the next position

The batch axis must be dynamic. S is whatever the graph declares, up to MAX_STATE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from codec import ALPHABET, START_TOKEN

MAX_STATE = 262_144
INPUTS = {"tokens", "state_in"}
OUTPUTS = {"logits", "state_out"}
STANDARD_DOMAINS = {"", "ai.onnx"}


class InvalidModel(ValueError):
    """The submission does not satisfy the model interface."""


def _check_graph(graph: onnx.GraphProto) -> None:
    for tensor in graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL or tensor.external_data:
            raise InvalidModel("the model must be a single self-contained file (no external data)")
    for node in graph.node:
        if node.domain not in STANDARD_DOMAINS:
            raise InvalidModel(f"operator domain {node.domain!r} is not supported")
        for attr in node.attribute:
            for tensor in [attr.t, *attr.tensors]:
                if tensor.data_location == onnx.TensorProto.EXTERNAL or tensor.external_data:
                    raise InvalidModel("the model must be a single self-contained file (no external data)")
            for sub in [attr.g, *attr.graphs]:
                _check_graph(sub)


class Predictor:
    def __init__(self, path: Path) -> None:
        try:
            proto = onnx.load(str(path), load_external_data=False)
        except Exception as e:
            raise InvalidModel(f"not a readable ONNX model: {type(e).__name__}") from e
        if proto.functions:
            raise InvalidModel("model-local functions are not supported")
        _check_graph(proto.graph)

        options = ort.SessionOptions()
        # One thread, fixed graph optimisation: decoding must reproduce encoding bit for bit.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        try:
            self._session = ort.InferenceSession(
                proto.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as e:
            raise InvalidModel(f"ONNX Runtime could not load the model: {type(e).__name__}") from e

        inputs = {i.name: i for i in self._session.get_inputs()}
        outputs = {o.name: o for o in self._session.get_outputs()}
        if set(inputs) != INPUTS or set(outputs) != OUTPUTS:
            raise InvalidModel(
                f"expected inputs {sorted(INPUTS)} and outputs {sorted(OUTPUTS)}, "
                f"got {sorted(inputs)} and {sorted(outputs)}"
            )
        if inputs["tokens"].type != "tensor(int64)" or inputs["state_in"].type != "tensor(float)":
            raise InvalidModel("tokens must be int64 and state_in must be float32")
        state_shape = inputs["state_in"].shape
        if len(state_shape) != 2 or not isinstance(state_shape[1], int) or not 1 <= state_shape[1] <= MAX_STATE:
            raise InvalidModel(f"state_in must have shape [batch, S] with a fixed 1 <= S <= {MAX_STATE}")
        self.state_size: int = state_shape[1]

        for batch in (1, 3):
            try:
                logits, state = self.step(np.full(batch, START_TOKEN, dtype=np.int64), self.initial_state(batch))
            except Exception as e:
                raise InvalidModel(f"the model failed to run at batch size {batch}: {type(e).__name__}") from e
            if logits.shape != (batch, ALPHABET) or logits.dtype != np.float32:
                raise InvalidModel(f"logits must be float32 [batch, {ALPHABET}] for any batch size")
            if state.shape != (batch, self.state_size) or state.dtype != np.float32:
                raise InvalidModel("state_out must match state_in for any batch size")

    def initial_state(self, batch: int) -> np.ndarray:
        return np.zeros((batch, self.state_size), dtype=np.float32)

    def step(self, tokens: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, state_out = self._session.run(["logits", "state_out"], {"tokens": tokens, "state_in": state})
        return logits, state_out
