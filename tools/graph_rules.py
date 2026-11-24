"""Structural rules for a submitted predictor: operators, fixed shapes and work per byte.

The graph is checked as submitted, then again after ONNX Runtime's basic constant folding with
the number of chunks fixed, which settles shape arithmetic and shape-only `If` branches. Work is
counted on the folded graph in multiply-add equivalents per byte: a matrix multiply-add is 1,
other operators cost the per-element weights below (ONNX Runtime 1.28, one thread, rounded up),
and each operator costs NODE_WEIGHT per step, shared by the chunks.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import shape_inference

MAX_WORK_PER_BYTE = 1_600_000
MAX_NODES = 5_000
MAX_IR_VERSION = 13  # the newest IR that ONNX Runtime 1.28.0 loads
NODE_WEIGHT = 11_000
STANDARD_DOMAINS = {"", "ai.onnx"}

MATMUL = {"MatMul", "MatMulInteger", "QLinearMatMul", "Gemm"}
RECURRENT_GATES = {"RNN": 1, "GRU": 3, "LSTM": 4}
FREE = {"Reshape", "Squeeze", "Unsqueeze", "Flatten", "Identity", "Shape", "Size", "Constant"}
CHEAP, TRANSCENDENTAL = 12, 60
PER_INPUT_ELEMENT = {
    "LayerNormalization": 250, "BatchNormalization": TRANSCENDENTAL, "Softmax": 36, "LogSoftmax": 36,
    **dict.fromkeys(
        ["ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2",
         "ReduceSumSquare", "ReduceLogSumExp", "ArgMax", "ArgMin", "CumSum"], CHEAP),
}
PER_OUTPUT_ELEMENT = {
    **dict.fromkeys(
        ["Exp", "Log", "Pow", "Tanh", "Sigmoid", "Softplus", "Softsign", "Gelu", "Erf", "Elu", "Selu",
         "HardSigmoid", "HardSwish", "Sin", "Cos"], TRANSCENDENTAL),
    **dict.fromkeys(
        ["Add", "Sub", "Mul", "Div", "Sqrt", "Reciprocal", "Abs", "Neg", "Sign", "Floor", "Ceil", "Round",
         "Mod", "Clip", "Max", "Min", "Sum", "Mean", "Relu", "LeakyRelu", "PRelu",
         "Where", "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not", "And", "Or", "Xor",
         "IsNaN", "IsInf", "BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot",
         "Cast", "CastLike", "Concat", "Split", "Slice", "Transpose", "Expand", "Tile", "Pad",
         "ConstantOfShape", "Range", "OneHot", "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"], CHEAP),
}
# Lookups and writes at computed positions: each index is a random access into the first input,
# which counts as far when it holds more than NEAR_TABLE_ELEMENTS with one chunk.
RANDOM_ACCESS = {"Gather", "GatherElements", "ScatterElements", "ScatterND"}
NEAR_READ, FAR_READ, NEAR_TABLE_ELEMENTS, GATHERED_ELEMENT = 250, 5_000, 262_144, 36
ALLOWED_OPS = MATMUL | set(RECURRENT_GATES) | FREE | set(PER_INPUT_ELEMENT) | set(PER_OUTPUT_ELEMENT) | RANDOM_ACCESS


class RuleViolation(ValueError):
    """The graph breaks one of the published model rules."""


@dataclass
class Work:
    per_byte: int
    nodes: int
    by_op: dict[str, int] = field(default_factory=dict)


def _attr(node: onnx.NodeProto, name: str, default=None):
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def _check_ops(graph: onnx.GraphProto, allow_if: bool, used: set[str]) -> None:
    for node in graph.node:
        allowed = node.op_type in ALLOWED_OPS or (allow_if and node.op_type == "If")
        if node.domain not in STANDARD_DOMAINS or not allowed:
            name = node.op_type if node.domain in STANDARD_DOMAINS else f"{node.domain}.{node.op_type}"
            raise RuleViolation(f"operator {name} is not in the allowed set (see the model rules in the README)")
        used.update(node.input)
        for a in node.attribute:
            for sub in [a.g, *a.graphs] if a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) else []:
                _check_ops(sub, allow_if, used)


def check_structure(model: onnx.ModelProto) -> None:
    if model.ir_version > MAX_IR_VERSION:
        raise RuleViolation(
            f"ONNX IR version {model.ir_version} is newer than ONNX Runtime 1.28 loads (at most {MAX_IR_VERSION})"
        )
    if model.functions:
        raise RuleViolation("model-local functions are not supported")
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise RuleViolation("the model must be a single self-contained file (no external data)")
    if len(model.graph.node) > MAX_NODES:
        raise RuleViolation(f"the graph has {len(model.graph.node):,} operators; the limit is {MAX_NODES:,}")
    used: set[str] = set()
    _check_ops(model.graph, allow_if=True, used=used)
    for init in model.graph.initializer:
        if init.name not in used:
            raise RuleViolation(f"weight {init.name!r} is not used by any operator")


def fold(model: onnx.ModelProto, batch: int) -> onnx.ModelProto:
    """The graph as ONNX Runtime's basic optimiser leaves it with `batch` chunks."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    del m.graph.value_info[:]
    for vi in list(m.graph.input) + list(m.graph.output):
        dims = vi.type.tensor_type.shape.dim
        if dims:
            dims[0].Clear()
            dims[0].dim_value = batch
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    with tempfile.TemporaryDirectory() as tmp:
        options.optimized_model_filepath = str(Path(tmp) / "folded.onnx")
        try:
            ort.InferenceSession(m.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as e:
            raise RuleViolation(f"ONNX Runtime could not load the model: {type(e).__name__}") from e
        return onnx.load(options.optimized_model_filepath)


def _shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    """Every tensor's shape; RuleViolation if any is not fully known."""
    try:
        m = shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
    except Exception as e:
        raise RuleViolation(f"tensor shapes could not be worked out: {str(e).splitlines()[0][:200]}") from e
    shapes: dict[str, list[int]] = {t.name: list(t.dims) for t in m.graph.initializer}
    for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        t = vi.type.tensor_type
        if t.HasField("shape") and all(d.HasField("dim_value") for d in t.shape.dim):
            shapes[vi.name] = [d.dim_value for d in t.shape.dim]
    for node in m.graph.node:
        for out in node.output:
            if out and out not in shapes:
                raise RuleViolation(
                    f"the shape of {out!r} ({node.op_type}) is not fixed for a given number of chunks; "
                    "tensor shapes must not depend on the data"
                )
    return shapes


def _node_work(node: onnx.NodeProto, shapes: dict[str, list[int]], one_chunk: dict[str, list[int]]) -> int:
    op = node.op_type
    outs = [math.prod(shapes[o]) for o in node.output if o]
    if op in FREE:
        return 0
    if op in MATMUL:
        a = shapes[node.input[0]]
        k = (a[0] if _attr(node, "transA", 0) else a[1]) if op == "Gemm" else a[-1]
        return outs[0] * k
    if op in RECURRENT_GATES:
        x = shapes[node.input[0]]
        seq, batch = (x[1], x[0]) if _attr(node, "layout", 0) else (x[0], x[1])
        hidden = _attr(node, "hidden_size")
        units = seq * batch * (2 if _attr(node, "direction", b"forward") == b"bidirectional" else 1)
        units *= RECURRENT_GATES[op] * hidden
        return units * (x[2] + hidden) + units * TRANSCENDENTAL
    if op in RANDOM_ACCESS:
        far = math.prod(one_chunk.get(node.input[0], shapes[node.input[0]])) > NEAR_TABLE_ELEMENTS
        per_index = FAR_READ if far else NEAR_READ
        if op == "Gather":
            return math.prod(shapes[node.input[1]]) * per_index + outs[0] * GATHERED_ELEMENT
        if op == "GatherElements":
            return outs[0] * per_index
        return outs[0] * CHEAP + math.prod(shapes[node.input[2]]) * per_index
    if op in PER_INPUT_ELEMENT:
        return math.prod(shapes[node.input[0]]) * PER_INPUT_ELEMENT[op]
    return sum(outs) * PER_OUTPUT_ELEMENT[op]


def _total(
    model: onnx.ModelProto, batch: int, one_chunk: dict[str, list[int]] | None = None
) -> tuple[int, int, dict[str, int], dict[str, list[int]]]:
    folded = fold(model, batch)
    if any(n.op_type == "If" for n in folded.graph.node):
        raise RuleViolation("every If must be decided by tensor shapes alone, not by the data")
    _check_ops(folded.graph, allow_if=False, used=set())
    shapes = _shapes(folded)
    by_op: dict[str, int] = {}
    for node in folded.graph.node:
        by_op[node.op_type] = by_op.get(node.op_type, 0) + _node_work(node, shapes, one_chunk or shapes)
    return sum(by_op.values()), len(folded.graph.node), by_op, shapes


def work(model: onnx.ModelProto, batch: int) -> Work:
    """Work per byte at `batch` chunks. RuleViolation if it does not grow in step with the batch."""
    one, _, _, one_chunk = _total(model, 1)
    two, _, _, _ = _total(model, 2, one_chunk)
    total, nodes, by_op, _ = _total(model, batch, one_chunk)
    if total != one + (batch - 1) * (two - one):
        raise RuleViolation("the model's work must grow in proportion to the number of chunks")
    return Work(per_byte=math.ceil((total + nodes * NODE_WEIGHT) / batch), nodes=nodes, by_op=by_op)


def check(model: onnx.ModelProto, batch: int) -> Work:
    check_structure(model)
    w = work(model, batch)
    if w.per_byte > MAX_WORK_PER_BYTE:
        raise RuleViolation(f"the model needs {w.per_byte:,} operations per byte; the limit is {MAX_WORK_PER_BYTE:,}")
    return w
