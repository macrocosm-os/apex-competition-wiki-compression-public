import numpy as np
import onnx
import pytest
from onnx import TensorProto, external_data_helper, helper, numpy_helper

from helpers import _model, bigram_model, save, synthetic_text, table_model
from model import MAX_STATE, InvalidModel, Predictor

TEXT = synthetic_text(20_000, 1)


def test_reference_shape_loads(tmp_path):
    predictor = Predictor(save(bigram_model(TEXT, state=7), tmp_path / "m.onnx"))
    assert predictor.state_size == 7


@pytest.mark.parametrize(
    "content", [b"", b"not an onnx file", b"\x08\x09\x12\x00" * 50], ids=["empty", "text", "garbage"]
)
def test_unreadable_files_are_rejected(tmp_path, content):
    path = tmp_path / "m.onnx"
    path.write_bytes(content)
    with pytest.raises(InvalidModel):
        Predictor(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"inputs": ("bytes", "state_in")},
        {"outputs": ("logits", "state")},
        {"token_type": TensorProto.INT32},
        {"batch": 4},
        {"state": MAX_STATE + 1},
    ],
    ids=["input_name", "output_name", "token_dtype", "fixed_batch", "state_too_large"],
)
def test_wrong_signatures_are_rejected(tmp_path, kwargs):
    table = np.zeros((257, 256))
    if "inputs" in kwargs or "outputs" in kwargs:
        tokens, state_in = kwargs.get("inputs", ("tokens", "state_in"))
        logits, state_out = kwargs.get("outputs", ("logits", "state_out"))
        model = _model(
            [helper.make_node("Gather", ["table", tokens], [logits], axis=0),
             helper.make_node("Identity", [state_in], [state_out])],
            [numpy_helper.from_array(table.astype(np.float32), "table")],
            **kwargs,
        )
    else:
        model = table_model(table, **kwargs)
    with pytest.raises(InvalidModel):
        Predictor(save(model, tmp_path / "m.onnx"))


def test_wrong_alphabet_is_rejected(tmp_path):
    with pytest.raises(InvalidModel):
        Predictor(save(table_model(np.zeros((257, 255))), tmp_path / "m.onnx"))


def test_external_data_is_rejected(tmp_path):
    model = bigram_model(TEXT)
    external_data_helper.convert_model_to_external_data(model, location="weights.bin")
    onnx.save(model, str(tmp_path / "m.onnx"))
    with pytest.raises(InvalidModel):
        Predictor(tmp_path / "m.onnx")


def test_custom_operator_domain_is_rejected(tmp_path):
    model = _model(
        [helper.make_node("Mystery", ["tokens"], ["logits"], domain="com.example"),
         helper.make_node("Identity", ["state_in"], ["state_out"])],
        [],
    )
    model.opset_import.append(helper.make_opsetid("com.example", 1))
    with pytest.raises(InvalidModel):
        Predictor(save(model, tmp_path / "m.onnx"))
