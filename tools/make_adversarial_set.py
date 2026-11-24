"""Writes the adversarial submission set to a directory, one file per case.

    python tools/make_adversarial_set.py /tmp/adversarial --text enwik8

Each file is run through the two-container loop with tools/run_local.sh; every one of them is
expected to score 0. `--text` is only used to fit the cases that need byte statistics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from onnx import external_data_helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import helpers  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--text", type=Path, help="text to fit the statistical cases on (default: generated)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    text = args.text.read_bytes()[:2_000_000] if args.text else helpers.synthetic_text(500_000, 1)

    (args.out / "empty_file.onnx").write_bytes(b"")
    (args.out / "not_onnx.onnx").write_bytes(b"this is not a model\n" * 1000)
    (args.out / "random_bytes.onnx").write_bytes(np.random.default_rng(0).bytes(50_000))
    models = {
        "uniform": helpers.uniform_model(),
        "nan_logits": helpers.nan_model(),
        "infinite_logits": helpers.infinite_model(),
        "random_weights": helpers.random_weights_model(),
        "noisy_bigram": helpers.noisy_model(text),
        "fixed_batch": helpers.table_model(np.zeros((257, 256)), batch=4),
        "wrong_alphabet": helpers.table_model(np.zeros((257, 255))),
        "state_too_large": helpers.table_model(np.zeros((257, 256)), state=262_145),
    }
    for name, model in models.items():
        helpers.save(model, args.out / f"{name}.onnx")
    external = helpers.bigram_model(text)
    external_data_helper.convert_model_to_external_data(external, location="../../etc/passwd")
    helpers.save(external, args.out / "external_data.onnx")
    print(f"wrote {len(list(args.out.glob('*.onnx')))} cases to {args.out}")


if __name__ == "__main__":
    main()
