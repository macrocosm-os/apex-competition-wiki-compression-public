"""Trains the reference predictor (a byte-level GRU) and exports it to the submission interface.

    pip install torch onnx numpy
    python baseline/train_baseline.py --data enwik8 --out baseline/baseline.onnx

This is a starting point, not a strong model: one recurrent layer, a few minutes of CPU training.
The export at the bottom is the part worth copying — it shows how to wrap any stateful network as
the single-step graph (tokens, state_in) -> (logits, state_out) the competition expects.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch import nn

VOCAB = 257  # 256 byte values + the start-of-chunk token (256)


class ByteGRU(nn.Module):
    def __init__(self, embed: int, hidden: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, embed)
        self.gru = nn.GRU(embed, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 256)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.embed(tokens))
        return self.head(out)


class Step(nn.Module):
    """One position of ByteGRU, with the recurrent state passed in and out explicitly."""

    def __init__(self, model: ByteGRU) -> None:
        super().__init__()
        self.embed, self.head = model.embed, model.head
        self.cell = nn.GRUCell(model.gru.input_size, model.gru.hidden_size)
        self.cell.weight_ih, self.cell.weight_hh = model.gru.weight_ih_l0, model.gru.weight_hh_l0
        self.cell.bias_ih, self.cell.bias_hh = model.gru.bias_ih_l0, model.gru.bias_hh_l0

    def forward(self, tokens: torch.Tensor, state_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state_out = self.cell(self.embed(tokens), state_in)
        return self.head(state_out), state_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="training text, e.g. enwik8")
    parser.add_argument("--train-bytes", type=int, default=90_000_000, help="train on this prefix of --data")
    parser.add_argument("--out", default="baseline/baseline.onnx")
    parser.add_argument("--embed", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = np.fromfile(args.data, dtype=np.uint8)[: args.train_bytes]
    model = ByteGRU(args.embed, args.hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    budget_s = args.minutes * 60
    started, step = time.monotonic(), 0
    while (elapsed := time.monotonic() - started) < budget_s:
        # Every sequence starts cold behind a start token, as every evaluation chunk does.
        offsets = rng.integers(0, len(data) - args.seq, size=args.batch)
        target = torch.from_numpy(np.stack([data[o : o + args.seq] for o in offsets]).astype(np.int64))
        tokens = torch.cat([torch.full((args.batch, 1), 256), target[:, :-1]], dim=1)
        for group in optimiser.param_groups:
            group["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * elapsed / budget_s))
        loss = nn.functional.cross_entropy(model(tokens).reshape(-1, 256), target.reshape(-1))
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        step += 1
        if step % 100 == 0:
            print(f"[train_baseline] step {step} {elapsed:6.0f}s {loss.item() / np.log(2):.3f} bits/byte", flush=True)

    step_model = Step(model).eval()
    torch.onnx.export(
        step_model,
        (torch.full((2,), 256, dtype=torch.int64), torch.zeros(2, args.hidden)),
        args.out,
        input_names=["tokens", "state_in"],
        output_names=["logits", "state_out"],
        dynamic_axes={name: {0: "batch"} for name in ("tokens", "state_in", "logits", "state_out")},
        opset_version=17,
        dynamo=False,
    )
    print(f"[train_baseline] wrote {args.out} after {step} steps")


if __name__ == "__main__":
    main()
