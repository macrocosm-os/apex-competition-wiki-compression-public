# Wiki Compression

An [Apex](https://macrocosmos.ai) competition (Bittensor Subnet 1): compress English Wikipedia,
losslessly, with a neural network as the **only** predictor.

The Large Text Compression Benchmark asks how small 1 GB of Wikipedia (`enwik9`) can be made. Its
best entries pair an entropy coder with a predictor that guesses the next symbol; the better the
guess, the fewer bits the coder spends. Most of them mix a network with hand-built models. Here
the hand-built part is taken away: **you submit the predictor, as an ONNX graph, and nothing
else.** The entropy coder is fixed and the same for everyone, so the only way to a smaller file is
a better model of the text.

- **Submission:** one `.onnx` file, at most 32 MB — a next-byte predictor (interface below).
- **Score:** `raw_score` = compression ratio = original bytes / compressed bytes, **higher is
  better**, measured on a real compress → decompress round trip that must restore every byte.
- **Reference model:** `baseline/baseline.onnx`, a one-layer GRU trained for 40 CPU-minutes on
  `enwik8`, scores about **3.1** (2.6 bits per byte) on a stand-in pool built from the first part
  of the dump (see [Running the real thing locally](#running-the-real-thing-locally)) and 3.9 on
  the end of `enwik8`. It is a starting point, not a target.

## How an evaluation works

1. The referee draws 512 chunks of 4096 bytes (2 MiB in total) from its text pool. The draw
   changes every round and is the same for every submission within a round.
2. It sends all 512 chunks to the player in one `compress` call. The player steps your model
   through the 512 chunks side by side — one batched call per byte position — and codes each
   chunk into its own stream.
3. The referee sends the 512 streams back in one `decompress` call. The player runs your model
   again, this time on the bytes it has decoded so far, and returns the text.
4. The referee compresses a random subset of up to 64 of the chunks again, in a different order,
   as a batch of their own, and compares each chunk's code length with the first pass.
5. The score is the total size of the text divided by the total size of the streams.

Every chunk is compressed on its own, starting from the same blank state. Nothing learned in one
chunk is available in another, and nothing carries over from `compress` to `decompress` except the
streams themselves.

### What scores

- **Every chunk must come back byte for byte.** If any chunk does not, the evaluation scores 0.
  Your model therefore has to be deterministic: the same inputs must give the same logits.
- **The streams must be smaller than the text.** If they are not, the evaluation scores 0.
- **Each chunk must be coded the same on its own.** If any chunk's code length in step 4 differs
  from the first pass by more than 0.01%, the evaluation scores 0 (`chunk_dependence`).
- **Each call has a deadline** (`deadline_ms` in the round input, 240 s). A call that is not
  answered in time produces no result and the evaluation scores 0.
- Otherwise the score is the compression ratio. Nothing else enters it — in particular not how
  fast your model ran, as long as it met the deadline.

A new submission takes the lead by beating the current top score by at least 1%.

## The model interface

| Name | Direction | Type | Shape | Meaning |
|------|-----------|------|-------|---------|
| `tokens` | input | int64 | `[batch]` | The previous byte of each stream, 0–255. At the first position of a chunk it is 256. |
| `state_in` | input | float32 | `[batch, S]` | Your model's memory. All zeros at the first position. |
| `logits` | output | float32 | `[batch, 256]` | Unnormalised scores for the next byte. |
| `state_out` | output | float32 | `[batch, S]` | Handed back to you as `state_in` at the next position. |

- The `batch` axis must be dynamic. `S` is fixed by your graph: any value from 1 to 262,144.
- The architecture is yours: recurrent, attention over a window you keep in the state, a
  convolution written as a matrix multiply over that window, a mixture of experts — anything that
  fits the signature and the model rules below. Pack whatever you need to remember into the flat
  state vector and unpack it inside the graph.
- A single self-contained file: model-local functions and external data files are not accepted.
  `torch.onnx.export(..., dynamo=True)` writes the weights to a separate `.data` file unless you
  pass `external_data=False`.
- The player turns each row of logits into a distribution with a softmax, then into integer
  frequencies that sum to 65,536 with at least 1 per byte value. A row that contains a NaN or an
  infinity is coded as if every byte were equally likely.
- A model that does not match the interface is not served and the evaluation scores 0. The
  player's log says what was wrong.

The player runs your model with ONNX Runtime 1.28.0 on **one CPU thread**
(see `player/Dockerfile` for the exact environment). The sandbox has 2 CPUs, 2 GiB of memory, no
GPU and no network.

### Model rules

Rules 1–4 are checked when a submission is uploaded, and again whenever it defends the top spot at
the start of a round: a model that breaks one is rejected with the reason, before it is evaluated.
Rule 5 is checked in every evaluation (step 4 above). `tools/local_eval.py` checks all five and
prints your model's work.

1. **Operators** from the standard ONNX domain, from this set only:
   - matrix multiply: `MatMul`, `Gemm`, `MatMulInteger`, `QLinearMatMul`; recurrent cells: `GRU`,
     `LSTM`, `RNN`
   - lookups and writes: `Gather`, `GatherElements`, `ScatterElements`, `ScatterND`
   - normalisation and softmax: `LayerNormalization`, `BatchNormalization`, `Softmax`, `LogSoftmax`;
     reductions: `Reduce*`, `ArgMax`, `ArgMin`, `CumSum`
   - element-wise maths, activations, comparisons and logic, bitwise ops, `Cast`, `Where`
   - shape and layout: `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`, `Transpose`, `Concat`, `Split`,
     `Slice`, `Expand`, `Tile`, `Pad`, `Shape`, `Size`, `Constant`, `ConstantOfShape`, `Range`,
     `OneHot`, `Identity`
   - quantisation: `QuantizeLinear`, `DequantizeLinear`, `DynamicQuantizeLinear`

   No `Loop` or `Scan`, no random-number operators. `If` is accepted only when tensor shapes alone
   decide it, which is what PyTorch emits for `squeeze()` on a dimension it cannot prove is 1.
   `tools/graph_rules.py` has the exact list.
2. **Fixed shapes.** Once the number of chunks is known, every tensor's shape is fixed; no shape
   may depend on the data.
3. **Work per byte at most 1,600,000**, counted from the graph with the number of chunks fixed:
   1 per matrix multiply-add; per output element, 12 for arithmetic, comparison and layout
   operators and 60 for `Exp`, `Log`, `Pow`, `Tanh`, `Sigmoid`, `Gelu`, `Erf` and the like; per
   input element, 36 for softmax and 250 for `LayerNormalization`; per lookup or write index, 250
   into a tensor of up to 262,144 values and 5,000 into a larger one; and 11,000 per operator per
   step, shared by the chunks. Work must grow in proportion to the number of chunks. The
   reference model needs about 750,000.
4. **Every weight is used** by an operator.
5. **Each chunk is modelled on its own**: a chunk's predictions must not depend on the other chunks
   in the evaluation or on how many there are.

Memory scales with `S`: the player holds `512 × S` float32 values for `state_in` and again for
`state_out`.

## Getting started

```bash
pip install numpy==2.3.4 onnxruntime==1.28.0 onnx==1.23.2 torch

# The public development text: the first 100 MB of enwik9.
curl -LO https://mattmahoney.net/dc/enwik8.zip && unzip enwik8.zip

# Train the reference model (about 40 minutes on a laptop CPU) and export it.
python baseline/train_baseline.py --data enwik8 --minutes 40 --out my_model.onnx

# Score it on text it was not trained on: the last 10 MB of enwik8 ...
python tools/local_eval.py my_model.onnx --text enwik8 --offset 90000000 --chunks 512
# ... or, closer to the evaluation, a stand-in pool (see "Running the real thing locally").
python tools/local_eval.py my_model.onnx --text referee/pool/pool.bin --chunks 512
```

`tools/local_eval.py` uses the same coder and the same model loader as the player image, so the
ratio it prints is the ratio the evaluation would compute on those chunks, and "restored exactly"
tells you whether your model is deterministic enough to round-trip.

### Exporting your own model

Whatever you train, the submission is a **single-step** graph: one byte in, one distribution out,
state passed explicitly. The end of `baseline/train_baseline.py` shows the whole pattern:

```python
class Step(nn.Module):
    def forward(self, tokens, state_in):          # tokens [B] int64, state_in [B, S] float32
        state_out = self.cell(self.embed(tokens), state_in)
        return self.head(state_out), state_out     # logits [B, 256], state_out [B, S]

torch.onnx.export(
    Step(model).eval(),
    (torch.full((2,), 256, dtype=torch.int64), torch.zeros(2, S)),
    "my_model.onnx",
    input_names=["tokens", "state_in"],
    output_names=["logits", "state_out"],
    dynamic_axes={n: {0: "batch"} for n in ("tokens", "state_in", "logits", "state_out")},
    opset_version=17,
    dynamo=False,
)
```

### The evaluation text

The pool is 400 MB of English Wikipedia pages from the dump of 1 November 2026
(`enwiki-20261101-pages-articles.xml.bz2`), in the dump's own XML with the wiki markup inside:
whole `<page>` elements, one after another, cut into 4096-byte chunks. Which pages are in the pool
is chosen with a secret key and is not published. The pool stays the same from round to round;
the 512 chunks drawn from it change every round. You may train on any public text, that dump
included.

The dump holds every page the `pages-articles` file ships, not only articles: redirects,
templates, modules, categories, and file and project pages too. Its pages also carry more XML
than `enwik8` does (`<ns>`, `<redirect />`, `<parentid>`, `<origin>`, `<model>`, `<format>`, a
`<sha1>` element, and `bytes` and `sha1` attributes on `<text>`), so `enwik8` is a convenient
development set but not the format you are scored on.

Chunks are grouped into 64 bands by how compressible a fixed reference model
(`tools/reference.py`) finds them, and every round draws the same number of chunks from every
band. Rounds differ in which text they contain, not in how hard that text is.

## Running the real thing locally

The evaluation is two containers on a private network: the **player** (your model behind the
coder) and the **referee** (the pool, the draw, the check). To run exactly that:

```bash
# A stand-in pool. Any part of a recent dump will do; this is the first part of the 2026-11-01 dump.
curl -LO https://dumps.wikimedia.org/enwiki/20261101/enwiki-20261101-pages-articles1.xml-p1p41242.bz2
python tools/build_pool.py --dump enwiki-20261101-pages-articles1.xml-p1p41242.bz2 \
    --reference-text enwik8 --sample-rate 0.2 --pool-bytes 100000000 --out referee/pool

docker build -f player/Dockerfile  -t wiki-player  .
docker build -f referee/Dockerfile -t wiki-referee .

tools/run_local.sh my_model.onnx fixtures/input.json out
python tools/read_records.py out/history/bands.jsonl
```

`run_local.sh` mounts your model read-only at `/app/submission.onnx`, gives both containers the
spec's 2 CPUs / 2 GiB, puts them on a network with no route out, and prints the result. The
player's log (`out/player.log`) has one line per call with its latency — that is where to look
when a model is too slow.

## What you get back

After a round completes, each submission's evaluation exposes:

- **Result metadata** — compression ratio, bits per byte, how many chunks were restored exactly,
  the ratio per compressibility band, and the status and latency of each call.
- **`history/bands.jsonl`** — one row per compressibility band: how many chunks it held and how
  many were restored exactly, their total size, the total size of your streams for them and the
  total the reference model reaches. `tools/read_records.py` reads it, re-derives the score from it
  and lists the bands where your model is furthest behind the reference.
- **The player log** — one line per call with latency and status, plus the reason if your model
  was not accepted.

## Repository layout

| Path | What it is |
|------|-----------|
| `input.schema.json`, `fixtures/` | Round-input schema and fixtures (`input.json` is a full round, `input.smoke.json` a 64-chunk one). |
| `player/` | The player image: `codec.py` (the fixed entropy coder), `model.py` (loads and checks a submission), `launch.py` (the server). |
| `referee/` | The referee image: `pool.py` (the draw), `scoring.py` (the score), `referee.py` (the loop and the records). |
| `baseline/` | The reference model and the script that trains and exports it. |
| `tools/` | `local_eval.py`, `graph_rules.py` (the model rules and the work count), `run_local.sh`, `read_records.py`, `build_pool.py`, `reference.py`. |
| `tests/` | Unit tests and an in-process run of the whole loop. `pytest tests -q`. |
| `player/gym_v1/`, `referee/gym_v1/` | Vendored copy of the toolkit's `gym_v1` package. Do not hand-edit. |
| `spec.yaml` | The competition spec the platform registers: resources, submission contract, images, signing identity. |
| `.github/workflows/` | `ci.yml` (spec preflight, tests, a two-container run on a synthetic pool) and `release.yml` (pool, images, signatures). |

Built with the [apex-competitions-builder](https://github.com/macrocosm-os/apex-competitions-builder)
toolkit, from the [hello-world](https://github.com/macrocosm-os/apex-competition-hello-world)
template.
