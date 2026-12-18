# TGAI-v1 for MotionChallenge

TGAI Lab, Westlake University

This simulation adapter tracks whole-body motion on the 29-DoF Unitree G1 at 50 Hz. It uses the [released ONNX](https://huggingface.co/LuyingFeng/TGAI-v1/resolve/a478bd401c539bd030dd17b683afdb42a2d229b7/TGAI-v1.onnx) as its only weight source. The adapter is an author-side candidate pending independent review.

## Install

Use Linux x86-64, Python 3.12 and uv. Simulation requires a compatible NVIDIA driver and GPU. The source ZIP includes the pinned Core source. For a Git checkout, initialize the submodule first.

```bash
# Git checkouts only
git submodule update --init --recursive
```

From the adapter directory, run

```bash
uv sync --locked
```

## Evaluate

Set LAFAN and SEED to the respective dataset roots in the original MotionChallenge format. Set OUT to a writable directory outside the checkout. Use a new output path for each run. The first invocation downloads the pinned ONNX and checks its SHA-256 before building the local execution plan.

```bash
uv run --locked python evaluate.py --dataset lafan --data "$LAFAN" \
  --device cuda:0 --output "$OUT/lafan"

uv run --locked python evaluate.py --dataset seed --data "$SEED" \
  --device cuda:0 --slots 4096 --output "$OUT/seed"
```

For a local release file, set WEIGHTS to the absolute path of TGAI-v1.onnx. With dependencies installed, run

```bash
.venv/bin/python evaluate.py --dataset lafan --data "$LAFAN" \
  --weights "$WEIGHTS" --offline --device cuda:0 --output "$OUT/lafan-local"
```

Full SEED scoring can require substantially more GPU memory than policy inference. Check the [Core protocol](MotionChallenge-Core/docs/PROTOCOL.md) before comparing runs. Keep evaluation outputs separate from the adapter. The synthetic checks below do not measure tracking success.

## Validate inference

```bash
uv run --locked python validate.py --weights "$WEIGHTS" --device cpu --slots 4096
uv run --locked python validate.py --weights "$WEIGHTS" --device cuda:0 --slots 4096
```

The test independently packs observations and compares against the original ONNX ReferenceEvaluator across 12 synthetic ticks. It checks reversed joint order, held reference endpoints, selective resets, raw actions, recurrent memory and all five control channels. It also evaluates two single slots per tick. Absolute tolerance is 0.00002 with zero relative tolerance. See the [CPU report](validation/cpu-4096.json) and [CUDA report](validation/cuda-4096.json).

## Implementation

- [Observation contract](validation/observations.md) documents the 1,607 inputs, 128-value recurrent state, preview timing and output conventions.
- [Converter](convert_weights.py) reads the fixed single-instance ONNX and extracts its operations and tensors into the local cache. It accepts only the [pinned release](validation/checkpoint-origin.json).
- [Adapter](tensor_adapter.py) assembles history and reference tensors at the outputs of the ONNX unpacking nodes. It executes the remaining graph in PyTorch and returns joint targets in simulator order. The graph already applies action scale and offset.
- [Provenance](provenance.json) records checkpoint selection and training data overlap. BONES-SEED includes training motions. LAFAN1 was used for model comparison.

No training code, native checkpoints, cached tensors or evaluation trajectories are distributed here.
