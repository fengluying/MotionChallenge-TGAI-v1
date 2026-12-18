"""Extract a tensor execution plan from the *published* ONNX, in Core's cache."""

from pathlib import Path
import json

import onnx
from onnx import helper, numpy_helper
import torch
from safetensors.torch import save_file
from motion_challenge.validation import sha256_file


SOURCE = "bed75cdad22546d4f49d9ed16fa9c3eff27f673c0302ac064a7c50625de511d5"
# The pinned graph unpacks obs into these two tensors before normalization.
# The adapter already has both tensors, so it can skip this layout conversion.
INPUTS = {"/Concat_5_output_0": "history", "/Slice_1_output_0": "goal", "z_in": "z_in"}
OPS = {
    "Gemm",
    "LayerNormalization",
    "Concat",
    "Div",
    "Sub",
    "Add",
    "Mul",
    "Erf",
    "Tanh",
    "Sigmoid",
    "Gather",
    "Flatten",
    "Split",
}


def convert(root, runtime, source, output, artifacts, device):
    """MotionChallenge conversion hook for this exact release only."""
    if sha256_file(source) != SOURCE or runtime["weights_sha256"] != SOURCE:
        raise ValueError("TGAI-v1 ONNX digest mismatch")
    model = onnx.load(source, load_external_data=False)
    onnx.checker.check_model(model)
    graph = model.graph
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*graph.input, *graph.output]
    }
    if shapes != {
        "obs": [1, 1607],
        "z_in": [1, 128],
        "action": [1, 29],
        "joint_target": [1, 29],
        "z_out": [1, 128],
    }:
        raise ValueError("Unexpected ONNX interface")

    constants = {v.name: v for v in graph.initializer}
    producers = {name: n for n in graph.node for name in n.output}
    required = set()

    def visit(name):
        if name in required or name in INPUTS:
            return
        required.add(name)
        if name in producers:
            for arg in producers[name].input:
                visit(arg)
        elif name not in constants:
            raise ValueError("Unresolved input " + name)

    for v in graph.output:
        visit(v.name)
    nodes = []
    for node in graph.node:
        if required.isdisjoint(node.output):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        op = node.op_type
        if op == "Constant":
            constants[node.output[0]] = attrs["value"]
            continue
        if op not in OPS or node.domain:
            raise ValueError("Unsupported ONNX operator " + op)
        inputs = [INPUTS.get(name, name) for name in node.input]
        if op in ("Gather", "Split"):
            # Keep indexing values on the host so no per-step GPU sync is needed.
            attrs["index"] = numpy_helper.to_array(constants[inputs.pop()]).tolist()
        if op == "Gemm" and attrs != {"alpha": 1.0, "beta": 1.0, "transB": 1}:
            raise ValueError("Unexpected Gemm transpose or scaling")
        nodes.append([op, inputs, list(node.output), attrs])

    used = {x for _, args, _, _ in nodes for x in args}
    tensors = {
        k: torch.from_numpy(numpy_helper.to_array(v).copy())
        for k, v in constants.items()
        if k in used
    }
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "weights.safetensors"
    save_file(tensors, str(weights))
    plan = {
        "source_sha256": SOURCE,
        "weights_sha256": sha256_file(weights),
        "nodes": nodes,
    }
    (directory / "graph.json").write_text(
        json.dumps(plan, separators=(",", ":")) + "\n"
    )
