"""TGAI-v1 batched MotionChallenge policy. Only the release ONNX is required."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from motion_challenge.validation import sha256_file
from motion_challenge.simulation.tensor_math import (
    conjugate,
    matrix,
    multiply,
    normalize,
    rotate,
)


class BatchGraph:
    """Execute the pinned graph's tensor operations without per-slot loops."""

    def __init__(self, directory, device, runtime):
        directory = Path(directory)
        for name, digest in runtime["tensor_converted_sha256"].items():
            if sha256_file(directory / name) != digest:
                raise ValueError("Converted artifact changed: " + name)
        plan = json.loads((directory / "graph.json").read_text())
        if plan["source_sha256"] != runtime["weights_sha256"]:
            raise ValueError("Unexpected ONNX source")
        self.nodes = plan["nodes"]
        self.params = load_file(
            str(directory / "weights.safetensors"), device=str(device)
        )

    def __call__(self, history, goal, z_in):
        values = dict(self.params, history=history, goal=goal, z_in=z_in)
        for op, inputs, outputs, attr in self.nodes:
            xs = [values[name] for name in inputs]
            x = xs[0]
            if op == "Gemm":
                # Match ONNX ReferenceEvaluator: matrix product before bias addition.
                y = (x @ xs[1].T) + xs[2]
            elif op == "LayerNormalization":
                y = F.layer_norm(
                    x, x.shape[attr["axis"] :], xs[1], xs[2], attr["epsilon"]
                )
            elif op == "Gather":
                y = x.select(attr["axis"], attr["index"])
            elif op == "Split":
                values.update(
                    zip(outputs, x.split(attr["index"], attr["axis"]), strict=True)
                )
                continue
            elif op == "Concat":
                y = torch.cat(xs, dim=attr["axis"])
            elif op == "Flatten":
                y = x.flatten(attr["axis"])
            elif op == "Add":
                y = x + xs[1]
            elif op == "Sub":
                y = x - xs[1]
            elif op == "Mul":
                y = x * xs[1]
            elif op == "Div":
                y = x / xs[1]
            elif op == "Tanh":
                y = x.tanh()
            elif op == "Sigmoid":
                y = x.sigmoid()
            elif op == "Erf":
                y = x.erf()
            else:
                raise ValueError("Unknown operation " + op)
            values[outputs[0]] = y
        return values["action"], values["joint_target"], values["z_out"]


def heading(q):
    rotation = matrix(q)
    half = 0.5 * torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    zero = torch.zeros_like(half)
    return torch.stack([zero, zero, half.sin(), half.cos()], dim=-1)


class TGAIAdapter:
    def __init__(self, root, runtime, joint_names, slots, device, converted_weights):
        config = Path(root) / runtime["inference_config"]
        if sha256_file(config) != runtime["inference_config_sha256"]:
            raise ValueError("Policy configuration changed")
        cfg = json.loads(config.read_text())
        names = cfg["policy_joint_names"]
        if len(joint_names) != 29 or set(names) != set(joint_names):
            raise ValueError("Expected the 29 G1 policy joints exactly once")
        self.order = torch.tensor([joint_names.index(n) for n in names], device=device)
        self.inverse = self.order.argsort()
        self.net = BatchGraph(converted_weights, device, runtime)
        self.default = self.net.params["action_offset"].double().reshape(29)
        self.kp = torch.tensor(cfg["joint_kp"], device=device, dtype=torch.float32)[
            self.inverse
        ]
        self.kd = torch.tensor(cfg["joint_kd"], device=device, dtype=torch.float32)[
            self.inverse
        ]
        self.down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64, device=device)
        self.history = torch.zeros(slots, 10, 93, device=device, dtype=torch.float32)
        self.last = torch.zeros(slots, 29, device=device, dtype=torch.float32)
        self.mem = torch.zeros(slots, 128, device=device, dtype=torch.float32)
        self.align = torch.zeros(slots, 4, dtype=torch.float64, device=device)
        self.fresh = torch.ones(slots, dtype=torch.bool, device=device)

    def reset(self, slots):
        # Only selected worlds need to rebuild their orientation and history.
        self.last[slots] = 0
        self.mem[slots] = 0
        self.fresh[slots] = True

    def _observe(self, state, ref):
        if ref.joint_position_rad.shape[1] != 10:
            raise ValueError("Expected ten reference times")
        actual = normalize(state.root_orientation_xyzw.double())
        inv = conjugate(actual)
        omega = rotate(inv, state.root_angular_velocity_world_rad_s.double())
        q = state.joint_position_rad.index_select(-1, self.order).double()
        dq = state.joint_velocity_rad_s.index_select(-1, self.order)
        frame = torch.cat(
            [
                rotate(inv, self.down.expand_as(omega)).float(),
                omega.float(),
                (q - self.default).float(),
                dq.float(),
                self.last,
            ],
            dim=1,
        )
        rot = normalize(ref.root_orientation_xyzw.double())
        initial = multiply(heading(actual), conjugate(heading(rot[:, 0])))
        self.align.copy_(torch.where(self.fresh[:, None], initial, self.align))
        shifted = torch.cat([self.history[:, 1:], frame[:, None]], dim=1)
        self.history.copy_(
            torch.where(self.fresh[:, None, None], frame[:, None], shifted)
        )
        self.fresh.zero_()

        positions = ref.joint_position_rad.index_select(-1, self.order).float()
        velocity = ref.joint_velocity_rad_s.index_select(-1, self.order).float()
        # At a clamped endpoint the reference is stationary.
        times = ref.source_time_s
        repeated = times[:, :-1] >= times[:, 1:] - 1e-8
        final = repeated[:, -1] | (ref.requested_time_s[:, -1] > times[:, -1] + 1e-8)
        held = torch.cat([repeated, final[:, None]], dim=1)
        command = torch.cat(
            [positions, velocity.masked_fill(held[..., None], 0.0)], dim=-1
        )
        relative = multiply(multiply(inv, self.align)[:, None], rot)
        columns = matrix(relative)[..., :, :2].float()
        # Only the reference supplies root translation, never the actual state.
        path = ref.root_position_world_m.double()
        delta = path[:, 1:] - path[:, :1]
        local = rotate(conjugate(rot[:, :1]).expand(-1, 9, -1), delta).float()
        return torch.cat(
            [
                command.flatten(1),
                columns.flatten(1),
                local.flatten(1),
                path[:, :, 2].float(),
            ],
            dim=1,
        )

    @torch.inference_mode()
    def act(self, state, reference):
        goal = self._observe(state, reference)
        raw, target, memory = self.net(self.history, goal, self.mem)
        self.last.copy_(raw)
        self.mem.copy_(memory)
        target = target.index_select(1, self.inverse)
        zero = torch.zeros_like(target)
        return torch.stack(
            (target, zero, self.kp.expand_as(target), self.kd.expand_as(target), zero),
            dim=1,
        )
