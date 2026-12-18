"""Check synthetic rollouts against the public ONNX and independent SciPy geometry."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch
from scipy.spatial.transform import Rotation

from motion_challenge.sdk import DeployableStateBatch, MotionReferenceBatch
from motion_challenge.validation import sha256_file
from convert_weights import convert
from tensor_adapter import TGAIAdapter

ROOT = Path(__file__).resolve().parent
TOL = 2e-5


class Capture(TGAIAdapter):
    def _observe(self, state, ref):
        self.goal = super()._observe(state, ref)
        return self.goal


def heading(q):
    return Rotation.from_quat(q).as_euler("ZYX")[:, 0]


@torch.inference_mode()
def run(args, out):
    runtime = json.loads((ROOT / "runtime.mjwarp.json").read_text())
    cfg = json.loads((ROOT / "policy.json").read_text())
    device = args.device
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n = args.slots
    rng = np.random.default_rng(42)
    convert(ROOT, runtime, args.weights, out, {}, device)
    evidence = {
        "reference": "Original ONNX ReferenceEvaluator, entire batch and two individual slots per tick",
        "onnx": onnx.__version__,
        "torch": str(torch.__version__),
        "device": device,
        "slots": n,
        "ticks": 12,
        "fixture": "synthetic random states, reversed joint order, held endpoints, selective resets",
        "seed": 42,
        "atol": TOL,
        "rtol": 0,
        "weights_sha256": sha256_file(args.weights),
        "converted_sha256": sha256_file(out / "weights.safetensors"),
        "files": {
            p: sha256_file(ROOT / p)
            for p in (
                "policy.json",
                "tensor_adapter.py",
                "convert_weights.py",
                "validate.py",
            )
        },
    }
    oracle = ReferenceEvaluator(str(args.weights))

    def t(x):
        return torch.as_tensor(x, device=device)

    errors = {}

    def check(key, a, b):
        torch.testing.assert_close(
            a, b, atol=TOL, rtol=0, check_dtype=False, msg=lambda msg: key + " " + msg
        )
        errors[key] = max(errors.get(key, 0.0), (a - b).abs().max().item())

    names = tuple(reversed(cfg["policy_joint_names"]))
    adapter = Capture(ROOT, runtime, names, n, device, out)
    memory = torch.zeros((n, 128), device=device)
    last = torch.zeros((n, 29), device=device)
    align = np.zeros(n)
    history = torch.zeros((n, 10, 93), device=device)
    for i in range(12):
        fresh = np.full(n, i == 0)
        if i in (3, 8):
            fresh[i % 2 :: 3] = True
        if fresh.any():
            idx = t(np.flatnonzero(fresh))
            adapter.reset(idx)
            memory[idx] = 0
            last[idx] = 0
            check("reset_action", adapter.last, last)
            check("reset_memory", adapter.mem, memory)
        q, dq = rng.normal(size=(2, n, 29))
        ori = Rotation.random(n, random_state=rng)
        w = rng.normal(size=(n, 3))
        req = np.broadcast_to(
            np.array(runtime["reference_offsets_s"]) + i * 0.02, (n, 10)
        ).copy()
        src = np.minimum(req, np.linspace(0.01, 2.3, n)[:, None])
        rq, rv = rng.normal(size=(2, n, 10, 29))
        rp = rng.normal(size=(n, 10, 3))
        ref = Rotation.random(n * 10, random_state=rng).as_quat().reshape(n, 10, 4)
        state = DeployableStateBatch(
            names, t(req[:, 0]), t(q), t(dq), t(ori.as_quat()), t(w)
        )
        packet = MotionReferenceBatch(
            t(req), t(src), t(rq), t(rp), t(ref), t(rv), None, None
        )
        output = adapter.act(state, packet)

        # Independent SciPy geometry in policy order. Feed both paths the action
        # that was actually issued. The reference GRU rolls its own state.
        frame = np.column_stack(
            (
                ori.inv().apply([0, 0, -1]),
                ori.inv().apply(w),
                q[:, ::-1] - cfg["default_joint_pos"],
                dq[:, ::-1],
            )
        )
        frame = torch.cat((t(frame).float(), last), dim=1)
        history = torch.cat((history[:, 1:], frame[:, None]), dim=1)
        history[t(fresh)] = frame[t(fresh), None].expand(-1, 10, -1)
        yaw = heading(ori.as_quat()) - heading(ref[:, 0])
        align[fresh] = yaw[fresh]
        base = (ori.inv() * Rotation.from_euler("Z", align[:, None])).as_matrix()
        mats = Rotation.from_quat(ref.reshape(-1, 4)).as_matrix().reshape(n, 10, 3, 3)
        rot6 = (base[:, None] @ mats)[:, :, :, :2]
        path = (rp[:, 1:] - rp[:, :1]) @ mats[:, 0]
        held = np.diff(src, axis=1) <= 1e-8
        held = np.column_stack((held, held[:, -1] | (req[:, -1] > src[:, -1] + 1e-8)))
        command = np.concatenate(
            (rq[:, :, ::-1], np.where(held[:, :, None], 0.0, rv[:, :, ::-1])), axis=2
        )
        goal = t(
            np.column_stack(
                (
                    command.reshape(n, -1),
                    rot6.reshape(n, -1),
                    path.reshape(n, -1),
                    rp[:, :, 2],
                )
            )
        ).float()
        check("history", adapter.history, history)
        check("goal", adapter.goal, goal)
        # Exported ONNX expects the 5 complete history terms, not 10 complete frames.
        terms = [x.flatten(1) for x in history.split([3, 3, 29, 29, 29], dim=2)]
        obs = torch.cat([*terms, goal], dim=1).cpu().numpy()
        mem = memory.cpu().numpy()
        result = oracle.run(None, {"obs": obs, "z_in": mem})
        action, target, new_memory = [t(x) for x in result]
        for j in (0, 1):
            one = oracle.run(None, {"obs": obs[j : j + 1], "z_in": mem[j : j + 1]})
            for key, actual, expected in zip(
                ("action", "target", "memory"),
                (adapter.last, output[:, 0].flip(1), adapter.mem),
                one,
                strict=True,
            ):
                check("single_" + key, actual[j : j + 1], t(expected))
        check("action", adapter.last, action)
        check("memory", adapter.mem, new_memory)
        check("target", output[:, 0].flip(1), target)
        control = torch.zeros(n, 5, 29, device=device)
        control[:, 0] = target
        control[:, 2] = t(cfg["joint_kp"])
        control[:, 3] = t(cfg["joint_kd"])
        check("control", output, control.flip(-1))

        memory = new_memory
        last = adapter.last.clone()
    evidence["max_abs_error"] = errors
    evidence["passed"] = True
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--slots", type=int, default=4096)
    args = parser.parse_args()
    if args.slots < 3:
        parser.error("At least 3 slots are needed for partial reset tests")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(args, Path(tmp)), indent=2))
