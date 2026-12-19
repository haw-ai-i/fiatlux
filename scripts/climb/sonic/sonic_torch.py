"""GEAR-SONIC's released decoder (model_decoder.onnx) as a PyTorch module, so it can be fine-tuned.

The ONNX graph is a plain MLP: the 994-number observation (64 token + 10-frame histories, see
fiatlux_task.groot.SonicDecoder) -> 2048 -> 2048 -> 1024 -> 1024 -> 512 -> 512 -> 29, SiLU (x * sigmoid(x))
between layers. The Slice/Unsqueeze/Concat at its input split the token from the history and put them back
together unchanged, and the Slice/Squeeze at its output only drop the added axis, so the module is just the MLP.
Weights are copied from the ONNX initialisers (MatMul weights are [in, out]; Linear stores [out, in]).

    python scripts/climb/sonic/sonic_torch.py --check      # compare against onnxruntime
"""

from __future__ import annotations

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering", "lib"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse

import numpy as np
import torch
from sonic_release import release_file  # noqa: E402
from torch import nn

WIDTHS = (994, 2048, 2048, 1024, 1024, 512, 512, 29)


class SonicDecoderNet(nn.Module):
    """``extra`` > 0 widens the input with numbers appended AFTER SONIC's 994 (e.g. where the ladder is)."""

    def __init__(self, extra: int = 0):
        super().__init__()
        self.extra = extra
        layers = []
        for i in range(len(WIDTHS) - 1):
            layers.append(nn.Linear(WIDTHS[i] + (extra if i == 0 else 0), WIDTHS[i + 1]))
            if i < len(WIDTHS) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def from_onnx(path: str | None = None, extra: int = 0) -> SonicDecoderNet:
    """The released decoder (``path``, default: ``sonic_release.release_file``); with ``extra`` the added input columns start at ZERO weight, so the widened model
    computes exactly what SONIC does until fine-tuning teaches it to use them."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(path or release_file("model_decoder.onnx")).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    mats = [n.input[1] for n in g.node if n.op_type == "MatMul"]  # in graph order
    biases = [f"module.decoders.g1_dyn.module.{2 * k}.bias" for k in range(len(mats))]
    m = SonicDecoderNet(extra)
    lin = [x for x in m.net if isinstance(x, nn.Linear)]
    assert len(lin) == len(mats)
    with torch.no_grad():
        for layer, w, b in zip(lin, mats, biases):
            W, B = init[w], init[b]
            assert W.shape == (layer.in_features - (extra if layer is lin[0] else 0), layer.out_features), (w, W.shape)
            layer.weight.zero_()
            layer.weight[:, : W.shape[0]].copy_(torch.as_tensor(W.T))
            layer.bias.copy_(torch.as_tensor(B))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None, help="default: the released decoder (sonic_release.py)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    a.onnx = a.onnx or release_file("model_decoder.onnx")
    import onnxruntime as ort

    m = from_onnx(a.onnx).eval()
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for scale in (0.1, 1.0, 3.0):
        for _ in range(50):
            x = (rng.standard_normal((1, 994)) * scale).astype(np.float32)
            y_ref = s.run(None, {s.get_inputs()[0].name: x})[0]
            with torch.no_grad():
                y = m(torch.as_tensor(x)).numpy()
            worst = max(worst, float(np.abs(y - y_ref).max()))
    print(
        f"[SONIC-TORCH] {sum(p.numel() for p in m.parameters()):,} parameters; worst |torch - onnx| over 150 inputs: {worst:.2e}"
    )


ORACLE_N = 12  # width of oracle_features


def oracle_features(root_pos, root_quat, root_lin_vel, joint_pos, joint_names, ladder_pos, ladder_quat):
    """[N, 12] PRIVILEGED inputs for the HIDDEN-INFORMATION TEST only (simulator state; not deployable as is): the
    quantities the climb expert acts on that SONIC's own inputs cannot see. Root linear velocity in the body frame (3),
    pelvis height (1), both ankle_roll_link heights (2), both ankles in the LADDER's frame (2 x 3: where each foot is
    relative to the treads). Arrays are numpy, world frame, wxyz quaternions; joint_pos [N, J] in joint_names order.
    The SAME function builds the training rows (sonic_ft_data.py --oracle) and the runtime input (record_climb.py)."""
    import numpy as _np
    from g1_arm_fk import fk_all, qconj, qrot

    b = fk_all(root_pos, root_quat, joint_pos, list(joint_names))
    al, ar = b["left_ankle_roll_link"][0], b["right_ankle_roll_link"][0]
    v_b = qrot(qconj(root_quat), root_lin_vel)
    lc = qconj(ladder_quat)
    return _np.concatenate(
        [v_b, root_pos[:, 2:3], al[:, 2:3], ar[:, 2:3], qrot(lc, al - ladder_pos), qrot(lc, ar - ladder_pos)], 1
    )


def oracle_from_scene(base):
    """oracle_features for env 0 of a running Isaac Lab env (robot + ladder in the scene) -> [1, 12]."""
    r, lad = base.scene["robot"].data, base.scene["ladder"].data
    f = lambda v: v[0:1].detach().cpu().double().numpy()  # noqa: E731
    return oracle_features(
        f(r.root_pos_w),
        f(r.root_quat_w),
        f(r.root_lin_vel_w),
        f(r.joint_pos),
        base.scene["robot"].joint_names,
        f(lad.root_pos_w),
        f(lad.root_quat_w),
    )


def ladder_features(root_pos, root_quat, ladder_pos, ladder_quat):
    """[N, 5]: the ladder's root in the robot's heading frame (forward, left, up; m) and sin/cos of its yaw relative
    to the robot. Arrays are numpy, world frame, wxyz quaternions."""
    import numpy as _np

    def yaw(q):
        return _np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    y = yaw(root_quat)
    c, s_ = _np.cos(y), _np.sin(y)
    d = ladder_pos - root_pos
    ry = yaw(ladder_quat) - y
    return _np.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], d[:, 2], _np.sin(ry), _np.cos(ry)], 1)
