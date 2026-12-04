# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pin the conventions that silently destroy this policy's input when they drift.

Every check here is against NVIDIA's own code, not against a value we decided was right. Each one
exists because getting it wrong produced plausible-looking numbers and a robot that fell over:

* joint order -- the ONNX speaks Isaac Lab breadth-first, the constants and clips speak URDF.
* 6D rotations -- their layout is column-after-column; row-major pairs agree only in element 0
  and turn the identity into the same axis twice.

Run: pytest scripts/teleop/fullbody/test_gear_sonic_contract.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from gear_sonic_contract import vendor_dir  # noqa: E402

_VENDOR = vendor_dir()  # GR00T_WBC_DIR, else a checkout beside this repo


def test_quat_to_6d_matches_the_deploy_reference():
    """Pin the DEPLOY layout -- row-wise pairs -- not the data-collection one.

    Their two sources disagree. ``g1_deploy_onnx_ref.cpp`` flattens the first two columns row by
    row; ``utils/data_collection/transforms.py`` flattens them column after column. The shipped
    ONNX wants the deploy one: the other drops the pelvis to 0.17 m and inverts wrist tracking
    (+0.97 -> -0.21) within five seconds. An earlier version of this test pinned transforms.py,
    and would have locked that fall in as the expected behaviour.
    """
    from gear_sonic_clip import quat_to_6d

    rs = np.random.RandomState(7)
    for _ in range(500):
        q = rs.randn(4)
        q /= np.linalg.norm(q)
        if q[0] < 0:
            q = -q
        w, x, y, z = q
        m = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        # exactly the C++ initialiser: {m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]}
        expected = [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[2, 0], m[2, 1]]
        assert np.allclose(quat_to_6d(q), expected, atol=1e-6)


def test_the_two_vendor_6d_layouts_really_do_differ():
    """Guard the trap itself: if these ever agree, the warning above is stale."""
    if not os.path.isdir(_VENDOR):
        pytest.skip("vendor checkout not present")
    sys.path.insert(0, _VENDOR)
    from gear_sonic.utils.data_collection.transforms import quat_to_rot6d

    from gear_sonic_clip import quat_to_6d

    q = np.array([0.9238795, 0.3826834, 0.0, 0.0])       # 45 deg about X
    assert not np.allclose(quat_to_6d(q), quat_to_rot6d(q), atol=1e-3)


def test_6d_identity_is_two_distinct_axes():
    """The degenerate case: the identity must not encode one axis twice."""
    from gear_sonic_clip import quat_to_6d

    six = quat_to_6d(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(six, [1, 0, 0, 1, 0, 0])
    # In the row-wise layout the two COLUMNS are the even and the odd entries, not the halves.
    col0, col1 = six[0::2], six[1::2]
    assert np.allclose(col0, [1, 0, 0]) and np.allclose(col1, [0, 1, 0])
    assert abs(float(np.dot(col0, col1))) < 1e-6, "6D columns must be orthogonal"


def test_joint_order_permutation_is_directional():
    """A round trip cannot catch an INVERTED permutation; check a known landmark instead."""
    from gear_sonic_contract import JOINT_ORDER, to_isaac, to_mujoco

    assert list(to_isaac(JOINT_ORDER)[:3]) == [
        "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint"]
    assert list(to_mujoco(to_isaac(JOINT_ORDER))) == list(JOINT_ORDER)


def probe_encoder_blocks(onnx_path, build):
    """Per mode, how far each encoder block moves the 64-dim token when it alone is perturbed.

    The encoder gathers by mode, so a block it does not read for a mode moves the token by exactly
    nothing. ``build(mode)`` returns a valid encoder input for that mode.
    """
    import onnxruntime as ort
    from gear_sonic_contract import ENCODER_MODES, ENCODER_OFFSETS

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def token(x):
        return sess.run(None, {name: np.asarray(x, np.float32).reshape(1, -1)})[0]

    rs = np.random.RandomState(1)
    out = {}
    for mode in ENCODER_MODES:
        base = np.asarray(build(mode), np.float32).reshape(-1)
        t0 = token(base)
        out[mode] = {}
        for block, (lo, hi) in ENCODER_OFFSETS.items():
            if block == "encoder_index":
                continue
            x = base.copy()
            x[lo:hi] += rs.randn(hi - lo).astype(np.float32)
            out[mode][block] = float(np.abs(token(x) - t0).max())
    return out


def test_encoder_blocks_by_mode_matches_the_onnx():
    """The recorded gather map must still describe the shipped network."""
    onnx = os.path.join(_VENDOR, "gear_sonic_deploy/policy/release/model_encoder.onnx")
    if not os.path.isfile(onnx):
        pytest.skip("encoder onnx not present")
    from gear_sonic_contract import DEFAULT_ANGLES, ENCODER_BLOCKS_BY_MODE
    from gear_sonic_policy import GearSonicPolicy

    i6 = np.array([1, 0, 0, 0, 1, 0], np.float32)
    rs = np.random.RandomState(0)

    def build(mode):
        return GearSonicPolicy.encoder_obs_clip(
            mode=mode,
            smpl_joints_hist=[rs.randn(72).astype(np.float32) for _ in range(10)],
            smpl_orn_hist=[i6] * 10, wrists_hist=[np.zeros(6, np.float32)] * 10,
            motion_q_hist=[np.asarray(DEFAULT_ANGLES, np.float32)] * 10,
            motion_dq_hist=[np.zeros(29, np.float32)] * 10,
            anchor_orn_hist=[i6] * 10, anchor_orn=i6,
            root_z=0.75, root_z_hist=[0.75] * 10,
            lowerbody_q_hist=[np.asarray(DEFAULT_ANGLES[:12], np.float32)] * 10,
            lowerbody_dq_hist=[np.zeros(12, np.float32)] * 10,
            vr_pos=rs.randn(9).astype(np.float32), vr_orn=rs.randn(12).astype(np.float32))

    got = probe_encoder_blocks(onnx, build)
    for mode, expected in ENCODER_BLOCKS_BY_MODE.items():
        live = {b for b, d in got[mode].items() if d > 1e-6}
        assert live == set(expected), f"mode {mode}: encoder now reads {sorted(live)}"
