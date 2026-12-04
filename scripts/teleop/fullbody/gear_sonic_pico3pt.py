# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pico body tracking -> GEAR-SONIC encoder mode 1 ("teleop"), the vendor's proven path.

This is a port of NVIDIA's own
``gear_sonic/scripts/pico_manager_thread_server.py::_process_3pt_pose``, not a reimplementation.
That server is what their working MuJoCo Pico teleop runs, and it extracts exactly THREE
keypoints -- left wrist, right wrist and neck -- expressed relative to the pelvis.

WHY THIS INSTEAD OF THE SKELETON PATH. Encoder mode 2 takes a 24-joint SMPL skeleton, and it
looked like the obvious fit because Pico streams 24 joints with matching names. But the vendor
does not drive mode 2 from Pico: their SMPL parameters come from a camera-based estimator, and
their Pico path is mode 1, where the LOWER BODY comes from the planner and the operator supplies
three upper-body points. Driving mode 2 from Pico positions means the operator's own proportions
and stance flow straight into the reference, which is what made a locked-knee standing pose
destabilise the robot while a walking clip did not.

THE CONSEQUENCE, stated plainly: in this mode the operator does NOT control the legs. Leg motion
comes from the planner. Mirroring your own stepping is not what this path does.

CONVENTIONS, all taken from their code rather than inferred:

* Unity -> robot is ``Q = [[-1,0,0],[0,0,1],[0,1,0]]``, i.e. Unity [x,y,z] -> robot [-x,z,y],
  with Unity X-right/Y-up/Z-forward and robot X-forward/Y-left/Z-up. Rotations conjugate,
  ``Q R Q^T``; they do NOT transform like positions.
* their keypoint indices are 0 root, 22 left wrist, 23 right wrist, 12 neck. Note 22/23 rather
  than SMPL's usual 20/21 -- they take the joint where a controller actually sits. Neck (12) is
  used instead of head (15) because it is more stable under body tracking.
* each keypoint carries a fixed rotation OFFSET, post-multiplied, to align the joint frames.
* positions and orientations are then made relative to the root.
"""

from __future__ import annotations

import numpy as np

# Unity (Y-up, X-right, Z-forward) -> robot (X-forward, Y-left, Z-up); vendor verbatim.
Q_UNITY_TO_ROBOT = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0],
                             [0.0, 1.0, 0.0]])

# Vendor keypoint order: root, left wrist, right wrist, neck.
KP_JOINTS = (0, 22, 23, 12)


def _rot_x(d):
    r = np.radians(d)
    return np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])


def _rot_z(d):
    r = np.radians(d)
    return np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])


# scipy "xyz" is EXTRINSIC: R = Rz(c) @ Ry(b) @ Rx(a). Their four offsets, in order.
OFFSETS = (
    _rot_z(-90),                 # root:        yaw -90 about fixed Z
    _rot_x(90),                  # left wrist:  roll +90 about fixed X
    _rot_z(180) @ _rot_x(-90),   # right wrist: roll -90 about X, then yaw 180 about Z
    _rot_z(-90),                 # neck:        yaw -90 about fixed Z
)


def quat_to_mat(q):
    """wxyz quaternion -> rotation matrix."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    """Rotation matrix -> wxyz quaternion."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def three_point_from_pico(pos_unity, quat_unity):
    """Their ``_process_3pt_pose``, ported.

    Args:
        pos_unity:  (24,3) joint positions as Pico reports them (Unity frame).
        quat_unity: (24,4) joint orientations, wxyz.

    Returns:
        (pos, quat) for left wrist, right wrist, neck -- each relative to the root,
        positions (3,3) and orientations (3,4) wxyz.
    """
    pos_unity = np.asarray(pos_unity, dtype=float)
    quat_unity = np.asarray(quat_unity, dtype=float)

    kp_pos = np.zeros((4, 3))
    kp_rot = [None] * 4
    for rel_i, j in enumerate(KP_JOINTS):
        # position: Q @ p ; rotation: Q R Q^T  (a rotation does not transform like a point)
        kp_pos[rel_i] = Q_UNITY_TO_ROBOT @ pos_unity[j]
        R = Q_UNITY_TO_ROBOT @ quat_to_mat(quat_unity[j]) @ Q_UNITY_TO_ROBOT.T
        kp_rot[rel_i] = R @ OFFSETS[rel_i]          # post-multiply, as they do

    root_p, root_R = kp_pos[0].copy(), kp_rot[0].copy()
    out_p = np.zeros((3, 3))
    out_q = np.zeros((3, 4))
    for i in range(1, 4):
        out_p[i - 1] = root_R.T @ (kp_pos[i] - root_p)
        out_q[i - 1] = mat_to_quat(root_R.T @ kp_rot[i])
    return out_p, out_q


class Pico3PointSource:
    """Live three-point reference for encoder mode 1.

    The lower body is NOT supplied here -- in this mode it comes from the planner, which is the
    whole point of using it: the operator's own stance never reaches the policy's legs.
    """

    def __init__(self):
        self.last = None          # (positions (3,3), quats (3,4)) relative to root
        self.root_quat = None     # robot-frame root orientation, wxyz

    def update(self, pos_unity, quat_unity) -> bool:
        try:
            p, q = three_point_from_pico(pos_unity, quat_unity)
        except Exception:
            return False
        self.last = (p, q)
        R = Q_UNITY_TO_ROBOT @ quat_to_mat(np.asarray(quat_unity)[0]) @ Q_UNITY_TO_ROBOT.T
        self.root_quat = mat_to_quat(R @ OFFSETS[0])
        return True

    def terms(self):
        """The two VR blocks: 9 positions and 12 orientations, in their keypoint order."""
        if self.last is None:
            return None, None
        p, q = self.last
        return p.reshape(-1).astype(np.float32), q.reshape(-1).astype(np.float32)
