"""SMPL reference source for GEAR-SONIC encoder mode 2 ("smpl").

This is the mode the Pico body/ankle trackers will feed: it takes a 24-joint HUMAN skeleton
rather than a retargeted robot pose, so tracked ankles have somewhere to go. (Mode 1, "teleop",
takes only the head and two hands from VR and pulls the whole lower body from a motion clip --
there is no slot for a tracked foot in it.)

Conventions taken from the training source, not inferred:

* ``smpl_joints_multi_future_local_nonflat`` (720 = 10 frames x 24 joints x 3) is
  ``quat_apply(quat_inv(root_quat), smpl_joints)`` -- each future frame canonicalised by its OWN
  root orientation (`observations.smpl_joints_multi_future_local`). The stored joints are already
  root-relative in translation, so this only rotates them.
* the SMPL root quaternion is built from the first three axis-angle values of the pose and then
  put through two fixed corrections (`commands.smpl_root_quat_w_dif_l_multi_future`):
      root = remove_smpl_base_rot(ytoz_up(angle_axis_to_quat(pose_aa[:3])))
  ``ytoz_up`` is a +90 deg rotation about X applied on the LEFT (SMPL is Y-up; the release config
  sets ``smpl_y_up: true``), and ``remove_smpl_base_rot`` right-multiplies by the conjugate of
  (0.5, 0.5, 0.5, 0.5), SMPL's rest orientation.
* ``smpl_root_ori_b_multi_future`` (60) is the 6D form of ``inv(robot_anchor) * root``, first two
  COLUMNS of the rotation matrix -- the same 6D layout mode 0 uses.
* ``joint_pos_multi_future_wrist_for_smpl`` (60) is NOT SMPL data: it is the reference ROBOT wrist
  joint angles, isaaclab indices 23-28, which the term config names as left/right roll, then
  left/right pitch, then left/right yaw. That is `WRIST_ISAAC_ORDER_IN_MUJOCO`, and it is why this
  mode still needs the paired robot clip.
* SMPL futures are 10 frames at ``smpl_dt_future_ref_frames: 0.02`` -- one control step apart at
  50 Hz, NOT the 5-step stride mode 0 uses.

Note the frames are left in SMPL's own Y-up frame for the joint term while the root quaternion is
converted to Z-up. That mixture is what the training code does; it is reproduced here rather than
tidied, because the model was trained against it.
"""

from __future__ import annotations

import numpy as np

from gear_sonic_clip import quat_inv, quat_mul, quat_to_6d
from gear_sonic_contract import WRIST_ISAAC_ORDER_IN_MUJOCO

SMPL_FRAMES = 10
SMPL_STEP = 1       # smpl_dt_future_ref_frames 0.02 s at 50 Hz
SMPL_JOINTS = 24

# +90 deg about X, applied on the left: maps SMPL's Y-up into the robot's Z-up.
_YTOZ = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], dtype=np.float64)
# conj of SMPL's rest orientation (0.5, 0.5, 0.5, 0.5), right-multiplied.
_BASE_CONJ = np.array([0.5, -0.5, -0.5, -0.5], dtype=np.float64)


def angle_axis_to_quat(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (3,) -> wxyz quaternion."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = float(np.linalg.norm(aa))
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = aa / theta
    s = np.sin(theta / 2.0)
    return np.array([np.cos(theta / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate (...,3) vectors by a single wxyz quaternion."""
    w, x, y, z = q
    m = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return np.asarray(v, dtype=np.float64) @ m.T


class SmplClip:
    """Sample an SMPL clip and build the encoder's mode-2 reference terms."""

    def __init__(self, path: str):
        clip = dict(np.load(path))
        self.pose_aa = np.asarray(clip["pose_aa"], dtype=np.float64)        # (T, 72)
        self.smpl_joints = np.asarray(clip["smpl_joints"], dtype=np.float64)  # (T, 24, 3)
        self.transl = np.asarray(clip["transl"], dtype=np.float64)          # (T, 3), Y-up
        self.fps = int(float(clip["fps"]))
        self.T = len(self.pose_aa)
        # root quaternion per frame, Z-up and rest-orientation removed
        self.root_quat = np.stack([self._root(i) for i in range(self.T)])
        self._delta_heading = None

    def _root(self, i: int) -> np.ndarray:
        q = angle_axis_to_quat(self.pose_aa[i, :3])
        return quat_mul(quat_mul(_YTOZ, q), _BASE_CONJ)

    def _idx(self, frame: int) -> list[int]:
        return [min(frame + k * SMPL_STEP, self.T - 1) for k in range(SMPL_FRAMES)]

    def set_start_heading(self, robot_quat_wxyz: np.ndarray) -> None:
        """Yaw-align the SMPL clip to the robot's spawn heading, as mode 0 does."""
        from gear_sonic_clip import heading_quat

        rq = np.asarray(robot_quat_wxyz, dtype=np.float64)
        self._delta_heading = quat_mul(heading_quat(rq), quat_inv(heading_quat(self.root_quat[0])))

    def terms(self, frame: int, robot_quat_wxyz: np.ndarray, robot_clip=None):
        """Return the three mode-2 reference blocks for this frame.

        ``robot_clip`` is the paired retargeted robot clip, needed only for the wrist term.
        """
        idx = self._idx(frame)
        dh = self._delta_heading
        robot_inv = quat_inv(np.asarray(robot_quat_wxyz, dtype=np.float64))

        def root(i):
            q = self.root_quat[i]
            return quat_mul(dh, q) if dh is not None else q

        joints_hist = [quat_apply(quat_inv(root(i)), self.smpl_joints[i]).reshape(-1) for i in idx]
        orn_hist = [quat_to_6d(quat_mul(robot_inv, root(i))) for i in idx]
        wr = list(WRIST_ISAAC_ORDER_IN_MUJOCO)
        wrists_hist = (None if robot_clip is None
                       else [robot_clip.dof[min(i, robot_clip.T - 1)][wr] for i in idx])
        return joints_hist, orn_hist, wrists_hist
