"""Reference-motion source for GEAR-SONIC encoder mode 0 ("g1" clip imitation).

Feeds the encoder from one of NVIDIA's robot motion clips (`sample_data/robot_filtered/**.pkl`:
`dof` (T,29) in MUJOCO/URDF joint order, `root_rot` (T,4) **xyzw**, `root_trans_offset` (T,3),
`fps`).

Conventions verified in `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/`:
* the 10-frame reference windows look FORWARD: frames `t, t+5, t+10, ... t+45`
  (`target_frame = current_frame + frame_idx * step_size`), clamped at the clip end
* `motion_anchor_orientation` is a 6D rotation = first two COLUMNS of the rotation matrix,
  emitted row-major `[m00,m01, m10,m11, m20,m21]`, and it is RELATIVE:
  `quat_to_6d(inv(robot_heading) * reference_heading)`
* motion joint positions are re-ordered per block: full body -> isaaclab order, lower body ->
  mujoco order, wrists -> isaaclab order (see `gear_sonic_contract`)
"""

from __future__ import annotations

import numpy as np

from gear_sonic_contract import LOWER_BODY_MUJOCO, WRIST_ISAAC_ORDER_IN_MUJOCO, to_isaac

CONTROL_HZ = 50   # policy rate; clips are resampled to this before windowing
STEP = 5          # reference window stride, in CONTROL steps (0.1 s)
FRAMES = 10       # reference window length


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2], dtype=np.float64)


def quat_inv(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def heading_quat(q: np.ndarray) -> np.ndarray:
    """Yaw-only part of a wxyz quaternion (the 'heading')."""
    yaw = np.arctan2(2.0 * (q[0]*q[3] + q[1]*q[2]), 1.0 - 2.0 * (q[2]**2 + q[3]**2))
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


def quat_to_6d(q: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix, flattened ROW-WISE: [R00,R01, R10,R11, R20,R21].

    TWO VENDOR SOURCES DISAGREE HERE, so the choice is not a matter of reading their code:

    * ``gear_sonic_deploy/src/g1/g1_deploy_onnx_ref.cpp`` builds ``motion_anchor_ori_b`` as
      ``{m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]}`` and comments it "flatten ROW-WISE
      ... Python: .as_matrix()[..., :2].reshape(1, -1) flattens row by row".
    * ``gear_sonic/utils/data_collection/transforms.py::quat_to_rot6d`` does
      ``rot_mat[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)``, which is column-after-column.

    The DEPLOY reference is authoritative for the shipped ONNX, and the sim agrees: switching to
    the transforms.py layout drops the pelvis from 0.75 m to 0.17 m within five seconds and takes
    wrist tracking from +0.97 to -0.21. The two layouts share only element 0, so this is not a
    subtle difference -- it is the difference between a rotation and a degenerate one.
    """
    w, x, y, z = q
    m = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
    return np.array([m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[2, 0], m[2, 1]], dtype=np.float32)


class MotionClip:
    """Sample a clip and build encoder-mode-0 observations."""

    def __init__(self, path: str):
        """Accepts a .npz (preferred) or a joblib .pkl.

        The benchmark venv is kept byte-identical to `uv sync` (no joblib), so clips are
        pre-converted to npz with the vendor's own env:
        `.venv_sim/bin/python` + `joblib.load` -> `np.savez_compressed` (see
        `~/gear_sonic_clips/`).
        """
        if path.endswith(".npz"):
            clip = dict(np.load(path))
            clip["fps"] = int(clip["fps"])
        else:
            import joblib
            raw = joblib.load(path)
            clip = next(iter(raw.values())) if len(raw) == 1 and "dof" not in raw else raw
        self.dof = np.asarray(clip["dof"], dtype=np.float32)                 # (T, 29) MUJOCO order
        # THE CLIPS STORE root_rot AS XYZW, not wxyz. Their own loader labels the column slice
        # `# [x, y, z, w]`, and the data settles it: read as wxyz the torso's up-axis averages
        # +0.01 against world Z (lying flat) over a 0.77 m-high walking clip; read as xyzw it
        # averages +0.998 (upright). Reading it wxyz fed the policy a reference torso pitched
        # ~180 deg away all run, so the anchor orientation it was asked to match was nonsense.
        _rr = np.asarray(clip["root_rot"], dtype=np.float64)                 # (T, 4) xyzw
        self.root_rot = _rr[:, [3, 0, 1, 2]]                                 # -> wxyz
        self.root_z = np.asarray(clip["root_trans_offset"], dtype=np.float32)[:, 2]
        self.fps = int(clip.get("fps", 30))
        # Resample to the CONTROL rate (50 Hz). Their pipeline holds motions at 50 Hz
        # (`planner_motion_50hz_`), so a "10 frames, step 5" window means 5 *control steps*
        # (=0.1 s) apart -- not 5 clip frames. Sampling a 30 fps clip directly stretches the
        # reference window by 1.67x and advances the reference at the wrong rate.
        if self.fps != CONTROL_HZ:
            t_src = np.arange(len(self.dof)) / float(self.fps)
            t_dst = np.arange(0.0, t_src[-1], 1.0 / CONTROL_HZ)
            self.dof = np.stack([np.interp(t_dst, t_src, self.dof[:, j])
                                 for j in range(self.dof.shape[1])], axis=1).astype(np.float32)
            self.root_z = np.interp(t_dst, t_src, self.root_z).astype(np.float32)
            rr = np.stack([np.interp(t_dst, t_src, self.root_rot[:, c]) for c in range(4)], axis=1)
            self.root_rot = rr / np.linalg.norm(rr, axis=1, keepdims=True)
            self.fps = CONTROL_HZ
        self.T = len(self.dof)
        # finite-difference joint velocities (clip rate)
        self.dof_vel = np.zeros_like(self.dof)
        self.dof_vel[1:] = (self.dof[1:] - self.dof[:-1]) * self.fps   # rad/s at control rate
        if self.root_rot.shape[1] == 4 and abs(np.linalg.norm(self.root_rot[0]) - 1) > 1e-3:
            self.root_rot /= np.linalg.norm(self.root_rot, axis=1, keepdims=True)

    def _idx(self, frame: int) -> list[int]:
        return [min(frame + k * STEP, self.T - 1) for k in range(FRAMES)]

    def set_start_heading(self, robot_quat_wxyz: np.ndarray) -> None:
        """Yaw-align the clip to where the robot is actually facing. Call once, before stepping.

        NVIDIA's ComputeApplyDeltaHeading does this every run:

            apply_delta_heading = heading(init_base_quat) * inv(heading(ref_root_rot[0]))

        and every reference rotation goes through it. Without it the clip keeps its own absolute
        world heading, so a robot spawned facing any other direction is told to rotate the whole
        body to match -- which on a free base throws it inside a quarter second, exactly what the
        rollout did under both gain sets and from the correct stance.
        """
        rq = np.asarray(robot_quat_wxyz, dtype=np.float64)
        self._delta_heading = quat_mul(heading_quat(rq), quat_inv(heading_quat(self.root_rot[0])))

    def encoder_obs(self, frame: int, robot_quat_wxyz: np.ndarray,
                    smpl_clip=None, smpl_frame: int | None = None,
                    smpl_only: bool = False) -> np.ndarray:
        """Build the 1762-dim encoder input for this clip frame.

        With ``smpl_clip`` given the encoder is put in mode 2 ('smpl') and the human-skeleton
        blocks are filled from it -- the path the Pico body/ankle trackers will take. The g1
        blocks stay filled either way.
        """
        from gear_sonic_policy import GearSonicPolicy

        idx = self._idx(frame)
        # The robot's own quaternion goes in WHOLE as well. The reference only reduces it to a
        # heading in orientation_mode 1 (`..._heading` terms); the shipped config asks for the
        # plain `motion_anchor_ori_b`, which is mode 0, and there left_quat IS base_quat:
        #   if (mode == 1) left = heading(base); else if (mode == 2) left = ref_first_heading;
        #   else            left = base_quat;
        robot_head_inv = quat_inv(np.asarray(robot_quat_wxyz, dtype=np.float64))
        # The TARGET rotation goes in whole. NVIDIA's GatherMotionAnchorOrientationMutiFrame
        # only ever takes the heading of the LEFT quaternion (the robot's, and only in
        # orientation_mode 1); the reference root rotation is used in full in every mode:
        #   base_to_ref = conj(left_quat) * new_ref_root_rot
        # Taking its heading here threw away the target torso's pitch and roll, i.e. told the
        # policy the reference was always perfectly upright, so it commanded large corrections
        # to a lean that was never there.
        _dh = getattr(self, "_delta_heading", None)
        _ref = (lambda i: quat_mul(_dh, self.root_rot[i])) if _dh is not None else (lambda i: self.root_rot[i])
        orn_hist = [quat_to_6d(quat_mul(robot_head_inv, _ref(i))) for i in idx]
        # Joint ORDER differs per encoder block (see gear_sonic_contract): the clip is mujoco-
        # ordered, the full-body motion block is isaaclab-ordered, the lower-body block is
        # re-gathered in mujoco order, and the wrist block is isaaclab-ordered (L/R interleaved
        # roll, pitch, yaw -- NOT the mujoco run of left-wrist-3 then right-wrist-3).
        wr = list(WRIST_ISAAC_ORDER_IN_MUJOCO)
        legs = list(LOWER_BODY_MUJOCO)
        _mode, _sj, _so = "g1", None, None
        if smpl_clip is not None:
            _sj, _so, _sw = smpl_clip.terms(
                frame if smpl_frame is None else smpl_frame, robot_quat_wxyz, robot_clip=self)
            _mode = "smpl"
            if _sw is not None:
                wr_hist = _sw   # the wrist term is smpl-strided when mode 2 drives
        if smpl_only:
            # Control: blank every g1/teleop reference block so ONLY the human skeleton, its root
            # orientation and the wrist term remain. If the robot still walks, mode 2 is genuinely
            # driving; if it collapses, the g1 blocks were doing the work and filling both proves
            # nothing about the SMPL path.
            _z29 = [np.zeros(29, dtype=np.float32) for _ in idx]
            _z12 = [np.zeros(12, dtype=np.float32) for _ in idx]
            _z6 = np.zeros(6, dtype=np.float32)
            return GearSonicPolicy.encoder_obs_clip(
                mode=_mode, smpl_joints_hist=_sj, smpl_orn_hist=_so,
                wrists_hist=_sw, lowerbody_q_hist=_z12, lowerbody_dq_hist=_z12,
                motion_q_hist=_z29, motion_dq_hist=_z29,
                anchor_orn_hist=[_z6 for _ in idx], anchor_orn=_z6,
                root_z=0.0, root_z_hist=[0.0] * len(idx))
        return GearSonicPolicy.encoder_obs_clip(
            mode=_mode, smpl_joints_hist=_sj, smpl_orn_hist=_so,
            wrists_hist=(wr_hist if smpl_clip is not None else [self.dof[i][wr] for i in idx]),
            lowerbody_q_hist=[self.dof[i][legs] for i in idx],
            lowerbody_dq_hist=[self.dof_vel[i][legs] for i in idx],
            motion_q_hist=[to_isaac(self.dof[i]) for i in idx],
            motion_dq_hist=[to_isaac(self.dof_vel[i]) for i in idx],
            anchor_orn_hist=orn_hist,
            anchor_orn=orn_hist[0],
            root_z=float(self.root_z[idx[0]]),
            root_z_hist=[self.root_z[i] for i in idx],
        )

    def frame_at(self, t_seconds: float) -> int:
        return int(min(t_seconds * self.fps, self.T - 1))
