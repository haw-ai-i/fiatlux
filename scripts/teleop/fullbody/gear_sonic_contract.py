"""GEAR-SONIC policy I/O contract, verified against the released ONNX models.

Source of truth (checked 2026-08-24, GR00T-WholeBodyControl @ gear-sonic-v1.1):
  * ``gear_sonic_deploy/policy/release/model_{encoder,decoder}.onnx`` -- actual tensor shapes
  * ``gear_sonic_deploy/policy/release/observation_config.yaml`` -- which terms are enabled
  * ``gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`` -- per-term dims

CAUTION: the YAML header comment claims "Total dimension: 436 (64+12+116+116+116+12)".
That describes the **4-frame** history variants and does NOT match the shipped model or the
YAML's own enabled list. The decoder really takes **994** (10-frame histories). Trust the
ONNX shapes, which this module reproduces and asserts.

    encoder: obs_dict[1, 1762] -> encoded_tokens[1, 64]
    decoder: obs_dict[1,  994] -> action[1, 29]        (29 = G1 body DOF: 12 leg + 3 waist + 14 arm)

The encoder is *modular*: its 1762-wide input carries the slots for ALL reference modes, and
``encoder_mode_4`` (4 wide) selects which are meaningful for this step. It is NOT a one-hot --
their GatherEncoderMode reads the mode ID as a SCALAR in slot 0 and zero-fills the rest, so
writing 1.0 at index 0 selects mode 1, not mode 0.

    mode 0 "g1"      -- imitate a G1 motion clip (motion joint pos/vel + anchor orientation)
    mode 1 "teleop"  -- LOWER body from a planner + VR 3-point head/hands targets
    mode 2 "smpl"    -- SMPL human-skeleton joints + wrists                       <- the one we use

Mode 2 is the whole-body path: the operator's own 24 joints, legs included. Mode 1 is NVIDIA's
3-point interface, where a kinematic planner generates the lower body and the operator cannot
drive the legs at all -- which is why it is not used here.
"""

from __future__ import annotations

import os

# --- decoder ("policy") input, in order -------------------------------------------------
DECODER_LAYOUT: tuple[tuple[str, int], ...] = (
    ("token_state", 64),                            # encoder output
    ("his_base_angular_velocity_10frame_step1", 30),   # 3 x 10 frames
    ("his_body_joint_positions_10frame_step1", 290),   # 29 x 10
    ("his_body_joint_velocities_10frame_step1", 290),  # 29 x 10
    ("his_last_actions_10frame_step1", 290),           # 29 x 10
    ("his_gravity_dir_10frame_step1", 30),             # 3 x 10
)

# --- encoder input, in order ------------------------------------------------------------
# ORDER AND SPLIT COME FROM THE TRAINING TOKENIZER, `gear_sonic/config/manager_env/observations/
# tokenizer/unitoken_all_noz.yaml`, which the release checkpoint is built on. That file is the only
# authority here: the C++ deploy reference implements the OLDER sonic_v1_1 term set (its names do
# not appear anywhere in the C++ source), and the release YAML lists term names without dimensions.
#
# The two root-height terms are their own entries, and BOTH sit directly after the command block.
# The tokenizer YAML lists the single `command_z` further down, after `motion_anchor_ori_b`, but
# the export does not place it there: moving it to that position -- a one-slot shift of the anchor
# rotations, the lower-body leg command and the VR blocks -- took the rollout from surviving 12-23 s
# to falling at 0.6-0.7 s on all three seeds, with tracking error going 0.3 -> 1.9 rad. Tested and
# reverted; the placement below is the one the model actually reads.
#
# Widths are fixed by arithmetic against the model's own 1762: the blocks that can be pinned
# independently (smpl 720 + 60 + 60, anchors 60 + 6, VR 9 + 12, root heights 10 + 1) total 938,
# leaving 824, and the only clean split of that is 4 + 580 + 240 -- 58 per frame is 29 joint
# positions plus 29 velocities, and 24 per frame is 12 leg positions plus 12 velocities.
#
# ORDERING. `observation_config_sonic_release.yaml` lists ten encoder terms under its own names,
# and its order is NOT the order the registry declares them in. The single-frame anchor comes AFTER the VR terms, not before the multi-frame
# one, and the per-term blocks are grouped ("command_multi_future_nonflat" is positions +
# velocities + root z together). Laying it out the registry's way scrambles the encoder input,
# which produces a meaningless token and, downstream, joint commands with no relation to the
# reference. Names below are the YAML's, with the registry pieces they contain.
ENCODER_LAYOUT: tuple[tuple[str, int], ...] = (
    ("encoder_index", 4),                               # mode id as a scalar, then zeros
    ("command_multi_future_nonflat", 580),              # motion q 290 + dq 290
    ("command_z_multi_future_nonflat", 10),             # reference root height x 10 frames
    ("command_z", 1),                                   # reference root height, current frame
    ("motion_anchor_ori_b_mf_nonflat", 60),             # 6D anchor rotation x 10 frames
    ("command_multi_future_lower_body", 240),           # legs q 120 + dq 120
    ("vr_3point_local_target", 9),                      # head + 2 hands, xyz
    ("vr_3point_local_orn_target", 12),
    ("motion_anchor_ori_b", 6),                         # single-frame 6D anchor rotation
    ("smpl_joints_multi_future_local_nonflat", 720),
    ("smpl_root_ori_b_multi_future", 60),
    ("joint_pos_multi_future_wrist_for_smpl", 60),
)

# NB: encoder_mode_4 carries the mode ID as a SCALAR in its first slot, then zeros --
# it is NOT a one-hot (GatherEncoderMode(..., fill_zeros_num=3)).
ENCODER_MODES = {"g1": 0, "teleop": 1, "smpl": 2}

ACTION_DIM = 29
ENCODER_DIM = sum(d for _, d in ENCODER_LAYOUT)
DECODER_DIM = sum(d for _, d in DECODER_LAYOUT)
TOKEN_DIM = 64
HISTORY_FRAMES = 10

assert ENCODER_DIM == 1762, ENCODER_DIM
assert DECODER_DIM == 994, DECODER_DIM


def offsets(layout: tuple[tuple[str, int], ...]) -> dict[str, tuple[int, int]]:
    """name -> (start, end) slice bounds within the flat vector."""
    out, pos = {}, 0
    for name, dim in layout:
        out[name] = (pos, pos + dim)
        pos += dim
    return out


DECODER_OFFSETS = offsets(DECODER_LAYOUT)
ENCODER_OFFSETS = offsets(ENCODER_LAYOUT)


# --- robot-side constants (from gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/
#     policy_parameters.hpp, values computed from their motor model) ----------------------
#   kp = armature * (2*pi*10)^2 ; kd = 2 * 2 * armature * (2*pi*10)
#   action_scale = 0.25 * effort_limit / kp
#   JOINT TARGET: target = action * ACTION_SCALE + DEFAULT_ANGLES   (per joint)
#
# Joint order below is the POLICY order (the same limb-sequential order our existing SONIC
# port uses for its first 15 entries). Map to a live Isaac articulation BY NAME -- our G1
# carries 43 joints (29 body + 14 hand), so positional index maps from the vendor
# (isaaclab_to_mujoco / mujoco_to_isaaclab in policy_parameters.hpp) do NOT apply directly.
JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

DEFAULT_ANGLES = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,        # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,        # right leg
    0.0, 0.0, 0.0,                                # waist
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,            # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,           # right arm
]

KP = [99.0984, 99.0984, 40.1792, 99.0984, 14.2506, 14.2506, 99.0984, 99.0984, 40.1792, 99.0984, 14.2506, 14.2506, 40.1792, 14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 16.7783, 16.7783, 14.2506, 14.2506, 14.2506, 14.2506, 14.2506, 16.7783, 16.7783]
KD = [6.3088, 6.3088, 2.5579, 6.3088, 0.9072, 0.9072, 6.3088, 6.3088, 2.5579, 6.3088, 0.9072, 0.9072, 2.5579, 0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 1.0681, 1.0681, 0.9072, 0.9072, 0.9072, 0.9072, 0.9072, 1.0681, 1.0681]
ACTION_SCALE = [0.35066, 0.35066, 0.54755, 0.35066, 0.43858, 0.43858, 0.35066, 0.35066, 0.54755, 0.35066, 0.43858, 0.43858, 0.54755, 0.43858, 0.43858, 0.43858, 0.43858, 0.43858, 0.43858, 0.43858, 0.07450, 0.07450, 0.43858, 0.43858, 0.43858, 0.43858, 0.43858, 0.07450, 0.07450]

assert len(JOINT_ORDER) == len(DEFAULT_ANGLES) == len(KP) == len(KD) == len(ACTION_SCALE) == ACTION_DIM


# --- joint ORDER: the network speaks Isaac Lab's order, our constants speak the URDF's --------
#
# Two different 29-joint orders are in play, and the released model uses BOTH:
#
#   "mujoco"/URDF order  -- limb-sequential: left leg, right leg, waist, left arm, right arm.
#                           JOINT_ORDER, DEFAULT_ANGLES, KP, KD and ACTION_SCALE are all in it,
#                           and so is the `dof` array of their motion clips (verified: the two
#                           knees sit at 3 and 9, the ankles at 4 and 10).
#   "isaaclab" order     -- the articulation's breadth-first order: left_hip_pitch,
#                           right_hip_pitch, waist_yaw, left_hip_roll, ... i.e. the two legs and
#                           the waist interleaved by depth.
#
# EVERY vector that crosses the ONNX boundary is in ISAACLAB order, while every per-joint
# constant is in MUJOCO order. Their deploy loop converts on both sides
# (`g1_deploy_onnx_ref.cpp`):
#
#   obs:    body_q[i] = joint_state[MUJOCO_FROM_ISAAC[i]].q() - default_angles[MUJOCO_FROM_ISAAC[i]]
#   action: q_target[i] = default_angles[i] + action[ISAAC_FROM_MUJOCO[i]] * action_scale[i]
#
# so the decoder's joint-position, joint-velocity and last-action histories AND its 29 outputs
# are all isaaclab-ordered, as is the encoder's full-body motion block. (The encoder's LOWER-BODY
# block is the exception: it is explicitly re-gathered in mujoco order via
# `lower_body_joint_mujoco_order_in_isaaclab_index`. The wrist block is isaaclab-ordered.)
#
# Feeding mujoco-ordered vectors straight in permutes the whole body -- a knee command lands on a
# waist joint -- which is what made the rollout thrash and fall in a quarter second under every
# gain set and stance we tried.
#
# Names here say what the array DOES, because the vendor's read backwards:
#   ISAAC_FROM_MUJOCO -- index a MUJOCO-ordered array with it to get an ISAACLAB-ordered one
#   MUJOCO_FROM_ISAAC -- index an ISAACLAB-ordered array with it to get a MUJOCO-ordered one
# (vendor `isaaclab_to_mujoco` and `mujoco_to_isaaclab` respectively, verbatim.)
ISAAC_FROM_MUJOCO: tuple[int, ...] = (
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
    11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
)
MUJOCO_FROM_ISAAC: tuple[int, ...] = (
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
)
assert sorted(ISAAC_FROM_MUJOCO) == sorted(MUJOCO_FROM_ISAAC) == list(range(ACTION_DIM))
assert all(MUJOCO_FROM_ISAAC[ISAAC_FROM_MUJOCO[i]] == i for i in range(ACTION_DIM))
# the isaaclab order really is breadth-first: the two hip pitches and the waist yaw lead it
assert [JOINT_ORDER[i] for i in MUJOCO_FROM_ISAAC[:3]] == [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint"]
# (the helper-level directional check lives below, after to_isaac/to_mujoco are defined)

# Wrists, isaaclab-ordered (roll/pitch/yaw interleaved L,R), as MUJOCO indices -- the encoder's
# wrist block uses `wrist_joint_isaaclab_order_in_isaaclab_index`, not the mujoco-order variant.
WRIST_ISAAC_ORDER_IN_MUJOCO: tuple[int, ...] = (19, 26, 20, 27, 21, 28)
# Lower body for the encoder's own block: mujoco order, which is just the first twelve.
LOWER_BODY_MUJOCO: tuple[int, ...] = tuple(range(12))


# Which array each direction uses is easy to get backwards, and a round-trip test CANNOT catch
# it: a permutation and its inverse round-trip identically either way. The directional check
# below is the one that bites -- it names the first three joints of each order.
#   to_isaac:  result[k] = v[MUJOCO_FROM_ISAAC[k]]   -- isaac slot k <- the mujoco joint it is
#   to_mujoco: result[j] = v[ISAAC_FROM_MUJOCO[j]]   -- mujoco slot j <- the isaac slot it is
# matching their `body_q[i] = joint_state[mujoco_to_isaaclab[i]]` (obs, into isaac order) and
# `floatarr[isaaclab_to_mujoco[i]] * scale[i]` (action, back into mujoco order).
def to_isaac(v):
    """Reorder a 29-vector from mujoco/URDF order into the network's isaaclab order."""
    import numpy as np
    return np.asarray(v)[list(MUJOCO_FROM_ISAAC)]


def to_mujoco(v):
    """Reorder a 29-vector from the network's isaaclab order into mujoco/URDF order."""
    import numpy as np
    return np.asarray(v)[list(ISAAC_FROM_MUJOCO)]


# Directional self-test: isaaclab order is breadth-first, so permuting the mujoco-ordered
# JOINT_ORDER into it must put the two hip pitches and the waist yaw in the first three slots,
# and coming back must restore the left leg. Asserting on the HELPERS, not the raw arrays, is
# what makes an inverted mapping fail here instead of silently scrambling the robot.
assert list(to_isaac(JOINT_ORDER)[:3]) == [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint"], list(to_isaac(JOINT_ORDER)[:3])
assert list(to_mujoco(to_isaac(JOINT_ORDER))) == list(JOINT_ORDER)


def policy_to_robot_index(robot_joint_names) -> list[int]:
    """Indices into a live Isaac articulation for each policy joint, matched BY NAME."""
    return [list(robot_joint_names).index(n) for n in JOINT_ORDER]


def verify_against_onnx(release_dir: str) -> None:
    """Assert the shipped models still match this contract (run after any vendor update)."""
    import os

    import onnxruntime as ort

    enc = ort.InferenceSession(os.path.join(release_dir, "model_encoder.onnx"),
                               providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(os.path.join(release_dir, "model_decoder.onnx"),
                               providers=["CPUExecutionProvider"])
    assert enc.get_inputs()[0].shape[-1] == ENCODER_DIM, enc.get_inputs()[0].shape
    assert enc.get_outputs()[0].shape[-1] == TOKEN_DIM, enc.get_outputs()[0].shape
    assert dec.get_inputs()[0].shape[-1] == DECODER_DIM, dec.get_inputs()[0].shape
    assert dec.get_outputs()[0].shape[-1] == ACTION_DIM, dec.get_outputs()[0].shape
    print(f"contract OK: encoder {ENCODER_DIM}->{TOKEN_DIM}, decoder {DECODER_DIM}->{ACTION_DIM}")


def vendor_dir() -> str:
    """Where the GR00T-WholeBodyControl checkout lives -- an EXTERNAL artifact, never in-tree.

    Resolved, not hardcoded, and resolved relative to THIS REPO rather than to a path that only
    one workstation has: a fresh clone has no ~/robotica_project. ``GR00T_WBC_DIR`` wins, then a
    sibling of the repo, then the historical location so existing checkouts keep working.
    """
    env = os.environ.get("GR00T_WBC_DIR")
    if env:
        return os.path.expanduser(env)
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(os.path.dirname(here)))   # scripts/teleop/fullbody
    beside = os.path.join(os.path.dirname(repo), "GR00T-WholeBodyControl")
    if os.path.isdir(beside):
        return beside
    return os.path.expanduser("~/robotica_project/GR00T-WholeBodyControl")


# Which encoder blocks the network ACTUALLY reads, per mode. Not read off their source: measured
# by perturbing one block at a time and watching the 64-dim token move; the probe that produced
# it is archived with the tests. The encoder is a gather-by-mode network, so a block that matters in one
# mode is dead weight in another, and writing a "better" value into a dead block does nothing at
# all -- which is how hours went into anchor rotations and reference heights that mode 2 ignores.
#
#   block                                     g1     teleop   smpl
#   command_multi_future_nonflat              0.875    --      --
#   command_z_multi_future_nonflat             --      --      --
#   command_z                                  --      --      --
#   motion_anchor_ori_b_mf_nonflat            0.562   0.625    --
#   command_multi_future_lower_body           0.062   0.438    --
#   vr_3point_local_target                     --     1.250    --
#   vr_3point_local_orn_target                 --     1.938    --
#   motion_anchor_ori_b                        --     0.375    --
#   smpl_joints_multi_future_local_nonflat     --      --     0.938
#   smpl_root_ori_b_multi_future               --      --     0.250
#   joint_pos_multi_future_wrist_for_smpl      --      --     0.125
#
# Two consequences worth stating outright:
#   * BOTH command_z blocks are ignored in EVERY mode. The reference root height reaches the
#     policy through nothing here; an earlier regression blamed on moving command_z was really
#     the one-slot shift it inflicted on the blocks after it.
#   * Mode 2 is driven by three blocks and nothing else. If the operator's pose is not in
#     smpl_joints / smpl_root_ori / the wrist block, the policy cannot see it.
ENCODER_BLOCKS_BY_MODE = {
    "g1": ("command_multi_future_nonflat", "motion_anchor_ori_b_mf_nonflat",
           "command_multi_future_lower_body"),
    "teleop": ("vr_3point_local_target", "vr_3point_local_orn_target",
               "motion_anchor_ori_b_mf_nonflat", "motion_anchor_ori_b",
               "command_multi_future_lower_body"),
    "smpl": ("smpl_joints_multi_future_local_nonflat", "smpl_root_ori_b_multi_future",
             "joint_pos_multi_future_wrist_for_smpl"),
}


if __name__ == "__main__":
    import sys
    verify_against_onnx(sys.argv[1] if len(sys.argv) > 1 else
                        os.path.join(vendor_dir(), "gear_sonic_deploy", "policy",
                                     "release"))
