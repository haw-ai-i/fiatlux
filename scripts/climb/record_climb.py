"""Drive a LadderMan teacher through a fiatlux climb subtask and record the bag.

A sibling of ``scripts/record_run.py``, not a modification of it: the teacher is not a
``make_policy`` spec (it needs five observation groups the benchmark does not build, its own
reference clip and its own phase clock), and wiring it in would mean editing both ``policy.py``
and the spec list that has to stay in sync with it. Everything else -- the env, the recorder, the
bag format -- is the benchmark's own.

Step order matters and mirrors LadderMan's: refresh the history buffers from the CURRENT state,
compute the groups, act, then record the action and advance the reference clock. That ordering is
what makes ``prev_actions`` and ``applied_action`` hold the PREVIOUS action at observation time,
which is what they held in training.

Examples
--------
    python scripts/climb/record_climb.py --headless --checkpoint .../checkpoint_2700.pt \
        --motion $CLIMB_DATA/topout --out /tmp/climb-run --max_steps 1200
"""

import argparse
import os
import pathlib
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description="Record a LadderMan teacher on a climb subtask.")
ap.add_argument("--task", default="FIATLUX-S02-ClimbLadder-v0")
ap.add_argument("--checkpoint", required=True, help="a LadderMan teacher .pt")
ap.add_argument("--motion", required=True, help="the motion dir the teacher was trained on")
ap.add_argument("--out", default=None, help="write a bag here (omit to only print the gate trace)")
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--max_steps", type=int, default=6000, help="S02 is 120 s at 50 Hz = 6000")
ap.add_argument(
    "--action_noise",
    type=float,
    default=0.0,
    help="recovery data: sigma (rad, on the joint TARGET) of smooth OU noise added to the executed body "
    "targets; the bag's actions stay the teacher's clean output (the label). 0 = off",
)
ap.add_argument("--noise_tau", type=float, default=0.1, help="OU noise time constant (s)")
ap.add_argument("--noise_joints", default=".*", help="regex: which body joints get the noise (hands never do)")
ap.add_argument("--noise_start", type=int, default=50, help="climb step the noise starts at")
ap.add_argument(
    "--noise_stop", type=int, default=10**9, help="climb step the noise stops at (lets the final stance settle)"
)
ap.add_argument(
    "--stage_from_take",
    default=None,
    help="with --walk_s09: start in an S09 take's first recorded pose (joints + bulb on the wrist)",
)
ap.add_argument(
    "--sonic_student", default=None, help="DAgger: fine-tuned SONIC decoder (sonic_ft_train.py) that drives the climb"
)
ap.add_argument(
    "--sonic_tokens", default=None, help="DAgger: the clip's SONIC tokens (npz 'token', one per 50 Hz step)"
)
ap.add_argument(
    "--ladder_noise",
    type=float,
    nargs=3,
    default=None,
    help="DAgger: error on SONIC's ladder input (m fwd/left, m up, deg yaw): per-rollout bias + 1/3 that per step",
)
ap.add_argument(
    "--ladder_source",
    choices=["sim", "lidar"],
    default="lidar",
    help="where a ladder-aware SONIC gets the ladder pose: 'lidar' (head-lidar estimate, privilege-free; the "
    "default and the only one for evaluation) or 'sim' (simulator pose + --ladder_noise; training only)",
)
ap.add_argument(
    "--ladder_model",
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "steering", "ladder_lidar_model.npz"),
    help="the ladder shape model for --ladder_source lidar (ladder_lidar.py build)",
)
ap.add_argument(
    "--dagger_switch",
    type=int,
    default=0,
    help="targeted DAgger: the EXPERT drives until this climb step, then SONIC (at --dagger_beta) from there -- "
    "rollouts that START SONIC where it fails (first tread, wrist rest, top stance), which from-the-bottom "
    "rollouts rarely reach; every row keeps the expert's label",
)
ap.add_argument(
    "--dagger_beta", type=float, default=0.0, help="DAgger: share of the EXPERT's action in what is executed"
)
ap.add_argument(
    "--sonic_walk",
    action="store_true",
    help="with --walk_s09 + --sonic_student: SONIC also does the WALK, fed take tokens chosen by a steering layer "
    "(motion matching on --walk_db toward the climbing spot, located by the head-lidar ladder estimate)",
)
ap.add_argument(
    "--walk_db", required=False, default=None, help="steering/build_walk_db.py output (needed with --sonic_walk)"
)
ap.add_argument(
    "--psi0",
    default=None,
    metavar="HOST:PORT",
    help="EVALUATION (opt-in, off by default): a Psi-0 policy server drives from the G1 head camera + joint state "
    "(psi0/chain_psi0_policy.py; a two-camera checkpoint also gets the D455 kit, which needs --d455_kit): every SONIC "
    "token and all 14 finger targets; the decoder keeps its head-lidar input. "
    "With --walk_s09 --sonic_walk: the whole S09 -> S10 chain from S09's start (no steering layer, motion "
    "matching, scripted hand-over, grip or climb clip; the walk loop runs until the episode ends, --walk_max_steps is "
    "the budget). Without --walk_s09: the task ALONE from its own spawn (--task S10 or S09), --max_steps the budget.",
)
ap.add_argument(
    "--psi0_instruction", default=None, help="with --psi0: the instruction (default: the chain pack's sentence)"
)
ap.add_argument(
    "--psi0_old_camera_order",
    action="store_true",
    help="with --psi0, for a model trained BEFORE 2026-12-13: its main image was the D455 kit and its optional second "
    "the G1 head camera (observation.images.g1_head). Needs --d455_kit. Newer models: leave it off.",
)
ap.add_argument(
    "--replay_actions",
    default=None,
    help="diagnostic: a bag's run.h5; its recorded actions are sent open-loop, row for row, instead of the "
    "teacher's (same staging, so it answers whether the joint targets alone reproduce the run)",
)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--format", default="hdf5")
ap.add_argument("--print_every", type=int, default=100)
ap.add_argument(
    "--match_torque", action="store_true", help="convert targets so OUR actuators reproduce LadderMan's torque"
)
ap.add_argument(
    "--residual_scale",
    type=float,
    default=1.0,
    help="scale the NETWORK's 23 outputs. 0 = pure open-loop replay of the reference "
    "through the same action path, which isolates the conversion from the policy.",
)
ap.add_argument(
    "--layout_seed",
    type=int,
    default=0,
    help="fix the Replace layout draw (ladder pose, fixture mount). MUST be set "
    "before the cfg is built or the layout comes from OS entropy and two runs "
    "are different scenes, not a repeat -- see scene_cfg.set_layout_seed. "
    "Default 0 = reproducible; pass -1 for OS entropy (varied bags).",
)
ap.add_argument(
    "--lm_gains",
    action="store_true",
    help="run the robot on LADDERMAN's PD gains instead of fiatlux's. Not the same "
    "test as --match_torque: that solves for a target so OUR gains produce "
    "LadderMan's torque, whereas ImplicitActuator hands kp/kd to PhysX, which "
    "solves the PD inside the solver -- so a softer joint behaves differently "
    "from a stiff joint fed a converted target. Gains are a control-stack "
    "choice, not hardware; armature (the other mismatch) is hardware and is "
    "deliberately NOT touched here.",
)
ap.add_argument(
    "--rsi",
    action="store_true",
    help="DIAGNOSTIC: stage the robot in the REFERENCE's frame-0 state at every "
    "reset -- root pose, root velocity and the 29 joint positions -- which is "
    "what LadderMan's `sample_init` does on every training episode. Their "
    "teacher only ever sees initial states drawn from the reference pose "
    "+/-0.1 rad per joint and +/-0.02 m of root, whereas the benchmark spawn "
    "is 0.600 rad off at the elbows and 0.252 m behind. A bag recorded with "
    "this flag is NOT a valid S02 demo -- the benchmark's spawn pose is part "
    "of what S02 measures. It answers one question: does the teacher fail "
    "because it cannot climb, or because it wakes up out of distribution?",
)
ap.add_argument(
    "--spawn_offset",
    type=float,
    nargs=3,
    default=None,
    metavar=("LATERAL_M", "TOWARD_M", "YAW_DEG"),
    help="OPT-IN test of the climb from an off-centre start (off by default; the benchmark spawn is unchanged "
    "without it): shift the spawn LATERAL_M along the ladder's own x axis and TOWARD_M toward the ladder (in the "
    "ladder frame), and turn it YAW_DEG (counter-clockwise). The carried bulb is re-composed at the moved pose. "
    "A bag recorded with this flag is NOT a benchmark S10 episode.",
)
ap.add_argument(
    "--standoff_delta",
    type=float,
    default=0.0,
    help="metres to move the spawn TOWARD the ladder along the step-facing ray "
    "(positive = closer). The reference is anchored to the LADDER, not to the "
    "robot, so the spawn standoff sets the frame-0 tracking error the policy "
    "wakes up holding -- see the [ALIGN ] line, which measures it directly. "
    "Only meaningful for a floor stance; refused on a platform stance.",
)
ap.add_argument(
    "--step_ladder",
    action="store_true",
    help="the teacher was trained on the fiatlux STEP ladder (ladderman_port/ladder_fiatlux.py) with "
    "the wrists following the clip: wrist targets come from the reference, and the ladder "
    "observation reads tread 1's box centre as that trainer does",
)
ap.add_argument(
    "--jpos_offset",
    default=None,
    choices=["default", "refwrist"],
    help="what joint_pos_history is measured against (see LadderManObs); default follows --step_ladder",
)
ap.add_argument(
    "--pin_ladder",
    action="store_true",
    help="DIAGNOSTIC: make the ladder kinematic (immovable), as it is in the LadderMan trainer. "
    "Not a valid benchmark run -- it isolates the free-standing ladder from everything else.",
)
ap.add_argument(
    "--mass_to",
    type=float,
    default=0.0,
    help="DIAGNOSTIC: scale every robot link's mass and inertia so the total is this many kg "
    "(the step-ladder trainer's robot is 34.39). Not a valid benchmark run.",
)
ap.add_argument(
    "--trace",
    type=int,
    default=0,
    help="DIAGNOSTIC: every N steps print the root's error against the reference in the robot's "
    "yaw frame, its tilt, and the five joints furthest from the reference",
)
ap.add_argument(
    "--rsi_noise",
    type=float,
    default=0.0,
    help="with --rsi: uniform noise (rad) added to the 29 staged joint angles, so repeated episodes "
    "differ. LadderMan trains with +-0.1.",
)
ap.add_argument(
    "--stop_at_clip_end",
    action="store_true",
    help="end an episode when the reference clock reaches the clip's last frame and report where the "
    "robot is; with --episodes N this gives a success count",
)
ap.add_argument(
    "--robot",
    default="inspire",
    choices=["inspire", "dex3"],
    help="hand variant. The step-ladder teachers were trained on the OPEN Dex3 hand: use dex3 with them.",
)
ap.add_argument(
    "--dump_spawn",
    default=None,
    help="write the task's spawn state (root pose in the CLIP's frame, the 29 joint angles) to this "
    "json and exit; input for the clip's walk-in from the spawn",
)
ap.add_argument("--video", default=None, help="write an mp4 of the run from a fixed camera (one frame per 50 Hz step)")
ap.add_argument(
    "--cam_ladder",
    type=float,
    nargs=3,
    default=None,
    help="camera position as an offset in the ladder's own frame (x across, y climb direction, z up); overrides "
    "--cam_eye, so every layout gets the same view",
)
ap.add_argument(
    "--cam_eye", type=float, nargs=3, default=[3.25, 2.2, 1.45], help="camera position, world (layout seed 0 default)"
)
ap.add_argument("--cam_look_z", type=float, default=1.25, help="aim this far above the ladder's root")
ap.add_argument(
    "--residual_ramp",
    type=int,
    default=0,
    help="soft start: scale the network's residual on the reference from 0 to 1 over this many steps "
    "(0: off). The teacher's first action moves the arms to its own posture in one step.",
)
ap.add_argument(
    "--walk_from",
    type=float,
    nargs=3,
    default=None,
    metavar=("DX", "DY", "DYAW"),
    help="WALK-THEN-CLIMB: start the robot DX m ahead / DY m left of the task's spawn (in the spawn's own heading "
    "frame, so DX < 0 is further from the ladder) and DYAW deg turned, bulb in hand; walk it back to the spawn "
    "pose with the teleop's GR00T-WBC Walk/Balance legs (wbc_walk.py), arms held in the spawn pose, then hand over "
    "to the climb teacher in the same episode. One bag holds both; meta.json records the handover row",
)
ap.add_argument(
    "--d455_kit",
    action="store_true",
    help="add the D455 head kit (0.71 kg on the torso, visuals, camera, and "
    "convex-hull colliders on torso_link since 2026-12-08)",
)
ap.add_argument(
    "--d455_no_collide",
    action="store_true",
    help="with --d455_kit: the pre-2026-12-08 render-only kit (no "
    "collider; it passes through the socket/fixture/ceiling). Only to reproduce rows recorded before then",
)
ap.add_argument(
    "--d455_tilt",
    type=float,
    default=None,
    help="D455 optical axis, degrees BELOW horizontal (default: 22.3, g1_comp.urdf's limit). Any other value "
    "uses the retail head module's vendor pitch range (22.7 up .. 90 down), e.g. 10",
)
ap.add_argument("--walk_max_steps", type=int, default=2500, help="give up the walk after this many steps")
ap.add_argument(
    "--left_grip_always",
    action="store_true",
    help="with --left_grip: keep the left hand closed for the whole run (not only on the clip's top-rail holds), matching "
    "the hooked-hand trainer robot (...-bmcol-hookL), whose left fingers are rigid in that grip",
)
ap.add_argument(
    "--walk_s09",
    action="store_true",
    help="WALK-THEN-CLIMB as S09 + S10: start where S09 starts (the table + TABLE_CARRY_OFFSET in this room, facing "
    "the ladder), walk round whatever is solid (wbc_walk.physx_occupancy + plan_grid) to the S10 spawn, check S09's own arrival "
    "gate while standing there, then hand over to the climb teacher. meta.json records the S09 gate",
)
ap.add_argument(
    "--left_grip",
    type=float,
    default=None,
    help="close the LEFT hand's fingers to this curl (rad, index/middle; Dex3 left hand is mirrored) while the clip "
    "labels the left hand as on the ladder's top rail (object_contact label 6), open them elsewhere; ramped over "
    "~10 steps. The clips' holds assume a flat open palm, so on the descent step-off the hands hold by friction "
    "alone and slide off the rail (both teachers, measured 2026-11-28)",
)
ap.add_argument(
    "--walk_blend",
    type=int,
    default=1,
    help="steps, standing on the spawn spot, over which the legs move from the WBC's stance to the spawn pose before "
    "the handover. Default 1 = hand over straight from the WBC's stance: a 50-step open-loop ease tipped the robot "
    "22 cm toward the ladder (nothing balances it in between) and the climb crushed the bulb; the teacher's own "
    "feedback takes the stance difference without trouble (start A: S10 success)",
)
ap.add_argument(
    "--smooth_residual",
    type=float,
    default=0.0,
    help="DIAGNOSTIC: blend each step's network correction with the previous step's, weight on the previous "
    "(0: off, 0.5: half). The clip is untouched; only the step-to-step flipping of the correction is damped",
)
ap.add_argument(
    "--ramp_joints",
    default=".*",
    help="--residual_ramp applies to the joints matching this regex (default all). The legs' residual carries their "
    "gravity compensation: ramping it lets the robot sag 28 mm in its first steps.",
)
ap.add_argument(
    "--gate_table",
    type=int,
    default=0,
    help="every N steps print each conjunct of the task's success gate as it reads on the live state (0: off)",
)
ap.add_argument(
    "--past_success",
    action="store_true",
    help="DIAGNOSTIC: do not end the episode when the task's success gate fires (S02's fires on tread 4, "
    "before the feet reach the platform), so the run can continue to the clip's end. The step at "
    "which the real gate would have fired is printed. Not a valid benchmark run.",
)
ap.add_argument(
    "--ladder_stab_threshold",
    type=float,
    default=None,
    help="DIAGNOSTIC: override the ladder's PhysX stabilization_threshold (the benchmark ships 0.0, "
    "scene_cfg.LADDER_STABILIZATION_THRESHOLD; at 0.001 the free-standing ladder starts to tip at 10-12 N of "
    "sideways push at tread-4 height instead of 59 N, which is what its weight and foot spacing give). "
    "Not a valid benchmark run.",
)
ap.add_argument(
    "--curl_ramp",
    type=float,
    default=15.0,
    help="steps over which the right hand's curl goes from the spawn cup to --right_curl (default 15, as before). "
    "1 = the grip is closed from the first step",
)
ap.add_argument(
    "--ignore_bulb",
    action="store_true",
    help="S10/S04: switch OFF every termination about the bulb (dropped, crushed, struck), so a run is ended only by a "
    "fall, the ladder tipping, success or the time limit. The teacher never observes the bulb, so it carries on "
    "with the carry motion as if the bulb were in the hand. For measuring the CLIMB alone; such a run cannot pass "
    "the task's gate (which needs the bulb held) and is not a valid demo.",
)
ap.add_argument(
    "--grip_band",
    type=float,
    nargs=2,
    default=None,
    metavar=("LO", "HI"),
    help="with --right_curl: an ACTIVE grip in place of the fixed curl. Each step the curl goes up by 0.005 while the "
    "hardest hand-on-bulb force is under LO newtons (to at most 1.0) and down by 0.02 while it is over HI (to no "
    "less than the benchmark's 0.667). The finger joints are not in the teacher's action; without this they sit at "
    "one target whatever the bulb does. Runs in the S09 walk too (--walk_s09), from the end of the curl ramp. Off by "
    "default. FX_GRIP_UP / FX_GRIP_CURL_MAX: the closing rate and the most curl (see _grip_step).",
)
ap.add_argument(
    "--right_curl",
    type=float,
    default=None,
    help="bulb tasks (S10): the right hand holds the benchmark's cup at this finger curl (rad; the benchmark's "
    "own is 0.667) instead of opening flat, the fresh bulb is seated in it when the start pose is staged, "
    "and the run reports how far the bulb is from its seat and how hard the hand squeezes it",
)
ap.add_argument(
    "--zscore",
    type=int,
    default=0,
    help="DIAGNOSTIC: every N steps print, per observation term, the largest |z| against the "
    "checkpoint's own running statistics. A phase-averaged oracle: a large value flags a term "
    "to look at, it does not prove the term is wrong.",
)
ap.add_argument(
    "--teleop_layout",
    action="store_true",
    help="with --out: write the bag in the teleop take's layout (climb_recording.py): the head camera "
    "at 512x512 as ego.mp4 next to run.h5 (one frame per recorded step), the joint_pos_target column, "
    "and layout_seed / live action-joint metadata. Off by default: earlier bags reproduce.",
)
ap.add_argument(
    "--asset_meta", default=None, help="the training run's own asset_meta.json (default: the rung-ladder teacher's)"
)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.enable_cameras = True
app = AppLauncher(a).app

sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))
for _sub in (
    "lib",
    "sonic",
    "walk",
    "steering",
):  # shared climb modules, the SONIC fine-tune, the WBC walk, the steering stand-in
    sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve() / _sub))

import math  # noqa: E402

import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from fiatlux_task.recording import TrajectoryRecorder  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402
from ladderman_policy import LadderManPolicy  # noqa: E402
from ladderman_runtime import LadderManObs  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

# Before parse_env_cfg, not after: the layout is drawn in __post_init__, which runs INSIDE
# parse_env_cfg, so cfg.seed is far too late. Without this every run is a different ladder pose
# and yaw, and a sweep compares scenes instead of whatever it meant to vary.
set_layout_seed(None if a.layout_seed < 0 else a.layout_seed)
print(f"[LAYOUT] seed {'OS entropy' if a.layout_seed < 0 else a.layout_seed}")

cfg = parse_env_cfg(a.task, num_envs=1)
if os.environ.get("FX_HAND_DIAG"):  # the right hand's links against the LADDER (fingers hitting the handrail?)
    from isaaclab.sensors import ContactSensorCfg as _CSC  # noqa: E402

    cfg.scene.diag_right_hand_ladder = _CSC(
        prim_path="{ENV_REGEX_NS}/Robot/(right_hand_.*|right_wrist_.*)",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ladder"],
        history_length=1,
        track_air_time=False,
    )
if a.ignore_bulb:
    _off = [n for n in list(vars(cfg.terminations)) if "bulb" in n and getattr(cfg.terminations, n) is not None]
    for _n in _off:
        setattr(cfg.terminations, _n, None)
    print(f"[BULB  ] --ignore_bulb: terminations switched off: {_off}", flush=True)
if a.teleop_layout:
    from climb_recording import add_teleop_ego_camera  # noqa: E402

    add_teleop_ego_camera(cfg)

# Move the spawn along the ladder->robot ray. balance.stand_robot_at_ladder_base already put the
# robot on the ladder's step-facing ray and turned it to face the ladder, so sliding along that
# same ray is exactly a standoff change and leaves the bearing alone. Recomputed from the two
# poses rather than imported, so it stays correct if the layout reseeds.
if a.standoff_delta != 0.0:
    import math  # noqa: E402

    rx, ry, rz = cfg.scene.robot.init_state.pos
    lx, ly = cfg.scene.ladder.init_state.pos[:2]
    d = math.hypot(rx - lx, ry - ly)
    if d < 0.3:
        raise SystemExit(
            f"[STANCE] refusing --standoff_delta: the spawn is {d:.3f} m from the ladder root, "
            "which is a platform stance (descent), not a floor stance. Sliding along this ray "
            "would walk the robot off the top, not change a standoff."
        )
    new_d = d - a.standoff_delta
    cfg.scene.robot.init_state.pos = (lx + (rx - lx) / d * new_d, ly + (ry - ly) / d * new_d, rz)
    print(f"[STANCE] standoff {d:.3f} -> {new_d:.3f} m (delta {a.standoff_delta:+.3f} toward the ladder)")

# OPT-IN (--spawn_offset): start the climb off the line-up, the way a walk can end. Measured in the LADDER frame
# (x = the ladder's own x axis, toward = along the ladder->robot ray), so the same numbers mean the same thing on
# every layout. The bulb is re-composed at the moved pose, as the S10 cfg does from the nominal one.
if a.spawn_offset is not None:
    import math  # noqa: E402

    from fiatlux_task.grasp_poses import BULB_IN_ROOT_STANDING  # noqa: E402
    from fiatlux_task.tasks.manager_based.fiatlux_task.mdp.nav_terms import compose_carried_pose  # noqa: E402

    _lat, _tow, _yd = a.spawn_offset
    rx, ry, rz = cfg.scene.robot.init_state.pos
    lx, ly = cfg.scene.ladder.init_state.pos[:2]
    _w, _x, _y, _z = cfg.scene.ladder.init_state.rot
    _ly = math.atan2(2 * (_w * _z + _x * _y), 1 - 2 * (_y * _y + _z * _z))
    _c, _s = math.cos(_ly), math.sin(_ly)
    _px, _py = _c * (rx - lx) + _s * (ry - ly), -_s * (rx - lx) + _c * (ry - ly)  # spawn in the ladder frame
    _d = math.hypot(_px, _py)
    _px, _py = _px + _lat - _px / _d * _tow, _py - _py / _d * _tow
    cfg.scene.robot.init_state.pos = (lx + _c * _px - _s * _py, ly + _s * _px + _c * _py, rz)
    _h = math.radians(_yd) / 2
    _qw, _qx, _qy, _qz = cfg.scene.robot.init_state.rot  # world-z turn applied on the left
    cfg.scene.robot.init_state.rot = (
        math.cos(_h) * _qw - math.sin(_h) * _qz,
        math.cos(_h) * _qx - math.sin(_h) * _qy,
        math.cos(_h) * _qy + math.sin(_h) * _qx,
        math.cos(_h) * _qz + math.sin(_h) * _qw,
    )
    if getattr(cfg.scene, "fresh_bulb", None) is not None:
        cfg.scene.fresh_bulb.init_state.pos, cfg.scene.fresh_bulb.init_state.rot = compose_carried_pose(
            cfg.scene.robot.init_state.pos, cfg.scene.robot.init_state.rot, BULB_IN_ROOT_STANDING
        )
    print(
        f"[STANCE] spawn offset: lateral {_lat:+.3f} m, toward {_tow:+.3f} m, yaw {_yd:+.1f} deg -> root "
        f"({cfg.scene.robot.init_state.pos[0]:.3f}, {cfg.scene.robot.init_state.pos[1]:.3f}) (NOT a benchmark spawn)"
    )

if a.robot != "inspire":
    from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402

    swap_robot_variant(cfg, a.robot)
    print(f"[ROBOT ] hand variant {a.robot}")
if a.d455_kit:  # Unitree's g1_comp head kit (servo bracket + XL330 + RealSense D455, 0.711 kg) on torso_link, at the
    # highest tilt the real d455_joint allows (22.3 deg down); opt-in, the benchmark robot is unchanged without it
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera"))
    from d455_kit import add_d455_kit  # noqa: E402

    if a.d455_tilt is None:
        add_d455_kit(cfg, visual=True, camera=True, mass=True, collision=not a.d455_no_collide)
    else:
        add_d455_kit(
            cfg, a.d455_tilt, visual=True, camera=True, mass=True, vendor_range=True, collision=not a.d455_no_collide
        )
_real_gate = None
if a.past_success:
    _real_gate = (cfg.terminations.success.func, dict(cfg.terminations.success.params or {}))

    def _never(env):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    cfg.terminations.success.func = _never
    cfg.terminations.success.params = {}
    print("[GATE  ] DIAGNOSTIC: the success termination is disabled; the real gate is only evaluated and reported")
if a.video:
    from fiatlux_task.viz import make_video_camera_cfg  # noqa: E402

    cfg.scene.video_cam = make_video_camera_cfg(1280, 720)
if a.trace:
    from isaaclab.sensors import ContactSensorCfg as _CSC  # noqa: E402

    cfg.scene.robot.spawn.activate_contact_sensors = True
    cfg.scene.whole_body_contact = _CSC(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=1)
    try:  # what the LADDER feels, split into robot bodies and everything else
        cfg.scene.ladder.spawn.activate_contact_sensors = True
        cfg.scene.ladder_contact = _CSC(
            prim_path=cfg.scene.ladder.prim_path, history_length=1, filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"]
        )
    except Exception as _e:
        print("[LADDER] no contact sensor on the ladder:", _e)
if a.ladder_stab_threshold is not None:
    cfg.scene.ladder.spawn.rigid_props.stabilization_threshold = a.ladder_stab_threshold
    print(f"[LADDER] DIAGNOSTIC: ladder stabilization_threshold = {a.ladder_stab_threshold}")
if a.pin_ladder:
    cfg.scene.ladder.spawn.rigid_props.kinematic_enabled = True
    print("[LADDER] DIAGNOSTIC: ladder is kinematic")
if a.walk_s09:
    # the route probes the room through PhysX scene queries, which Isaac Lab turns off by default (no effect on physics)
    cfg.sim.physx.enable_scene_query_support = True
env = gym.make(a.task, cfg=cfg)
base = env.unwrapped

# Tread 1's box centre in the ladder's own frame: clip x -0.58825 (ladder_fiatlux.py) -> ladder y -0.38865 (= clip x + 0.1996).
obs_builder = LadderManObs(
    base,
    a.motion,
    asset_meta=a.asset_meta,
    rung0_obs_local=(0.0, -0.38865, 0.196) if a.step_ladder else None,
    jpos_offset=a.jpos_offset or ("refwrist" if a.step_ladder else "default"),
)
net = LadderManPolicy(a.checkpoint, device=base.device)
print(f"[POLICY] {a.checkpoint}")
print(f"[MOTION] {obs_builder.motion_len} steps at 50 Hz = {obs_builder.motion_len / 50:.2f} s")
print(
    f"[FRAME ] rung0 {[round(v, 3) for v in obs_builder.rung0_w[0].tolist()]}, "
    f"climb yaw {float(obs_builder.climb_yaw[0]) * 57.2958:+.1f} deg"
)

if a.teleop_layout and a.out:
    from climb_recording import ClimbTrajectoryRecorder, ego_video  # noqa: E402

    _Rec = lambda env, **kw: ClimbTrajectoryRecorder(
        env, layout_seed=None if a.layout_seed < 0 else a.layout_seed, **kw
    )  # noqa: E731
    _ego = ego_video(base, a.out)
    _d455 = ego_video(base, a.out, camera="cam_d455", name="d455.mp4") if a.d455_kit else None
else:
    _Rec, _ego, _d455 = TrajectoryRecorder, None, None
recorder = (
    _Rec(
        base,
        policy_spec=f"ladderman:{pathlib.Path(a.checkpoint).name}",
        seed=a.seed,
        checkpoint=a.checkpoint,
        out_dir=a.out,
        fmt=a.format,
    )
    if a.out
    else None
)
if recorder is not None and a.sonic_student and hasattr(recorder, "enable_sonic"):  # the SONIC columns (tokens etc.)
    recorder.enable_sonic(token_dim=int(__import__("numpy").load(a.sonic_tokens)["token"].shape[1]))

obs, _ = env.reset(seed=a.seed)
obs_builder.reset()
_lad0 = base.scene["ladder"].data.root_pos_w[0].clone()
_L_W = float(base.scene["ladder"].root_physx_view.get_masses().sum()) * 9.81
_pv = base.scene["robot"].root_physx_view
_m = _pv.get_masses().clone()
_bn = list(base.scene["robot"].body_names)
print(
    f"[MASS  ] robot total {float(_m.sum()):.2f} kg; heaviest: "
    + ", ".join(f"{_bn[i]} {float(_m[0, i]):.2f}" for i in torch.argsort(_m[0], descending=True)[:6].tolist())
)
print(
    "[MASS  ] hands: "
    + ", ".join(f"{_bn[i]} {float(_m[0, i]):.3f}" for i in range(len(_bn)) if "hand" in _bn[i] or "wrist_yaw" in _bn[i])
)
if a.mass_to > 0:
    _k = a.mass_to / float(_m.sum())
    _idx = torch.arange(base.num_envs, device="cpu")
    _pv.set_masses((_m * _k).cpu(), _idx)
    _pv.set_inertias((_pv.get_inertias().clone() * _k).cpu(), _idx)
    print(f"[MASS  ] DIAGNOSTIC: every link scaled by {_k:.4f} -> {float(_pv.get_masses().sum()):.2f} kg")

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul  # noqa: E402


def apply_lm_gains() -> None:
    """Write LadderMan's kp/kd onto the 29 mapped joints. Re-applied after every reset.

    Combining this with --match_torque is self-consistent, not double-applied: the conversion
    reads the LIVE joint_stiffness, so once the gains ARE LadderMan's the conversion collapses
    to the identity.
    """
    rob = base.scene["robot"]
    n = base.num_envs
    rob.write_joint_stiffness_to_sim(obs_builder.lm_kp[None].expand(n, -1), joint_ids=obs_builder.j_fx)
    rob.write_joint_damping_to_sim(obs_builder.lm_kd[None].expand(n, -1), joint_ids=obs_builder.j_fx)


# Which bulb the right hand carries: S10 takes the FRESH bulb up, S04 brings the OLD one down. Until
# 2026-11-24 this file always read "fresh_bulb", so an S04 run watched a bulb lying 6.6 m away and
# reported the carried one as lost from step 1.
_PAYLOAD = "old_bulb" if "S04" in a.task else "fresh_bulb"
# the fresh bulb's seat in the right wrist_yaw_link frame (measured in S10 after its settle event; the same
# numbers the clip's bulb physics test used)
_BULB_P = torch.tensor([[0.1192, 0.0540, -0.1310]], device=base.device)
_BULB_Q = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]], device=base.device)


def bulb_state():
    """(mm the bulb is from its seat in the right hand, N hardest squeeze by a hand link)."""
    from isaaclab.utils.math import quat_apply as _qa  # noqa: E402

    _r = base.scene["robot"]
    _i = _r.body_names.index("right_wrist_yaw_link")
    _wp, _wq = _r.data.body_link_pos_w[0:1, _i], _r.data.body_link_quat_w[0:1, _i]
    _off = float((base.scene[_PAYLOAD].data.root_link_pos_w[0:1] - (_wp + _qa(_wq, _BULB_P))).norm()) * 1000
    try:
        _g = float(base.scene.sensors["grip_contact"].data.force_matrix_w[0].norm(dim=-1).max())
        if "grip_contact_left" in base.scene.sensors.keys():  # the crush gate watches both hands
            _g = max(_g, float(base.scene.sensors["grip_contact_left"].data.force_matrix_w[0].norm(dim=-1).max()))
    except Exception:
        _g = float("nan")
    return _off, _g


def apply_rsi() -> None:
    """Write the reference's frame-0 state onto the robot (LadderMan's reference state init).

    Mirrors `RobotTracking.sample_init`: root link pose, root com velocity, and the 29 mapped
    joint positions. Joint velocity is the clip's own forward difference at 50 Hz rather than
    zero, so the robot is handed the reference's motion as well as its pose. The hand joints are
    left at their spawn values -- they are not in the clip, and j_fx addresses only the 29.

    Must run AFTER env.reset() (which stages the benchmark spawn) and BEFORE
    obs_builder.reset() (which seeds the history buffers from the live state).
    """
    rob = base.scene["robot"]
    ob = obs_builder
    t0 = ob.t
    root_p = ob.ref_body_pos[t0][:, ob.root_mo]
    root_q = ob.ref_body_quat[t0][:, ob.root_mo]
    lin = ob.ref_body_linvel[t0][:, ob.root_mo]
    ang = ob.ref_body_angvel[t0][:, ob.root_mo]
    rob.write_root_link_pose_to_sim(torch.cat([root_p, root_q], dim=-1))
    rob.write_root_com_velocity_to_sim(torch.cat([lin, ang], dim=-1))
    q = ob.ref_joint_pos[t0]
    # The velocity is the CLIP's, taken before the pose noise is added. Until 2026-11-22 it was taken after,
    # as (next reference pose - noisy pose) * 50, which handed every joint a velocity of -noise * 50: up to
    # 1.5 rad/s at --rsi_noise 0.03. Measured in S10: the right wrist moving at 1.6 m/s on the first step,
    # which threw the bulb out of the hand within 5 steps. Every earlier --rsi_noise run carried that kick.
    q_next = ob.ref_joint_pos[torch.clamp(t0 + 1, max=ob.motion_len - 1)]
    qd = (q_next - q) * 50.0
    if a.rsi_noise > 0:
        q = q + (torch.rand_like(q) * 2 - 1) * a.rsi_noise
    rob.write_joint_state_to_sim(q, qd, joint_ids=ob.j_fx)
    if a.step_ladder:
        _a = torch.arange(len(rob.joint_names), device=base.device)
        _f = _a[~torch.isin(_a, ob.j_fx)]
        if _f.numel():
            _z = torch.zeros(base.num_envs, _f.numel(), device=base.device)
            rob.write_joint_state_to_sim(_z, _z, joint_ids=_f)
        if a.right_curl is not None:
            from fiatlux_task.poses import hand_cup_dex3  # noqa: E402

            # Staged in the benchmark's OWN cup, and the bulb seated on the hand as it actually is after the
            # staging noise -- not pre-curled tighter and not on the reference's wrist: either leaves the
            # fingers inside the glass (first try: thrown out in 5 steps or squeezed past 100 N in 3). The
            # tighter curl is reached over the first steps of the run, as the clip's bulb physics test did.
            _cup = hand_cup_dex3()
            _ci = [rob.joint_names.index(k) for k in _cup]
            _cv = torch.tensor([[_cup[k] for k in _cup]], device=base.device).repeat(base.num_envs, 1)
            rob.write_joint_state_to_sim(_cv, torch.zeros_like(_cv), joint_ids=_ci)
            base.sim.forward()
            base.scene.update(0.0)
            _wi = rob.body_names.index("right_wrist_yaw_link")
            _wp, _wq = rob.data.body_link_pos_w[:, _wi], rob.data.body_link_quat_w[:, _wi]
            _bulb = base.scene[_PAYLOAD]
            _bulb.write_root_pose_to_sim(
                torch.cat(
                    [_wp + quat_apply(_wq, _BULB_P.expand_as(_wp)), quat_mul(_wq, _BULB_Q.expand_as(_wq))], dim=-1
                )
            )
            _bulb.write_root_velocity_to_sim(torch.zeros(base.num_envs, 6, device=base.device))


if os.environ.get("FX_LADDER_INFO"):
    _L = base.scene["ladder"]
    _v = _L.root_physx_view
    _com = _v.get_coms()[0].flatten().tolist()
    print(
        f"[LADINF] mass {float(_v.get_masses().sum()):.2f} kg; centre of mass in the ladder's own frame (x across, y climb direction, z up): "
        f"{[round(v, 3) for v in _com[:3]]}; inertia diag {[round(float(v), 3) for v in _v.get_inertias()[0].flatten()[[0, 4, 8]].tolist()]}"
    )
    print(
        f"[LADINF] root at rest {[round(float(v), 3) for v in _L.data.root_pos_w[0].tolist()]}; clip-frame x of the frame origin {-0.1996:+.4f} (ladder y = clip x + 0.1996)"
    )
if a.dump_spawn:
    import json as _json  # noqa: E402

    _rb = base.scene["robot"]
    for _ in range(int(os.environ.get("FX_SPAWN_SETTLE_STEPS", "0"))):
        env.step(torch.zeros(base.num_envs, len(_rb.joint_names), device=base.device))
    _p, _q = obs_builder.to_clip(_rb.data.root_pos_w[:1], _rb.data.root_quat_w[:1])
    _jp = _rb.data.joint_pos[0, obs_builder.j_fx]
    _out = {
        "task": a.task,
        "layout_seed": a.layout_seed,
        "seed": a.seed,
        "robot": a.robot,
        "root_pos_clip": [round(float(v), 5) for v in _p[0]],
        "root_quat_clip": [round(float(v), 6) for v in _q[0]],
        "joint_pos": {n: round(float(v), 5) for n, v in zip(obs_builder.lm_joint_names, _jp)},
    }
    pathlib.Path(a.dump_spawn).write_text(_json.dumps(_out, indent=1))
    print(f"[SPAWN ] root in the clip's frame {_out['root_pos_clip']} quat {_out['root_quat_clip']}")
    print(
        "[SPAWN ] nonzero joints (deg): "
        + ", ".join(
            f"{n.replace('_joint', '')} {float(torch.rad2deg(v)):.0f}"
            for n, v in zip(obs_builder.lm_joint_names, _jp)
            if abs(float(v)) > 0.01
        )
    )
    env.close()
    app.close()
    raise SystemExit(0)
if a.rsi:
    apply_rsi()
    obs_builder.reset()  # the history buffers were seeded from the benchmark spawn pose above
    print(
        "[RSI   ] staged in the reference frame-0 state (root pose+vel, 29 joints). "
        "The [ALIGN ] line below should now read ~0 -- that is the check this flag worked."
    )

if a.lm_gains:
    apply_lm_gains()
    _names = list(base.scene["robot"].joint_names)
    _show = [
        n
        for n in (
            "left_hip_pitch_joint",
            "left_knee_joint",
            "waist_pitch_joint",
            "left_ankle_pitch_joint",
            "left_shoulder_pitch_joint",
        )
        if n in _names
    ]
    print("[GAINS ] running LadderMan PD gains (armature unchanged):")
    for n in _show:
        i = _names.index(n)
        j = (obs_builder.j_fx == i).nonzero()
        if len(j):
            print(
                f"         {n:28s} kp {float(obs_builder.lm_kp[int(j[0])]):7.2f}  "
                f"kd {float(obs_builder.lm_kd[int(j[0])]):6.3f}"
            )

# The frame-0 tracking error, measured rather than assumed. The reference is anchored to the
# ladder (rung 0 in its local frame), so wherever the robot is staged, THIS is the offset the
# policy wakes up holding -- and it is the quantity `priv.ref_root_pos_future_b` feeds the net.
# Read without calling update(): update() pushes the current state into the history buffers, and
# doing that twice at t=0 would double the first sample in `joint_pos_history`.
_rob = base.scene["robot"].data
_ref0 = obs_builder.ref_body_pos[obs_builder.t][:, obs_builder.root_mo]  # [N,3] world
_d_b = quat_apply_inverse(_rob.root_quat_w, _ref0 - _rob.root_pos_w)[0]
_lad = base.scene["ladder"].data.root_pos_w[0]
print(
    f"[ALIGN ] robot root {[round(v, 3) for v in _rob.root_pos_w[0].tolist()]}, "
    f"standoff {float(((_rob.root_pos_w[0, :2] - _lad[:2]) ** 2).sum().sqrt()):.3f} m"
)
print(
    f"[ALIGN ] reference root at t=0 is {float(_d_b[0]):+.3f} m forward, "
    f"{float(_d_b[1]):+.3f} m left, {float(_d_b[2]):+.3f} m up of the robot "
    f"(forward > 0 means the robot is staged BEHIND where the clip starts)"
)

_all = torch.arange(len(base.scene["robot"].joint_names), device=base.device)
_fing = _all[~torch.isin(_all, obs_builder.j_fx)]
print(
    f"[HANDS ] {_fing.numel()} finger joints outside the clip; spawn angles (deg): "
    + ", ".join(f"{float(torch.rad2deg(v)):.0f}" for v in base.scene["robot"].data.default_joint_pos[0, _fing])
)
if os.environ.get("FX_DIAG_LEFT_FINGER_KP"):
    # DIAGNOSTIC ONLY, never a fix: stiffen the LEFT hand's finger drives so the open hand behaves like the
    # trainer's one-piece hand, to test whether the folding fingers are what fails the one-handed mount.
    _rbd = base.scene["robot"]
    _lfj = [j for j, n in enumerate(_rbd.joint_names) if n.startswith("left_hand_")]
    _kp = float(os.environ["FX_DIAG_LEFT_FINGER_KP"])
    _rbd.write_joint_stiffness_to_sim(torch.full((1, len(_lfj)), _kp, device=base.device), joint_ids=_lfj)
    _rbd.write_joint_damping_to_sim(torch.full((1, len(_lfj)), _kp / 20.0, device=base.device), joint_ids=_lfj)
    _rbd.write_joint_effort_limit_to_sim(torch.full((1, len(_lfj)), 5.0, device=base.device), joint_ids=_lfj)
    print(
        f"[DIAG  ] left finger drives stiffened to kp {_kp} (benchmark 1.5), effort 5 N m (benchmark 0.1): NOT the benchmark"
    )
_vw = None
if a.video:
    import imageio.v2 as _imageio  # noqa: E402

    _vc = base.scene["video_cam"]
    _ll = base.scene["ladder"].data.root_pos_w[0]
    _eye = list(a.cam_eye)
    if a.cam_ladder is not None:  # an offset in the LADDER's own frame, so every room gets the same view
        from isaaclab.utils.math import quat_apply as _qap  # noqa: E402

        # The first of: the asked offset, its mirror to the ladder's other side, then both again at 3/4 and 1/2 the
        # distance, that keeps the camera inside the room (wall span x [-4.52, 4.52], y [-3.4, 4.86], 0.25 m inset).
        _o = base.scene.env_origins[0]
        dx, dy, dz = a.cam_ladder
        _eye = None
        for k in (1.0, 0.75, 0.5):
            for sx in (1.0, -1.0):
                _off = torch.tensor([[sx * dx * k, dy * k, dz]], dtype=torch.float32, device=base.device)
                _e = (_ll[None] + _qap(base.scene["ladder"].data.root_quat_w[0:1], _off))[0]
                _r = (_e - _o).tolist()
                if -4.27 < _r[0] < 4.27 and -3.15 < _r[1] < 4.61:
                    _eye = _e.tolist()
                    break
            if _eye is not None:
                break
        if _eye is None:
            _eye = (
                _ll[None]
                + _qap(base.scene["ladder"].data.root_quat_w[0:1], torch.tensor([[dx, dy, dz]], device=base.device))
            )[0].tolist()
        print(f"[CAMERA] eye {[round(v, 2) for v in _eye]} (ladder-frame offset {a.cam_ladder})")
    _vc.set_world_poses_from_view(
        torch.tensor([_eye], dtype=torch.float32, device=base.device),
        torch.tensor([[float(_ll[0]), float(_ll[1]), float(_ll[2]) + a.cam_look_z]], device=base.device),
    )
    _vw = _imageio.get_writer(a.video, fps=50, quality=7)
if a.right_curl is not None:
    from fiatlux_task.poses import hand_cup_dex3  # noqa: E402

    _cupd = hand_cup_dex3(a.right_curl)
    _cup_i = [base.scene["robot"].joint_names.index(k) for k in _cupd]
    if os.environ.get("FX_HAND_DIAG"):  # once: what the bulb and the right hand are made of
        import omni.usd  # noqa: E402
        from pxr import UsdPhysics, UsdShade  # noqa: E402

        _stage = omni.usd.get_context().get_stage()

        def _mat_of(prim):
            for pr in (
                [prim] + list(prim.GetAllChildren()) + [c for ch in prim.GetAllChildren() for c in ch.GetAllChildren()]
            ):
                mat, _ = UsdShade.MaterialBindingAPI(pr).ComputeBoundMaterial("physics")
                if mat:
                    api = UsdPhysics.MaterialAPI(mat.GetPrim())
                    return f"{mat.GetPath()} static {api.GetStaticFrictionAttr().Get()} dynamic {api.GetDynamicFrictionAttr().Get()} restitution {api.GetRestitutionAttr().Get()} (bound on {pr.GetPath().name})"
            return "no physics material bound -> PhysX default (static 0.5, dynamic 0.5)"

        _bprim = _stage.GetPrimAtPath(base.scene[_PAYLOAD].root_physx_view.prim_paths[0])
        print(
            f"[DIAG  ] bulb {_bprim.GetPath()}: mass {float(base.scene[_PAYLOAD].data.default_mass[0].sum()):.3f} kg; material: {_mat_of(_bprim)}",
            flush=True,
        )
        _rp = base.scene["robot"].root_physx_view.link_paths[0]
        for _ln in (
            "right_hand_palm_link",
            "right_hand_thumb_2_link",
            "right_hand_index_1_link",
            "right_hand_middle_1_link",
            "right_wrist_yaw_link",
        ):
            _lp = [x for x in _rp if x.endswith("/" + _ln)]
            if _lp:
                print(f"[DIAG  ] {_ln}: material: {_mat_of(_stage.GetPrimAtPath(_lp[0]))}", flush=True)
        _rbd = base.scene["robot"]
        print(
            f"[DIAG  ] right finger drives: stiffness {[round(float(v), 2) for v in _rbd.data.joint_stiffness[0, _cup_i]]}, damping "
            f"{[round(float(v), 3) for v in _rbd.data.joint_damping[0, _cup_i]]}, effort limit {[round(float(v), 2) for v in _rbd.data.joint_effort_limits[0, _cup_i]]}",
            flush=True,
        )
    _cup_v = torch.tensor([[_cupd[k] for k in _cupd]], device=base.device)
    _cup_0 = torch.tensor([[hand_cup_dex3()[k] for k in _cupd]], device=base.device)
    print(
        f"[BULB  ] right hand holds the cup at curl {a.right_curl:.3f} (benchmark's own 0.667); bulb seated in the hand at staging"
    )
_bulb_log = {"off_max": 0.0, "grip_max": 0.0, "off_last": 0.0, "lost_at": None}


def _grip_step(bg: float) -> None:
    """--grip_band: one step of the ACTIVE grip, in the walk and in the climb. Curl up while the hardest hand-on-bulb
    force is under LO (FX_GRIP_UP rad/step, default 0.005, to at most FX_GRIP_CURL_MAX, default 1.0), down by 0.02 while
    it is over HI (to no less than the benchmark's 0.667). Sets the right hand's cup target (_cup_v) for the next step."""
    global _cup_v
    if a.grip_band is None or bg != bg:
        return
    _curl = _bulb_log.setdefault("curl", float(a.right_curl))
    if bg < a.grip_band[0]:
        _curl = min(
            float(os.environ.get("FX_GRIP_CURL_MAX", "1.0")), _curl + float(os.environ.get("FX_GRIP_UP", "0.005"))
        )
    elif bg > a.grip_band[1]:
        _curl = max(0.667, _curl - 0.02)
    if _curl != _bulb_log["curl"]:
        _bulb_log["curl"] = _curl
        _cc = hand_cup_dex3(_curl)
        _cup_v = torch.tensor([[_cc[k] for k in _cupd]], device=base.device)
    _bulb_log["curl_min"] = min(_bulb_log.get("curl_min", 9.0), _curl)
    _bulb_log["curl_max"] = max(_bulb_log.get("curl_max", 0.0), _curl)


gate_hits = 0
best = {}
steps = 0
walk_steps = 0


def _lidar_dump():
    """FX_LIDAR_DUMP=<npz>: every FX_LIDAR_EVERY-th step, the head lidar's hits (world), the sensor pose, and the TRUE
    ladder and robot poses (the truth is only for building/grading the ladder estimator, never a policy input)."""
    _p = os.environ.get("FX_LIDAR_DUMP")
    if not _p or "mid360_lidar" not in base.scene.keys():
        return
    import numpy as _np

    _st = globals().setdefault("_lidar_rec", {"n": 0, "rows": {}})
    _st["n"] += 1
    if _st["n"] % int(os.environ.get("FX_LIDAR_EVERY", "5")):
        return
    _ld, _r, _l = base.scene["mid360_lidar"].data, base.scene["robot"].data, base.scene["ladder"].data
    for _k, _v in (("hits_w", _ld.ray_hits_w[0]), ("sensor_pos", _ld.pos_w[0]), ("sensor_quat", _ld.quat_w[0]),
                   ("ladder_pos", _l.root_pos_w[0]), ("ladder_quat", _l.root_quat_w[0]),
                   ("root_pos", _r.root_pos_w[0]), ("root_quat", _r.root_quat_w[0])):  # fmt: skip
        _st["rows"].setdefault(_k, []).append(_v.detach().float().cpu().numpy())
    _st["rows"].setdefault("step", []).append(_np.array(_st["n"]))
    if len(_st["rows"]["step"]) % 20 == 0:
        _np.savez_compressed(_p, **{k: _np.stack(v) for k, v in _st["rows"].items()})


# the climbing spot's distance from the ladder's root on the climbing line: S10's own spawn (= the clip's first frame,
# where the climb expert starts) stands 0.83-0.87 m out, but S09's arrival gate needs < 0.85 m, so 0.81 m: inside S09
# with 4 cm to spare and 2-6 cm from the expert's start (was 0.77 m: 6-10 cm off before any steering error)
_SPOT = 0.81


def _sw_ladder_update(st) -> None:
    """One head-lidar scan into the steering layer's ladder tracker -> st["est"] (sonic_torch.ladder_features layout).
    Inputs: hits relative to the sensor, the sensor's roll/pitch, pelvis->sensor kinematics, odometry (sim: exact)."""
    from ladder_lidar import level_points, to_features
    from ladder_lidar import yaw_of as _ly

    sd, rd = base.scene["mid360_lidar"].data, base.scene["robot"].data
    g = lambda v: v[0].detach().cpu().double().numpy()  # noqa: E731
    _sq = g(
        sd.quat_w
    )  # odometry: the sensor's pose in the robot's odometry frame (sim: its world pose -- exact, no drift)
    e = st["lad"].update(
        level_points(g(sd.ray_hits_w), g(sd.pos_w), _sq), odom=(g(sd.pos_w)[0], g(sd.pos_w)[1], float(_ly(_sq)))
    )
    if e is not None:
        st["est"] = to_features(e, g(sd.pos_w), g(sd.quat_w), g(rd.root_pos_w), g(rd.root_quat_w))


def _zoh_token(tok):
    """FX_TOKEN_HZ=<hz> (e.g. 30): the decoder sees a NEW token only on that rate's grid and holds it in between --
    Psi-0's runtime (psi0/chain_psi0_policy.chunk_row) plays its 30 Hz action rows onto the 50 Hz ticks the same way, so this
    asks whether the walk/climb survive Psi-0's token rate. One tick per decoder call, walk and climb alike. Unset: as is."""
    hz = float(os.environ.get("FX_TOKEN_HZ", "0") or 0)
    k = globals().get("_tok_k", 0)
    globals()["_tok_k"] = k + 1
    if hz <= 0:
        return tok
    j = int(k * hz / 50.0)
    if globals().get("_tok_j") != j:
        globals()["_tok_j"], globals()["_tok_hold"] = j, tok
        if k == 0:
            print(
                f"[TOKHZ ] decoder tokens held on a {hz:g} Hz grid (zero-order hold onto the 50 Hz ticks)", flush=True
            )
    return globals()["_tok_hold"]


def _spin_dir(err: float, turn: float) -> float:
    """FX_TURN_LEFTWAY=<rad> (UNDER TEST): a turn IN PLACE that needs more than <rad> to the RIGHT goes LEFT the long way.
    RE500 turns in place at +1.15 rad/s to the left and -0.29 rad/s to the right (11% of right-turn steps turn the wrong
    way; turncap_check bags, 2026-12-05), so past ~72 deg (0.29 * 2pi / 1.44 = 1.27 rad) the long way round is faster,
    and the slow right turn drifted the body off the pre-spot and started the approach over. Off by default."""
    _lw = float(os.environ.get("FX_TURN_LEFTWAY", "0") or 0)
    return 0.9 if _lw > 0 and err < -_lw else turn


def _spin_cmd(err: float, turn: float):
    """FX_TURN_ARC=<rad> (UNDER TEST): a turn in place needing more than <rad> to the RIGHT is walked as a forward+right
    ARC instead ([1.0, 0, -0.9]: the takes' forward+turn rows). RE500 turns right IN PLACE at -0.08..-0.16 rad/s with
    23-33% of steps the wrong way, but forward+right at -0.79..-0.85 rad/s, 0% wrong (turnprac_P1, 2026-12-05); radius
    ~0.8 m. Not used once stepping in (it would walk into the ladder). Off by default: the plain turn in place."""
    import numpy as _np

    _arc = float(os.environ.get("FX_TURN_ARC", "0") or 0)
    if _arc > 0 and err < -_arc:
        globals()["_arc_n"] = globals().get("_arc_n", 0) + 1
        if globals()["_arc_n"] % 50 == 1:
            print(
                f"[SWALK ] right turn of {_np.degrees(-err):.0f} deg walked as an ARC (arc steps so far {globals()['_arc_n']})",
                flush=True,
            )
        return _np.array([1.0, 0.0, -0.9])
    return _np.array([0.0, 0.0, _spin_dir(err, turn)])


def _sonic_walk_action(t: int, base_act: torch.Tensor) -> torch.Tensor:
    """Steering layer (stand-in for the high-level policy) + fine-tuned SONIC: privilege-free.
    1. where is the climbing spot? the head-lidar ladder estimate (ladder_lidar.py), the spot _SPOT (0.81 m) out on the step
       side, facing the ladder; 2. walk command toward it (proportional, the teleop's limits); 3. motion matching:
    play the VR-take segment whose operator command and leg pose fit best (re-chosen every 10 steps, or when the
    command changes); 4. SONIC turns that segment's token into body joints; fingers from the same take rows."""
    import numpy as _np

    st = globals().get("_sw")
    if st is None:
        from fiatlux_task.groot import SonicDecoder
        from ladder_lidar import LadderLidar
        from sonic_torch import SonicDecoderNet

        db = dict(_np.load(a.walk_db))
        ck = torch.load(a.sonic_student, map_location="cpu", weights_only=False)
        net = SonicDecoderNet(int(ck.get("extra", 0)))  # extra 5 = a ladder-input SONIC: fed the HEAD-LIDAR estimate
        net.load_state_dict(ck["state_dict"])
        net.eval()

        class _TS:
            def run(self, _o, feed):
                x = torch.as_tensor(next(iter(feed.values())))
                if net.extra == 5 + 12:  # HIDDEN-INFORMATION TEST: 12 simulator-state oracle inputs before the ladder
                    from sonic_torch import oracle_from_scene  # noqa: E402

                    x = torch.cat([x, torch.as_tensor(oracle_from_scene(base), dtype=x.dtype)], 1)
                if net.extra:  # PRIVILEGE-FREE: the steering layer's own head-lidar tracker, the same one it walks by
                    s = globals()["_sw"]
                    s["walk_call"] = bool(
                        s.get("fresh")
                    )  # True = the walk layer ran this step (practice log: walk only)
                    if not s.get("fresh"):  # after the hand-over the walk layer no longer runs: update it here
                        _sw_ladder_update(s)
                    s["fresh"] = False
                    lf = s["est"] if s["est"] is not None else _np.array([0.85, 0.0, -0.79, 0.0, 1.0])  # nominal spawn
                    globals()["_sonic_extra"] = _np.asarray(lf, dtype=_np.float32).reshape(
                        -1
                    )  # the bag's sonic_ladder_est
                    x = torch.cat([x, torch.as_tensor(lf[None], dtype=x.dtype)], 1)
                with torch.no_grad():
                    y = net(x).numpy()
                    _pr = globals().get("_prac")
                    if (
                        _pr is not None and net.extra == 5 and s.get("walk_call")
                    ):  # WALK PRACTICE LOG (FX_PRACTICE_LOG):
                        # the state this decoder actually visits mid-walk, labelled with the teacher decoder's action there
                        _pr["X"].append(x[0].numpy().copy())
                        _pr["Y"].append(_pr["net"](x)[0].numpy().copy())
                        _pr["S"].append(y[0].copy())
                        _pr["C"].append(_np.asarray(s["cmd"], _np.float32).copy())
                        if (
                            len(_pr["X"]) % int(os.environ.get("FX_PRACTICE_EVERY", "100")) == 0
                        ):  # FX_PRACTICE_EVERY: short runs (start rows) save often
                            _n = len(_pr["X"])
                            _np.savez(
                                _pr["path"],
                                X=_np.stack(_pr["X"]),
                                Y=_np.stack(_pr["Y"]),
                                S=_np.stack(_pr["S"]),
                                CMD=_np.stack(_pr["C"]),
                                T=_np.zeros(_n, int),
                                NAME=_np.array([_pr["name"]] * _n),
                            )
                    return [y]

        if os.environ.get(
            "FX_PRACTICE_LOG"
        ):  # off by default; FX_PRACTICE_TEACHER = the decoder that labels the states
            _tck = torch.load(os.environ["FX_PRACTICE_TEACHER"], map_location="cpu", weights_only=False)
            _tn = SonicDecoderNet(int(_tck.get("extra", 0)))
            _tn.load_state_dict(_tck["state_dict"])
            _tn.eval()
            assert _tn.extra == 5, "the practice teacher must take the same 5 ladder inputs"
            globals()["_prac"] = {
                "net": _tn,
                "path": os.environ["FX_PRACTICE_LOG"],
                "name": os.path.basename(a.out.rstrip("/")),
                "X": [],
                "Y": [],
                "S": [],
                "C": [],
            }
            print(
                f"[SWALK ] WALK PRACTICE LOG -> {os.environ['FX_PRACTICE_LOG']}, labels from {os.environ['FX_PRACTICE_TEACHER']}",
                flush=True,
            )
        dec = SonicDecoder(base)
        dec._session = _TS()
        globals()["_dagger"] = {
            "dec": dec,
            "tok": torch.as_tensor(_np.load(a.sonic_tokens)["token"], device=base.device),
        }
        M = _np.load(a.ladder_model)
        rn = list(base.scene["robot"].joint_names)
        st = globals()["_sw"] = {
            "db": db, "lad": LadderLidar(M["points"], float(M["root_h"]), M["step_dir"]),
            "step_dir": M["step_dir"], "legs": [rn.index(j) for j in db["legs"]], "hands": torch.tensor([rn.index(j) for j in db["hand_names"]], device=base.device),
            "row": None, "cmd": _np.zeros(3), "est": None,
        }  # fmt: skip
        print(
            f"[SWALK ] steering layer: {len(db['cmd'])} take rows, lidar ladder estimate, SONIC {a.sonic_student}",
            flush=True,
        )
    _sw_ladder_update(st)
    st["fresh"] = True  # this step's estimate is in: the decoder call below must not update the tracker again
    if a.psi0:  # EVALUATION: the trained Psi-0 picks the token and the fingers; none of the steering below runs
        p = st.get("psi0")
        if p is None:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "psi0"))
            from chain_psi0_policy import INSTRUCTION, ChainPsi0

            p = st["psi0"] = ChainPsi0(base, a.psi0, a.psi0_instruction or INSTRUCTION, a.psi0_old_camera_order)
        _tok, _hand = p.step()
        globals()["_sonic_extra"] = None
        act = globals()["_dagger"]["dec"].step(base, _tok[None])
        _rd = base.scene["robot"].data
        _lim = _rd.soft_joint_pos_limits[0, p.hand_ids]
        act[:, p.hand_ids] = ((_hand.clamp(_lim[:, 0], _lim[:, 1]) - _rd.default_joint_pos[0, p.hand_ids]) / 0.5)[None]
        globals()["_sonic_rec"] = {
            "token": _tok.detach().cpu().numpy(),
            "phase": 0,
            "cmd": __import__("numpy").zeros(3, "float32"),
            "walk_row": -1,
            "ladder_est": globals().get("_sonic_extra"),
        }
        return act
    sd, rd = base.scene["mid360_lidar"].data, base.scene["robot"].data
    g = lambda v: v[0].detach().cpu().double().numpy()  # noqa: E731
    cmd = _np.zeros(3)
    path = globals().get("_sw_path")
    xy, yaw = (
        g(rd.root_pos_w)[:2],
        float(
            _np.arctan2(
                2 * (g(rd.root_quat_w)[0] * g(rd.root_quat_w)[3] + g(rd.root_quat_w)[1] * g(rd.root_quat_w)[2]),
                1 - 2 * (g(rd.root_quat_w)[2] ** 2 + g(rd.root_quat_w)[3] ** 2),
            )
        ),
    )
    if path and _np.linalg.norm(_np.array(path[-1]) - xy) > 1.0:
        # FLOOR-PLAN ROUTE (a known-map assumption, stated): pure pursuit on the planned path round the furniture
        # pure pursuit with a LOOK-AHEAD point on the route itself (0.6 m past the robot's projection), so the robot
        # is pulled back onto the line instead of cutting toward a far waypoint (drifting off a 3.8 m leg hit the crate)
        pts = [_np.array(xy, float)] + [_np.array(q, float) for q in path]
        best_i, best_d, best_p = 0, 1e9, pts[1]
        for i in range(1, len(pts) - 1):
            a0, b0 = pts[i], pts[i + 1]
            ab = b0 - a0
            u_ = float(_np.clip(_np.dot(xy - a0, ab) / max(_np.dot(ab, ab), 1e-9), 0.0, 1.0))
            pr = a0 + u_ * ab
            dd = float(_np.linalg.norm(pr - xy))
            if dd < best_d:
                best_i, best_d, best_p = i, dd, pr
        while len(path) > 1 and best_i > 1:  # segments already passed
            path.pop(0)
            best_i -= 1
        la, cur, look = 0.6, best_p, None
        for q in [_np.array(q, float) for q in path[best_i:]]:  # from the current segment's END onward
            seg = float(_np.linalg.norm(q - cur))
            if seg >= la:
                look = cur + (q - cur) * (la / max(seg, 1e-9))
                break
            la -= seg
            cur = q
        look = _np.array(path[-1], float) if look is None else look
        wx, wy = look - xy
        tx, ty = _np.cos(yaw) * wx + _np.sin(yaw) * wy, -_np.sin(yaw) * wx + _np.cos(yaw) * wy
        bear = float(_np.arctan2(ty, tx))
        cmd = _np.array(
            [
                _np.clip(0.8 * _np.hypot(tx, ty), 0.0, 0.6) * max(0.0, _np.cos(bear)),
                _np.clip(0.8 * ty, -0.3, 0.3),
                _np.clip(1.5 * bear, -0.8, 0.8),
            ]
        )
        if (
            abs(bear) > 1.0
        ):  # waypoint well to the side or behind: turn in place first (the takes hold turns, not crab-walks)
            cmd = _np.array([0.0, 0.0, _np.clip(1.5 * bear, -0.4, 0.4)])  # gently: a 0.8 rad/s spin flung the bulb
        if os.environ.get("FX_ROUTE_QUANT") == "1":  # UNDER TEST: only the moves the takes hold, as at the spot (full
            # forward, ~0.9 turns, standing). The blended command above (e.g. vx 0.58 vy 0.21 wz 0.38) is held by no take
            # row, so the nearest-command fallback picked diagonal side-step rows: a 6.6 token jump and a +1.69 rad/s
            # whip that crushed the bulb (walkgrip_check L0 s319, step 110-114, 2026-12-05)
            _tq = 0.0 if abs(bear) < 0.10 else 0.9 * float(_np.sign(bear))
            cmd = _spin_cmd(bear, _tq) if abs(bear) > 0.45 else _np.array([1.0, 0.0, _tq])
        _hc = float(os.environ.get("FX_HAND_CLEAR", "0") or 0)
        if _hc > 0 and globals().get("_sw_occd") is not None:
            # HAND CLEARANCE (UNDER TEST, demonstrator only -- same known floor plan as the route): the route keeps the
            # PELVIS 0.45 m off the furniture, but the carry hand reaches ~0.4 m forward-right of it, so an arc past the
            # table corner swept the bulb into the crate under it (t3tbl L0 s301, step 168; 16/16 earlier crushes at the
            # table). While the bulb hand is closer than FX_HAND_CLEAR m to anything solid, walk it straight AWAY (no
            # turn) -- the step-back / side-step moves the table-clearing VR takes hold -- with 0.10 m of hysteresis.
            _D, _x0, _y0, _res = globals()["_sw_occd"]
            _hb = (
                rd.body_names.index("right_hand_palm_link")
                if "right_hand_palm_link" in rd.body_names
                else rd.body_names.index("right_wrist_yaw_link")
            )
            _hp = rd.body_pos_w[0, _hb, :2].detach().cpu().double().numpy()
            _ix, _iy = int((_hp[0] - _x0) / _res), int((_hp[1] - _y0) / _res)
            if 1 <= _iy < _D.shape[0] - 1 and 1 <= _ix < _D.shape[1] - 1:
                _cl = float(_D[_iy, _ix])
                _on = st.get("hclr", False)
                _cap = int(os.environ.get("FX_HAND_CLEAR_MAX", "75"))  # one clearing lasts at most this many steps
                if _on and t - st.get("hclr_t0", t) >= _cap:
                    st["hclr"], st["hclr_cool"] = False, t + 50  # back on the route; no re-trigger for 1 s
                    print(
                        f"[SWALK ] step {t:4d}: clearing capped at {_cap} steps (hand {_cl:.2f} m); back on the route",
                        flush=True,
                    )
                elif (_cl < _hc and t >= st.get("hclr_cool", -1)) or (_on and _cl < _hc + 0.10):
                    _gw = _np.array(
                        [_D[_iy, _ix + 1] - _D[_iy, _ix - 1], _D[_iy + 1, _ix] - _D[_iy - 1, _ix]]
                    )  # world: away from solid
                    _gw = _gw / max(float(_np.linalg.norm(_gw)), 1e-6)
                    _gx, _gy = (
                        _np.cos(yaw) * _gw[0] + _np.sin(yaw) * _gw[1],
                        -_np.sin(yaw) * _gw[0] + _np.cos(yaw) * _gw[1],
                    )
                    # SNAP to a move the takes HOLD (walk_db_s10arms_tbl medians): the matcher compares commands by their
                    # largest axis, so a blended [-0.45, 0.3, 0] sat nearer the standing rows than the step-back rows and
                    # the robot froze beside the table (handclear_hc25, 2026-12-06)
                    _moves = _np.array(
                        [[-0.96, 0.0, 0.0], [0.0, 0.99, 0.0], [0.0, -0.95, 0.0], [-0.55, 0.84, 0.0], [0.43, 0.67, 0.0]]
                    )
                    _u = _moves[:, :2] / _np.linalg.norm(_moves[:, :2], axis=1, keepdims=True)
                    cmd = _moves[int(_np.argmax(_u @ _np.array([_gx, _gy])))].copy()
                    if not _on:
                        st["hclr_n"], st["hclr_t0"] = st.get("hclr_n", 0) + 1, t
                        print(
                            f"[SWALK ] step {t:4d}: bulb hand {_cl:.2f} m from furniture (< {_hc:.2f}): clearing it, cmd {_np.round(cmd, 2)}",
                            flush=True,
                        )
                    st["hclr"] = True
                elif _on:
                    st["hclr"], st["hclr_cool"] = False, t + 50
                    print(f"[SWALK ] step {t:4d}: bulb hand clear ({_cl:.2f} m); back on the route", flush=True)
        if t % 100 == 0:
            print(
                f"[SWALK ] step {t:4d}: following the floor-plan route, next waypoint {_np.hypot(tx, ty):.2f} m at {_np.degrees(bear):+.0f} deg; cmd {_np.round(cmd, 2)}",
                flush=True,
            )
    elif st["est"] is not None:
        lx, ly, _, sy, cy = st["est"]
        psi = _np.arctan2(sy, cy)
        u = _np.array(
            [
                _np.cos(psi) * st["step_dir"][0] - _np.sin(psi) * st["step_dir"][1],
                _np.sin(psi) * st["step_dir"][0] + _np.cos(psi) * st["step_dir"][1],
            ]
        )
        face = float(_np.arctan2(-u[1], -u[0]))  # heading that faces the ladder from the spot
        # SQUARE UP BACK FROM THE LADDER, THEN STEP IN: first a pre-spot 0.30 m further out on the climbing line, turn to
        # face the ladder there, then walk straight onto the spot. Turning AT the spot, ~0.8 m from the ladder, the bulb
        # hand caught the ladder's leg (D5 chain room 1: legs stepping, body still for 800 steps).
        if not st.get("stepin") and os.environ.get("FX_TEST_STEPIN") == "1":  # TEST ONLY: start in the step-in (with
            st["stepin"] = True  # --walk_from DX DY 0 this puts the robot squared up beside / short of the spot)
        # ON THE LINE BEFORE STEPPING IN: the robot's offset from the pre-spot, across (lat, + = its left facing the
        # ladder) and along (+ = further out) the climbing line. The step-in began anywhere within 0.20 m of the
        # pre-spot, so walk-ins started up to 20 cm off the line, had to steer sideways ~0.8 m from the ladder, and ended
        # with the spot BESIDE or BEHIND the robot, where no move the takes hold can reach it: 7 of 30 FINAL030 chains
        # stood until the hand-over timed out. Turning there to correct jams the bulb hand on the rail (sidefix_direct,
        # 2026-12-05), so the line-up happens HERE, 1.1 m out: within 5 cm across (relaxed to 10 cm after 4 tries).
        # the pre-spot: FX_PRESPOT m further out than the spot (default 0.30). The walk-in from it is the only stretch
        # where heading corrections can null sideways drift (a straight 0.30 m walk-in from standing drifted ~8 cm,
        # lineup_direct 2026-12-05), so a longer one is under test.
        _pre = float(os.environ.get("FX_PRESPOT", "0.30") or 0.30)
        # FX_SPOT_FWD=<m> (UNDER TEST, off by default): the spot (and the pre-spot with it) moved that much CLOSER to the
        # ladder than _SPOT. Hand-overs >= 13 cm closer than the task spawn climbed 9/13, the rest 4/32 (TBL/TL5/TL6/TBLRE
        # logs, 2026-12-06); the pilot got there by repeated forward pulses until the alignment timed out.
        _spot = _SPOT - float(os.environ.get("FX_SPOT_FWD", "0") or 0)
        _px, _py = lx + (_spot + _pre) * u[0], ly + (_spot + _pre) * u[1]
        # FX_SPOT_LAT=<m> (UNDER TEST): the climbing spot (and the line-up line) shifted sideways, + = the robot's left
        # facing the ladder. 185 hand-overs (DATA_KIT + TBL + TL): climb success 49-50% with the ladder's root >= 5 cm to
        # the robot's right, 11-13% within +-5 cm (the steering aims dead-centre) -- climbfail_features, 2026-12-06.
        _sl = float(os.environ.get("FX_SPOT_LAT", "0") or 0)
        _px, _py = _px + _sl * u[1], _py - _sl * u[0]
        lat, along = (
            float(_py * u[0] - _px * u[1]),
            float(-(_px * u[0] + _py * u[1])),
        )  # robot - pre-spot, on (left, out)
        _lat_tol = 0.05 if st.get("lineup_n", 0) < 4 else 0.10
        _v = float(_np.hypot(*g(rd.root_lin_vel_w)[:2]))
        _lineup = os.environ.get("FX_LINEUP", "1") != "0"  # FX_LINEUP=0: the pre-line-up rule (FINAL030), for A/Bs
        if not st.get("stepin") and not _lineup:  # old rule: within 20 cm of the pre-spot (any direction), facing
            st["stepin"] = bool(_np.hypot(_px, _py) < 0.20 and abs(face) < 0.12)
        if not st.get("stepin") and _lineup:
            st["stepin"] = bool(
                abs(lat) < _lat_tol and abs(along) < 0.20 and abs(face) < 0.12 and st.get("nudge", 0) <= t
            )
            if st["stepin"]:
                print(
                    f"[SWALK ] step {t:4d}: on the climbing line ({lat * 100:+.1f} cm across, {along * 100:+.1f} cm along the "
                    f"pre-spot, facing err {_np.degrees(face):+.0f} deg): stepping in",
                    flush=True,
                )
        back = 0.0 if st.get("stepin") else _pre
        tx, ty = (
            lx + (_spot + back) * u[0] + _sl * u[1],
            ly + (_spot + back) * u[1] - _sl * u[0],
        )  # the (pre-)spot, robot heading frame (FX_SPOT_LAT: shifted)
        if st.get("stepin") and st.get("test_shift"):  # FX_TEST_SPOT_SHIFT (test only): the spot moved sideways, along
            tx, ty = tx + st["test_shift"] * u[1], ty - st["test_shift"] * u[0]  # the robot's left facing the ladder
        dist, bear = float(_np.hypot(tx, ty)), float(_np.arctan2(ty, tx))
        # ONLY THE MOVES THE VR TAKES HOLD: forward at ~0.5 / 1.0 stick, turns at ~0.4 / 0.9 stick, standing; pure
        # side-steps are 63 of 4,634 rows (13 to the left), so a small side-step request matched "stand" or "turn" and
        # the robot never reached the spot. Unicycle with the takes' own command values: turn toward the target, walk
        # forward to it (heading held with the forward+turn rows), turn in place to face the ladder, walk straight in.
        # the takes hold SUSTAINED runs (>= 15 frames of one command) only for turns at ~0.9 stick, full forward and
        # standing (gentle 0.4 turns: 0-7 such rows, half forward: 0), so: full turns and full steps, stopped by deadbands
        _yr = float(g(rd.root_ang_vel_w)[2])

        def _turn(err):
            # FX_TURN_LEAD=<s> (UNDER TEST): stop turning once the heading error is smaller than what the CURRENT yaw rate
            # carries through in <s> seconds. The 0.10 rad deadband was tuned on RE500 (in-place full turns at a median
            # 0.41 rad/s); T3 turns at 0.80 rad/s and overshoots, so the robot circled the pre-spot until the walk timed
            # out (DATA_KIT_TBL L15 s402: facing err -121 -> +95 -> -117 deg; >= 3 line-up retries 18% -> 32% of runs).
            _db = 0.10
            _ld = float(os.environ.get("FX_TURN_LEAD", "0") or 0)
            if _ld > 0 and _yr * err > 0:  # already turning toward the target: brake early by the coast-through
                _db = max(_db, _ld * abs(_yr))
            return 0.0 if abs(err) < _db else 0.9 * float(_np.sign(err))

        def _spin(err):  # a turn IN PLACE (no forward): see _spin_dir
            return _spin_dir(err, _turn(err))

        def _fwd_n(
            d,
        ):  # FX_PULSE_SCALE=1 (UNDER TEST): a forward pulse sized to the gap, 4-10 steps (~1 step per cm). The
            # 10-step pulse carries ~9 cm (+3 cm drift right; SIDENUDGE2/3 bags) and overshot a 5-8 cm gap, leaving the spot
            # BEHIND the robot, where only the back / left moves reach and those do not work (TL4 L6 s402, L13 s404: S09
            # passed, stuck 0.17-0.28 m off with the spot at +130 deg).
            return int(min(10, max(4, round(d * 100)))) if os.environ.get("FX_PULSE_SCALE") == "1" else 10

        _hold = (
            os.environ.get("FX_HANDOVER_HOLD") == "1"
            and globals().get("_s09_passed")
            and st.get("stepin")
            and dist < float(os.environ.get("FX_HANDOVER_TOL", "0.15") or 0.15)
            and abs(face) < 0.12
        )
        if _hold and st.get("nudge", 0) <= t:
            # FX_HANDOVER_HOLD=1 (UNDER TEST): S09 has passed and the robot is within the hand-over tolerance -> STAND STILL
            # so FX_HANDOVER_SETTLE can count. Otherwise v3's nudge fires each time the body comes to rest (> 4 cm off):
            # TL4 L3 s402 sat 1-7 cm from the spot, side-stepping every ~60 steps, never 25 still steps, no hand-over.
            cmd = _np.zeros(3)
            if not st.get("hold_said"):
                st["hold_said"] = True
                print(
                    f"[SWALK ] step {t:4d}: S09 passed, {dist * 100:.0f} cm from the spot: holding still for the hand-over",
                    flush=True,
                )
        elif st.get("stepin"):  # stop ~0.22 m short: a full step carried 0.5 m past the stop command (into the ladder)
            if st.get("nudge", 0) > t:  # a short forward pulse is still running
                cmd = _np.array([1.0, 0.0, 0.0])
            elif os.environ.get("FX_WALKIN") == "line" and float(-(tx * u[0] + ty * u[1])) > 0.22 and abs(face) < 0.35:
                # FX_WALKIN=line (under test): steer at a point ON THE CLIMBING LINE 0.25 m ahead (pure pursuit), not at
                # the spot itself. Aimed at the spot, sideways drift barely moves its bearing until the last step, so the
                # walk-in ended 8-19 cm beside it (lineup_direct, 2026-12-05); aimed along the line, 5 cm of drift is
                # already an 11 deg heading error and is turned out on the way in.
                _a = float(-(tx * u[0] + ty * u[1]))  # how far out along the line the robot still is from the spot
                _lx, _ly = tx + (_a - 0.25) * u[0], ty + (_a - 0.25) * u[1]
                cmd = _np.array([1.0, 0.0, _turn(float(_np.arctan2(_ly, _lx)))])
            elif os.environ.get("FX_WALKIN") != "line" and dist > 0.22 and abs(face) < 0.25 and abs(bear) < 1.0:
                # walk in steering at the SPOT (sideways drift is corrected on the way in, not left for the hand-over)
                cmd = _np.array([1.0, 0.0, _turn(bear)])
            elif dist > 0.04 and abs(face) < 0.10 and abs(bear) < 0.35 and _v < 0.05:
                # stopped short (outside S09's 0.85 m radius: no hand-over, room 1 stood 0.20 m out for 1800 steps):
                # one short forward pulse, then stop and look again. Only with the spot AHEAD (< 20 deg): at +60 deg the
                # pulse carried the robot past it, leaving the spot beside it (L15 s301, 2026-12-05).
                st["nudge"], st["nudge_cmd"] = t + _fwd_n(dist), _np.array([1.0, 0.0, 0.0])
                cmd = _np.array([1.0, 0.0, 0.0])
            elif (
                os.environ.get("FX_SIDE_NUDGE") == "1"
                and 0.04 < dist < 0.30
                and abs(face) < 0.10
                and 0.35 <= abs(bear) <= 2.8
                and _v < 0.05
            ):
                # UNDER TEST: stopped with the spot BESIDE it (> 20 deg off the nose) -- the forward pulse is refused there
                # and the spin only re-squares, so the robot stood 7-15 cm off the spawn for the rest of the run with S09's
                # base_near false (its radius is exactly the spawn's distance; DATA_KIT_TBL L1/L3/L4/L7 s402, 2026-12-06).
                # One short SIDE step toward it (the takes' side-step rows), then stop and look again.
                # v2: the move follows where the spot IS in the robot frame -- mostly sideways: side step toward it; mostly
                # BEHIND (overshot): step back. v1 side-stepped at +124..+140 deg and carried the robot 23-43 cm off the
                # spawn before the hand-over (sidenudge_check, 3 hand-overs, 0 climbs).
                # v3: v2 stepped BACK whenever |tx| > |ty|, including a spot AHEAD at 20-45 deg -- the pilot's commonest
                # stuck pose (12 runs: 0.10-0.18 m short at 14-50 deg) -- moving the robot away from it (L1 s402, step back
                # at +34 deg). Now: mostly sideways -> side step; mostly ahead -> the forward pulse; mostly behind -> back.
                if abs(ty) >= abs(tx):
                    _sd, _nm = (
                        (_np.array([0.0, 0.99, 0.0]), "side step left")
                        if ty > 0
                        else (_np.array([0.0, -0.95, 0.0]), "side step right")
                    )
                elif tx > 0:
                    _sd, _nm = _np.array([1.0, 0.0, 0.0]), "forward pulse (spot ahead-beside)"
                else:
                    _sd, _nm = _np.array([-0.96, 0.0, 0.0]), "step back"
                st["nudge"], st["nudge_cmd"] = (
                    t + (_fwd_n(dist) if (tx > 0 and abs(tx) > abs(ty)) else (10 if abs(ty) >= abs(tx) else 8)),
                    _sd,
                )
                st["snudge_n"] = st.get("snudge_n", 0) + 1
                if st["snudge_n"] <= 8:
                    print(
                        f"[SWALK ] step {t:4d}: spot {dist:.2f} m away at {_np.degrees(bear):+.0f} deg (beside): {_nm}",
                        flush=True,
                    )
                cmd = _sd
            else:
                cmd = _np.array([0.0, 0.0, _spin(face)])
        elif st.get("nudge", 0) > t:  # a short forward (or FX_SIDE_NUDGE side) pulse is still running
            cmd = st.get("nudge_cmd", _np.array([1.0, 0.0, 0.0]))
        elif os.environ.get("FX_LINEUP_HOLO") == "1" and _lineup and dist <= 0.35:
            # UNDER TEST: near the pre-spot, FACE THE LADDER and close the offset with short side / forward / back steps.
            # Turning toward a point 0.13-0.32 m away swung its bearing +124 -> +73 -> +159 deg as the robot moved, so the
            # robot turned ~180 deg back and forth around it until the walk timed out (DATA_KIT_TL4 L4 s404: lined up at
            # step 2421, S09 passed at 2487, budget 2500; TL3 L6/L11 s402 the same). FX_TURN_LEAD did not help.
            if abs(face) > 0.12:
                cmd = _spin_cmd(face, _turn(face))
            elif (abs(lat) >= _lat_tol or abs(along) >= 0.20) and _v < 0.05:
                if abs(ty) >= abs(tx):
                    _hm, _hn = (
                        (_np.array([0.0, 0.99, 0.0]), "side step left")
                        if ty > 0
                        else (_np.array([0.0, -0.95, 0.0]), "side step right")
                    )
                elif tx > 0:
                    _hm, _hn = _np.array([1.0, 0.0, 0.0]), "forward"
                else:
                    _hm, _hn = _np.array([-0.96, 0.0, 0.0]), "step back"
                st["nudge"], st["nudge_cmd"], st["lineup_n"] = (
                    t + (8 if tx < 0 and abs(tx) > abs(ty) else 10),
                    _hm,
                    st.get("lineup_n", 0) + 1,
                )
                print(
                    f"[SWALK ] step {t:4d}: facing the ladder, off the line ({lat * 100:+.1f} cm across, {along * 100:+.1f} cm "
                    f"along): {_hn} (line-up {st['lineup_n']}{', tolerance now 10 cm' if st['lineup_n'] == 4 else ''})",
                    flush=True,
                )
                cmd = _hm
            else:
                cmd = _np.zeros(3)
        elif dist > (0.25 if _lineup else 0.15):
            cmd = _spin_cmd(bear, _turn(bear)) if abs(bear) > 0.45 else _np.array([1.0, 0.0, _turn(bear)])
        elif _lineup and abs(lat) >= _lat_tol or abs(along) >= 0.20:
            # near the pre-spot but off the line: turn toward the pre-spot, one short pulse, look again (a full step
            # carries ~0.5 m; the pulse is the same 10 steps as the step-in's nudge)
            if abs(bear) > 0.20:
                cmd = _spin_cmd(bear, _turn(bear))
            elif _v < 0.05:
                st["nudge"], st["lineup_n"] = t + 10, st.get("lineup_n", 0) + 1
                print(
                    f"[SWALK ] step {t:4d}: off the climbing line ({lat * 100:+.1f} cm across, {along * 100:+.1f} cm along): "
                    f"short step toward the pre-spot (line-up {st['lineup_n']}{', tolerance now 10 cm' if st['lineup_n'] == 4 else ''})",
                    flush=True,
                )
                cmd = _np.array([1.0, 0.0, 0.0])
        else:  # on the line at the pre-spot: turn in place to face the ladder (the step-in begins once within ~7 deg)
            cmd = _spin_cmd(face, _turn(face))
        # within the climb expert's own start randomisation (its training: root +-5 cm, yaw +-0.1 rad around the clip's
        # first frame): 6 cm and 5 deg. At 25 cm the hand-overs landed 4-40 cm off and no climb passed tread 1.
        st["aligned"] = bool(st.get("stepin")) and dist < 0.06 and abs(face) < 0.087
        # FX_HANDOVER_TOL=<m> (UNDER TEST): "near enough" once S09's own gate has passed (checked at the hand-over):
        # stepped in, standing, within <m> and 7 deg of the spot. 179 hand-overs (DATA_KIT + TBL): climb success 33% at
        # 0-30 mm off the spawn, 30% at 60-90, 18% at 90-150, 23% beyond -- the 6 cm alignment buys nothing measurable,
        # and waiting for it ran L7 s402 (SIDENUDGE3, S09 passed at step 1526) past the walk's 2500-step budget.
        _ht = float(os.environ.get("FX_HANDOVER_TOL", "0") or 0)
        st["near"] = bool(_ht > 0 and st.get("stepin") and dist < _ht and abs(face) < 0.12 and _v < 0.05)
        # FX_HANDOVER_SETTLE=<steps> (UNDER TEST): the hand-over also waits until the body has been STILL (< 0.05 m/s,
        # < 0.05 rad/s) for <steps> steps. Climb success 43% under 0.05 m/s at the hand-over vs 18% above 0.12; 60% under
        # 0.05 rad/s yaw rate vs 19% at 0.10-0.20 (185 hand-overs, climbfail_features 2026-12-06).
        st["still_n"] = st.get("still_n", 0) + 1 if (_v < 0.05 and abs(_yr) < 0.05) else 0
        _ts = float(os.environ.get("FX_TEST_SPOT_SHIFT", "0") or 0)  # TEST ONLY: on the first squared-up, move the spot
        if _ts and st["aligned"] and not st.get("test_shift"):  # sideways (m, + = robot's left facing the ladder),
            st["test_shift"], st["aligned"], st["nudge"] = (
                _ts,
                False,
                0,
            )  # recreating "spot beside the robot" (any running
            # forward pulse is cancelled, or it carries the robot past the moved spot); the climb then starts off
            print(
                f"[SWALK ] step {t:4d}: TEST: the spot moved {_ts * 100:+.0f} cm sideways (FX_TEST_SPOT_SHIFT)",
                flush=True,
            )
        if t % 100 == 0:
            print(
                f"[SWALK ] step {t:4d}: {'climbing spot' if st.get('stepin') else 'pre-spot'} {dist:.2f} m away, bearing {_np.degrees(bear):+.0f} deg, facing err {_np.degrees(face):+.0f} deg; cmd {_np.round(cmd, 2)}"
                f" | matched take cmd {_np.round(st['db']['cmd'][st['row']], 2) if st['row'] is not None else '-'}, pelvis"
                f" {_np.hypot(*g(rd.root_lin_vel_w)[:2]):.2f} m/s, yaw rate {g(rd.root_ang_vel_w)[2]:+.2f} rad/s",
                flush=True,
            )
    _wzmax = float(os.environ.get("FX_WZ_MAX", "0") or 0)  # UNDER TEST: turn cap on the MEASURED yaw rate: over it, the
    if _wzmax > 0 and abs(float(g(rd.root_ang_vel_w)[2])) > _wzmax and abs(cmd[2]) > 0:  # turn (and side-step) is
        cmd = _np.array([cmd[0], 0.0, 0.0])  # dropped until the body slows down, so a whip is not driven further
        st["wz_cap_n"] = st.get("wz_cap_n", 0) + 1
        if st["wz_cap_n"] in (1, 10, 100, 1000):
            print(
                f"[SWALK ] step {t:4d}: yaw rate {g(rd.root_ang_vel_w)[2]:+.2f} rad/s over the {_wzmax:g} cap: turn dropped "
                f"({st['wz_cap_n']} steps so far)",
                flush=True,
            )
    _stand = int(os.environ.get("FX_WALK_STAND", "0"))  # steering: STAND for the first N walk steps (zero command ->
    if (
        _stand and st.get("stand_n", 0) < _stand
    ):  # "stand" take rows), as an operator starts a walk from rest; the LadderMan-
        st["stand_n"] = st.get("stand_n", 0) + 1  # trained students jolt the pelvis (2.4 vs G1's 0.5-1.2 rad/s) on a
        cmd = _np.zeros(3)  # turn command straight from the spawn and shake the bulb out of the hand
    _tc = os.environ.get("FX_TEST_CMD")  # TEST ONLY: "vx,vy,wz" replaces the steering's command after the stand
    if _tc and st.get("stand_n", 0) >= _stand:
        cmd = _np.array([float(v) for v in _tc.split(",")])
    db, r = st["db"], st["row"]
    nxt = None if r is None else r + 1
    _nore = (
        os.environ.get("FX_TEST_NOREPICK") == "1"
    )  # TEST ONLY: play each run straight through (re-pick only at its end)
    if (nxt is None or nxt >= len(db["bag"]) or db["bag"][nxt] != db["bag"][r] or (t % 10 == 0 and not _nore)
            or _np.linalg.norm(cmd - st["cmd"]) > 0.3 or (_nore and st.get("run") is not None and st["run"][r] == 0)):  # fmt: skip
        q = g(rd.joint_pos)[st["legs"]]
        # COMMAND FIRST, THEN POSE: among the take rows whose operator command is within 0.15 of the request (the
        # nearest command if none is), the one whose leg pose is closest. A joint (command, pose) lookup let the pose
        # win once the live legs drifted off the takes: a turn-in-place request played walk-and-turn rows and the
        # robot circled away from the spot (D5 chain rooms 1/3).
        dc = _np.abs(db["cmd"] - cmd).max(1)
        if "run" not in st:  # rows left in the same take with (about) the same command: a row at the END of a turn has
            # a standing pose and won the pose match, then played "stand" (D5 chain room 3: 900 steps, 125 deg off)
            c_, b_, run = db["cmd"], db["bag"], _np.zeros(len(db["cmd"]), int)
            for i in range(len(c_) - 2, -1, -1):
                if b_[i + 1] == b_[i] and _np.abs(c_[i + 1] - c_[i]).max() <= 0.15:
                    run[i] = run[i + 1] + 1
            st["run"] = run
        ok = dc <= max(0.15, float(dc.min()))
        cand = _np.flatnonzero(ok & (st["run"] >= 15))
        cand = cand if len(cand) else _np.flatnonzero(ok)
        pick = int(cand[_np.argmin(_np.abs(db["legq"][cand] - q).sum(1))])
        # NO REWIND INSIDE THE RUN BEING PLAYED: the first frame of a turn run still has a standing pose, so the 10-step
        # re-match picked it again and again (right turns: take 10 row 592, every re-pick for 400 steps, yaw rate
        # -0.05 rad/s; turn_test 2026-12-05) and the robot replayed the turn's first 10 frames forever. When the pick
        # lies earlier in the same run that is playing, and the run has rows left, play on instead.
        if (r is not None and nxt is not None and nxt < len(db["bag"]) and db["bag"][pick] == db["bag"][r] and pick <= r
                and pick + st["run"][pick] >= r and st["run"][r] > 0 and _np.abs(db["cmd"][pick] - db["cmd"][r]).max() <= 0.15):  # fmt: skip
            pick = nxt
        nxt = pick
    if os.environ.get("FX_TEST_LOG") == "1" and t % 10 == 0:  # TEST ONLY: which take row plays, every 10 steps
        _rn = st.get("run")
        print(
            f"[MATCH ] step {t:4d}: cmd {_np.round(cmd, 2)} -> row {int(nxt)} (take {db['bag'][nxt]}, take row {int(db['row'][nxt])}, "
            f"{int(_rn[nxt]) if _rn is not None else -1} same-command rows left, row cmd {_np.round(db['cmd'][nxt], 2)}) | yaw rate "
            f"{g(rd.root_ang_vel_w)[2]:+.2f} rad/s, pelvis {_np.hypot(*g(rd.root_lin_vel_w)[:2]):.2f} m/s",
            flush=True,
        )
    st["row"], st["cmd"] = int(nxt), cmd
    globals()["_sonic_extra"] = None
    _tok = torch.as_tensor(db["token"][nxt], device=base.device)
    _rp = os.environ.get(
        "FX_TOKEN_REPLAY"
    )  # TEST ONLY (chain-eval design step 1): the WALK's tokens come, open loop, from a
    if (
        _rp
    ):  # recorded chain bag's own walk rows (sonic_phase 0), in order; the steering layer still runs and only decides
        # the hand-over. Measures how far the decoder's own tokens carry the robot without closed-loop correction.
        if "rp_tok" not in st:
            import h5py as _h5

            with _h5.File(_rp, "r") as _f:
                _d = _f["data"][sorted(_f["data"].keys())[0]]
                _ph = _d["sonic_phase"][()].reshape(-1)
                st["rp_tok"] = _d["sonic_token"][()][_ph == 0]
                st["rp_pos"] = _d["robot_root_pos"][()][_ph == 0]
            st["rp_k"] = 0
            print(f"[REPLAY] walk tokens open loop from {_rp}: {len(st['rp_tok'])} walk rows", flush=True)
        _k = min(st["rp_k"], len(st["rp_tok"]) - 1)
        _tok = torch.as_tensor(st["rp_tok"][_k], device=base.device)
        if st["rp_k"] % 100 == 0 or st["rp_k"] == len(st["rp_tok"]) - 1:
            _d_ = float(_np.linalg.norm(g(rd.root_pos_w)[:2] - (st["rp_pos"][_k][:2] if True else 0)))
            print(
                f"[REPLAY] walk row {st['rp_k']}: pelvis {_d_:.3f} m from the recorded run's pelvis at that row",
                flush=True,
            )
        st["rp_k"] += 1
    _tb = int(
        os.environ.get("FX_TOKEN_BLEND", "0") or 0
    )  # SEGMENT-SWITCH BLEND (FX_TOKEN_BLEND=<steps>): a re-pick jumps
    if (
        _tb > 0
    ):  # the token 0.7-1.1 (consecutive rows ~0.35) and T3 whipped the arm into the bulb 1-4 steps later (thumb crush,
        # t3start 2026-12-05); spread the jump: the new segment plays on plus the offset to the last token SENT, fading out
        if r is not None and int(nxt) != r + 1 and st.get("last_tok") is not None:
            st["blend_off"], st["blend_k"] = st["last_tok"] - _tok, 0
            st["blend_n"] = st.get("blend_n", 0) + 1
            if st["blend_n"] <= 3 or st["blend_n"] % 20 == 0:
                print(
                    f"[SWALK ] step {t}: segment switch {st['blend_n']}, token jump {float(st['blend_off'].norm()):.2f} blended over {_tb} steps",
                    flush=True,
                )
        if st.get("blend_off") is not None and st["blend_k"] < _tb:
            st["blend_k"] += 1
            _tok = _tok + (1.0 - st["blend_k"] / _tb) * st["blend_off"]
            _tok = (torch.round(_tok.clamp(-0.625, 0.625) / 0.0625) * 0.0625).clamp(-0.625, 0.625)  # SONIC's FSQ grid
        st["last_tok"] = _tok.clone()
    _tok = _zoh_token(_tok)  # FX_TOKEN_HZ: Psi-0's token rate
    act = globals()["_dagger"]["dec"].step(base, _tok[None])
    globals()["_sonic_rec"] = {
        "token": _tok.detach().cpu().numpy(),
        "phase": 0,
        "cmd": _np.asarray(cmd, dtype=_np.float32),
        "walk_row": int(nxt),
        "ladder_est": globals().get("_sonic_extra"),
    }  # the bag's SONIC columns for this row
    _wb = os.environ.get(
        "FX_WALK_HOLDALL"
    )  # "hold:blend": WHOLE-BODY startup hold (the deploy stack's POSE start): every
    if (
        _wb
    ):  # SONIC joint held at the walk-start pose, SONIC running alongside with its action history = the EXECUTED hold,
        _hn, _bn = (
            int(v) for v in _wb.split(":")
        )  # so it takes over with a coherent history, not a fresh (zero) one --
        k = st.get(
            "wb_n", 0
        )  # the LadderMan-trained students jolted the body on that fresh start and lost the bulb by step 5
        st["wb_n"] = k + 1
        _dec = globals()["_dagger"]["dec"]
        _bi = _dec.joint_ids
        if "wb_q" not in st:
            st["wb_q"] = rd.joint_pos[:, _bi].clone()
            print(
                f"[SWALK ] whole-body startup hold: {len(_bi)} joints held {_hn} steps, blended over {_bn}", flush=True
            )
        u = min(1.0, max(0.0, (k - _hn) / max(1, _bn)))
        if u < 1.0:
            act = act.clone()
            act[:, _bi] = (1.0 - u) * ((st["wb_q"] - rd.default_joint_pos[:, _bi]) / 0.5) + u * act[:, _bi]
            _q, _dq = rd.joint_pos[:, _bi], rd.joint_vel[:, _bi]
            _qt = rd.default_joint_pos[:, _bi] + 0.5 * act[:, _bi]
            _tau = rd.joint_stiffness[:, _bi] * (_qt - _q) - rd.joint_damping[:, _bi] * _dq
            _dec._his_act[:, -1] = ((_q + (_tau + _dec._kd_s * _dq) / _dec._kp_s) - _dec.sonic_default) / _dec._scale_s
    _hold = os.environ.get(
        "FX_WALK_HOLD"
    )  # "hold:blend" walk steps: STARTUP HOLD of the arms + wrists (a controller-side
    if (
        _hold
    ):  # wrapper like the deploy stack's POSE mode): targets stay at the walk-start pose, then blend into SONIC's
        _hn, _bn = (int(v) for v in _hold.split(":"))
        k = st.get("walk_n", 0)
        st["walk_n"] = k + 1
        if "hold_ids" not in st:
            _jn = list(base.scene["robot"].joint_names)
            st["hold_ids"] = torch.tensor(
                [_jn.index(n) for n in _jn if any(s in n for s in ("shoulder", "elbow", "wrist"))], device=base.device
            )
            st["hold_act"] = ((rd.joint_pos[:, st["hold_ids"]] - rd.default_joint_pos[:, st["hold_ids"]]) / 0.5).clone()
            print(
                f"[SWALK ] startup hold: {len(st['hold_ids'])} arm/wrist joints held {_hn} steps, blended over {_bn}",
                flush=True,
            )
        u = min(1.0, max(0.0, (k - _hn) / max(1, _bn)))
        if u < 1.0:
            ids = st["hold_ids"]
            act[:, ids] = (1.0 - u) * st["hold_act"] + u * act[:, ids]
    h = st["hands"]
    if bool(
        db.get("s10_arms", False)
    ):  # the walk carries the bulb in the CLIMB's own cup grip: keep the staged fingers
        act[:, h] = base_act[:, h]
        return act
    if "grip" not in st:  # the fingers HOLD the staged take's commanded grip for the whole walk: switching between
        import json as _js

        import h5py as _h5  # takes' finger targets with every matched segment loosened it (bulb dropped at step 600)

        with _h5.File(a.stage_from_take, "r") as _f:
            _m = _js.loads(_f.attrs["meta"])
            _n = _m["joint_names"] if isinstance(_m["joint_names"], list) else eval(_m["joint_names"])  # noqa: S307
            _t = _f["data"][sorted(_f["data"].keys())[0]]["joint_pos_target"][0]
        st["grip"] = torch.tensor([float(_t[_n.index(j)]) for j in db["hand_names"]], device=base.device)
    act[:, h] = ((st["grip"] - rd.default_joint_pos[0, h]) / 0.5)[None]
    return act


if a.walk_from is not None or a.walk_s09:
    # WALK-THEN-CLIMB. Move the robot (bulb with it) to the start pose, walk it back to the task's spawn pose with the
    # teleop's WBC legs, settle onto the spawn pose, then fall through to the climb loop below, which starts exactly
    # as it does from the task's own spawn. Everything is recorded into the same bag.
    import math as _math  # noqa: E402

    from ladderman_contract import FIATLUX_ACTION_SCALE  # noqa: E402
    from wbc_walk import WaypointCommand, WbcLegs, yaw_of  # noqa: E402

    from isaaclab.utils.math import quat_conjugate  # noqa: E402

    _rb = base.scene["robot"]
    _dev = base.device
    _home_p, _home_q = _rb.data.root_pos_w[0].clone(), _rb.data.root_quat_w[0].clone()
    _home_yaw = yaw_of(_home_q.cpu())
    _q_spawn = _rb.data.joint_pos[0].clone()
    _dflt = _rb.data.default_joint_pos[0]
    _c, _s = _math.cos(_home_yaw), _math.sin(_home_yaw)
    if (
        a.walk_s09
    ):  # S09's own start, from this room's layout: stand_robot_at_offset(table, TABLE_CARRY_OFFSET) + face the ladder
        from fiatlux_task.tasks.manager_based.fiatlux_task.mdp.nav_terms import TABLE_CARRY_OFFSET  # noqa: E402

        _oo = base.scene.env_origins[0]
        _tb = cfg.scene.table.init_state.pos
        _start_xy = (
            torch.tensor([_tb[0] + TABLE_CARRY_OFFSET[0], _tb[1] + TABLE_CARRY_OFFSET[1]], device=_dev) + _oo[:2]
        )
        # what is solid in the room, asked of the physics scene itself (furniture can exist only in PhysX/Fabric)
        from wbc_walk import physx_occupancy  # noqa: E402

        _gx0, _gy0 = float(_oo[0]) - 4.52, float(_oo[1]) - 3.40
        _occ, _hits = physx_occupancy(
            _gx0, _gy0, float(_oo[0]) + 4.52, float(_oo[1]) + 4.86, res=0.10, heights=(0.12, 0.25, 0.6, 0.95)
        )
        print(
            f"[WALK  ] occupancy: {int(_occ.sum())} of {_occ.size} cells solid; colliders hit: {dict(sorted(_hits.items(), key=lambda kv: -kv[1])[:8])}"
        )
        # S10's carry arm reaches further than S09's: back the start away from anything solid closer than _clr (0.45 m; 0.65 m with --sonic_walk)
        _start_shift = 0.0
        _clr = 0.65 if a.sonic_walk else 0.45  # a VR take's carry pose reaches further forward than the expert's
        _oj, _oi = __import__("numpy").nonzero(_occ)
        _ow = __import__("numpy").stack([_gx0 + (_oi + 0.5) * 0.10, _gy0 + (_oj + 0.5) * 0.10], 1)
        for _ in range(6):
            _sv = __import__("numpy").array(_start_xy.tolist())
            _dd = __import__("numpy").linalg.norm(_ow - _sv, axis=1)
            _k = int(_dd.argmin()) if len(_dd) else None
            if _k is None or _dd[_k] >= _clr:
                break
            _u = (_sv - _ow[_k]) / max(_dd[_k], 1e-6)
            _start_xy = _start_xy + torch.tensor(_u * (_clr - _dd[_k] + 0.02), device=_dev, dtype=_start_xy.dtype)
            _start_shift += float(_clr - _dd[_k] + 0.02)
        if _start_shift:
            print(
                f"[WALK  ] S09's start was within {_clr:.2f} m of something solid: moved {_start_shift * 1000:.0f} mm away"
            )
        _lp = torch.tensor(cfg.scene.ladder.init_state.pos[:2], device=_dev) + _oo[:2]
        _dyaw = _math.degrees(_math.atan2(float(_lp[1] - _start_xy[1]), float(_lp[0] - _start_xy[0])) - _home_yaw)
    else:
        _dx, _dy, _dyaw = a.walk_from
        _start_xy = _home_p[:2] + torch.tensor([_c * _dx - _s * _dy, _s * _dx + _c * _dy], device=_dev)
    _qz = torch.tensor(
        [_math.cos(_math.radians(_dyaw) / 2), 0.0, 0.0, _math.sin(_math.radians(_dyaw) / 2)], device=_dev
    )
    _start_q = quat_mul(_qz[None], _home_q[None])[0]
    _wi = _rb.body_names.index("right_wrist_yaw_link")
    _blb = base.scene[_PAYLOAD]
    _wp, _wq = _rb.data.body_link_pos_w[0:1, _wi], _rb.data.body_link_quat_w[0:1, _wi]
    _rel_p = quat_apply_inverse(_wq, _blb.data.root_link_pos_w[0:1] - _wp)
    _rel_q = quat_mul(quat_conjugate(_wq), _blb.data.root_link_quat_w[0:1])
    if a.stage_from_take:  # the S09 take's own carry: its first recorded joints, and the bulb where it sat on the wrist
        import h5py as _h5  # noqa: E402

        with _h5.File(a.stage_from_take, "r") as _f:
            _tm = __import__("json").loads(_f.attrs["meta"])
            _td = _f["data"][sorted(_f["data"].keys())[0]]
            _tn = _tm["joint_names"] if isinstance(_tm["joint_names"], list) else eval(_tm["joint_names"])  # noqa: S307
            _tjp, _tee = _td["joint_pos"][0], _td["eef_pose"][0]
            _tbp, _tbq = _td["fresh_bulb_pos"][0], _td["fresh_bulb_quat"][0]
        _q_spawn = torch.tensor([float(_tjp[_tn.index(j)]) for j in _rb.joint_names], device=_dev, dtype=_q_spawn.dtype)
        _ewp = torch.tensor(_tee[None, :3], device=_dev, dtype=torch.float32)
        _ewq = torch.tensor(_tee[None, 3:], device=_dev, dtype=torch.float32)
        _rel_p = quat_apply_inverse(_ewq, torch.tensor(_tbp[None], device=_dev, dtype=torch.float32) - _ewp)
        _rel_q = quat_mul(quat_conjugate(_ewq), torch.tensor(_tbq[None], device=_dev, dtype=torch.float32))
        print(
            f"[WALK  ] staged from the S09 take {a.stage_from_take}: its joints, bulb {float(_rel_p.norm()) * 1000:.0f} mm from the wrist"
        )
    _z6 = torch.zeros(1, 6, device=_dev)
    _rb.write_root_link_pose_to_sim(torch.cat([torch.cat([_start_xy, _home_p[2:3]])[None], _start_q[None]], -1))
    _rb.write_root_com_velocity_to_sim(_z6)
    _rb.write_joint_state_to_sim(_q_spawn[None], torch.zeros_like(_q_spawn[None]))
    base.sim.forward()
    base.scene.update(0.0)
    _wp, _wq = _rb.data.body_link_pos_w[0:1, _wi], _rb.data.body_link_quat_w[0:1, _wi]
    _blb.write_root_pose_to_sim(torch.cat([_wp + quat_apply(_wq, _rel_p), quat_mul(_wq, _rel_q)], -1))
    _blb.write_root_velocity_to_sim(_z6)
    if a.right_curl is not None and not a.stage_from_take and os.environ.get("FX_S09_RESTAGE", "1") != "0":
        # RE-STAGE the bulb at S09's start the way the S10 spawn staging does (apply_rsi): right fingers in the
        # benchmark's own cup at rest, the bulb on the wrist's proven seat (_BULB_P/_BULB_Q), nothing moving; the curl
        # then tightens from that cup over the first steps (_cup_0 -> _cup_v). The copied bulb offset was already on the
        # seat (0 mm); what the copy carried was the spawn's right fingers, and with them the bulb left the hand within
        # ~25 steps on 17 of 30 seed-302 layouts (DATA_KIT, 2026-12-05). Local A/B, L0 + L14 s302: lost at 25/26 steps
        # without this, 167/295 with it (later losses are mid-walk grip slips, a separate problem).
        # FX_S09_RESTAGE=0: the old copy (for comparison).
        _cupd0 = hand_cup_dex3()
        _ci0 = [_rb.joint_names.index(k) for k in _cupd0]
        _cv0 = torch.tensor([[_cupd0[k] for k in _cupd0]], device=_dev)
        _rb.write_joint_state_to_sim(_cv0, torch.zeros_like(_cv0), joint_ids=_ci0)
        base.sim.forward()
        base.scene.update(0.0)
        _wp, _wq = _rb.data.body_link_pos_w[0:1, _wi], _rb.data.body_link_quat_w[0:1, _wi]
        _was = float(torch.linalg.norm(_blb.data.root_link_pos_w[0:1] - (_wp + quat_apply(_wq, _BULB_P))))
        _blb.write_root_pose_to_sim(torch.cat([_wp + quat_apply(_wq, _BULB_P), quat_mul(_wq, _BULB_Q)], -1))
        _blb.write_root_velocity_to_sim(_z6)
        print(
            f"[WALK  ] bulb re-staged at S09's start: right hand in the benchmark cup, bulb on the wrist seat "
            f"(the copied offset was {_was * 1000:.0f} mm off it)",
            flush=True,
        )
    if os.environ.get("FX_LOG_HAND_FRICTION") == "1":  # TEST ONLY: the seeded startup hand-friction draw (events.py)
        _pv = _rb.root_physx_view
        _mat = _pv.get_material_properties()[0]  # (shapes, 3): static, dynamic, restitution
        _k, _fr = 0, []
        for _lp in _pv.link_paths[0]:
            _n = _rb._physics_sim_view.create_rigid_body_view(_lp).max_shapes
            _nm = _lp.split("/")[-1]
            if _n > 0 and (_nm.startswith("right_hand_") or _nm == "right_wrist_yaw_link"):
                _fr.append(
                    (
                        _nm.replace("right_hand_", ""),
                        float(_mat[_k : _k + _n, 0].mean()),
                        float(_mat[_k : _k + _n, 1].mean()),
                    )
                )
            _k += _n
        _bm = _blb.root_physx_view.get_material_properties()[0]
        print(
            "[FRIC  ] right hand static/dynamic: "
            + " ".join(f"{n}={a:.2f}/{b:.2f}" for n, a, b in _fr)
            + f" | finger mean static {sum(a for n, a, b in _fr if n != 'right_wrist_yaw_link' and 'palm' not in n) / max(1, sum(1 for n, a, b in _fr if n != 'right_wrist_yaw_link' and 'palm' not in n)):.3f}"
            + f" | bulb {float(_bm[:, 0].mean()):.2f}/{float(_bm[:, 1].mean()):.2f}",
            flush=True,
        )
    _wog = os.environ.get(
        "FX_WALK_ONLY_GRIP"
    )  # UNDER TEST: the stronger grip (G batch) for the WALK only, the original
    # grip back at the hand-over. G (effort 0.3 + --grip_band): walk bulb losses 18% vs 31%, hand-overs 50% vs 37%, but
    # 2 of 41 hand-overs climbed vs 41/182 (bulb_walk_loss, 2026-12-05). Needs --grip_band for the walk's active curl.
    if _wog and a.right_curl is not None:
        _wog_lim0 = _rb.data.joint_effort_limits[0:1, _cup_i].clone()
        _rb.write_joint_effort_limit_to_sim(torch.full_like(_wog_lim0, float(_wog)), joint_ids=_cup_i)
        print(
            f"[WALK  ] walk-only grip: right finger effort cap {float(_wog_lim0.mean()):.2f} -> {float(_wog):.2f} N.m for the walk",
            flush=True,
        )
    _o = base.scene.env_origins[0]
    print(
        f"[WALK  ] start {[round(float(v), 2) for v in (_start_xy - _o[:2]).tolist()]} (room frame; walls x +-4.52, "
        f"y -3.4..4.86), heading {_math.degrees(_home_yaw + _math.radians(_dyaw)):+.0f} deg; target = the task's "
        f"spawn {[round(float(v), 2) for v in (_home_p[:2] - _o[:2]).tolist()]}, heading {_math.degrees(_home_yaw):+.0f} deg; "
        f"{float(torch.linalg.norm(_start_xy - _home_p[:2])):.2f} m away"
    )
    _sr = (_start_xy - _o[:2]).tolist()
    if not (-3.92 < _sr[0] < 3.92 and -2.8 < _sr[1] < 4.26):  # 0.6 m inside the walls: arms and bulb clear of them
        print(
            f"[WALK  ] REFUSED: the start {[round(v, 2) for v in _sr]} is within 0.6 m of a wall (x +-4.52, y -3.4..4.86)"
        )
        env.close()
        app.close()
        raise SystemExit(2)
    _legs = WbcLegs(_rb)
    print(f"[WALK  ] GR00T-WBC Walk/Balance from {_legs.policy_dir}")
    _path = [tuple(_home_p[:2].tolist())]
    _s09_gate = None
    if a.walk_s09:
        from fiatlux_task.tasks.manager_based.fiatlux_task.subtask_env_cfg import ARRIVAL_SUSTAIN_SECONDS  # noqa: E402
        from fiatlux_task.tasks.manager_based.fiatlux_task.subtasks.s09_carry_bulb_to_ladder_env_cfg import (  # noqa: E402
            AT_LADDER_WITH_BULB_CONJUNCTS,
        )
        from wbc_walk import (
            PathCommand,  # noqa: E402
            plan_grid,  # noqa: E402
        )

        if os.environ.get("FX_DUMP_OCC"):  # opt-in diagnostic: the planner's map + corner stills of the room
            import numpy as _npd  # noqa: E402

            _dd_dir = os.environ["FX_DUMP_OCC"]
            os.makedirs(_dd_dir, exist_ok=True)
            _npd.savez(
                os.path.join(_dd_dir, "occ.npz"),
                occ=_occ,
                gx0=_gx0,
                gy0=_gy0,
                res=0.10,
                inflate=0.45,
                start=_npd.array(_start_xy.tolist()),
                home=_npd.array(_home_p[:2].tolist()),
                origin=_npd.array(_o[:2].tolist()),
                home_yaw=float(_home_yaw),
                ladder=_npd.array(base.scene["ladder"].data.root_pos_w[0, :2].tolist()),
            )
            print(f"[DUMP  ] planner map -> {_dd_dir}/occ.npz")
            if _vw is not None:
                _mid = ((_start_xy + _home_p[:2]) / 2).tolist()
                for _ci, (_cx, _cy) in enumerate(((-4.1, -3.0), (4.1, -3.0), (4.1, 4.45), (-4.1, 4.45))):
                    _vc.set_world_poses_from_view(
                        torch.tensor(
                            [[float(_o[0]) + _cx, float(_o[1]) + _cy, 2.2]], dtype=torch.float32, device=base.device
                        ),
                        torch.tensor([[_mid[0], _mid[1], 0.4]], dtype=torch.float32, device=base.device),
                    )
                    for _ in range(3):
                        base.sim.render()
                    _vc.update(0.0)
                    _fr = _vc.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype("uint8")
                    _imageio.imwrite(os.path.join(_dd_dir, f"corner{_ci}.png"), _fr)
                    for _ in range(50):  # one second per corner in the mp4
                        _vw.append_data(_fr)
                print(f"[DUMP  ] corner stills -> {_dd_dir}/corner*.png")
        _path = plan_grid(_occ, (_gx0, _gy0), 0.10, _start_xy.tolist(), _home_p[:2].tolist(), inflate=0.45)
        _lowc = os.environ.get("FX_LOW_CLEAR") if _path is None else None
        if (
            _lowc
        ):  # UNDER TEST (opt-in, FALLBACK only when the 0.45 m plan fails): height-aware clearance. 0.45 m is for
            # the carry arm + bulb (~0.9 m up); a knee-high object (the old-bulb crate) only has to clear the legs. Layout 5
            # was refused with that crate 0.5 m in front of the climb spot (occdump_check, 2026-12-06). Solid above 0.5 m
            # keeps 0.45 m; the rest FX_LOW_CLEAR.
            from scipy.ndimage import distance_transform_edt as _edt_l  # noqa: E402

            _occ_hi, _ = physx_occupancy(
                _gx0, _gy0, float(_oo[0]) + 4.52, float(_oo[1]) + 4.86, res=0.10, heights=(0.6, 0.95)
            )
            _grown = (_edt_l(~_occ_hi) * 0.10 <= 0.45) | (_edt_l(~_occ) * 0.10 <= float(_lowc))
            print(
                f"[WALK  ] no path at 0.45 m; FX_LOW_CLEAR {float(_lowc):.2f} m: {int(_occ_hi.sum())} cells solid above 0.5 m "
                f"keep 0.45 m, {int((_occ & ~_occ_hi).sum())} low-only cells keep {float(_lowc):.2f} m",
                flush=True,
            )
            _path = plan_grid(_grown, (_gx0, _gy0), 0.10, _start_xy.tolist(), _home_p[:2].tolist(), inflate=0.0)
        if _path is None and a.psi0:  # the planner serves only the steering layer, which Psi-0 replaces: no refusal
            print(
                "[PSI0  ] the floor-plan planner finds no path here (the scripted steering refuses this layout); Psi-0 runs anyway",
                flush=True,
            )
            _path = [tuple(map(float, _start_xy.tolist())), tuple(map(float, _home_p[:2].tolist()))]
        if _path is None:
            print("[WALK  ] REFUSED: no path round the furniture from S09's start to the climb spot")
            if _vw is not None:
                _vw.close()
            env.close()
            app.close()
            raise SystemExit(2)
        print(
            f"[WALK  ] path: {[[round(p[0] - float(_o[0]), 2), round(p[1] - float(_o[1]), 2)] for p in _path]} (room frame)"
        )
        _s09_gate = {"need": int(round(ARRIVAL_SUSTAIN_SECONDS * 50)), "run": 0, "best": 0, "first": None, "last": None}
    if a.walk_s09:
        # S09's base_near radius (LADDER_MOUNT_RADIUS, 0.85 m from the ladder's root) and S10's spawn standoff (0.83-0.87 m,
        # per room) do not agree: in some rooms S10's own spawn fails S09. Stop AT the spawn when it is inside S09's radius, else 0.84 m.
        from fiatlux_task.tasks.manager_based.fiatlux_task.mdp.nav_terms import LADDER_MOUNT_RADIUS  # noqa: E402

        _lr = base.scene["ladder"].data.root_pos_w[0, :2]
        _sd = float(torch.linalg.norm(_home_p[:2] - _lr))
        # S10's own spawn where S09 allows it; aimed 3 cm nearer because the WBC settles 3-6 cm SHORT of its target
        _want = (_sd if _sd < LADDER_MOUNT_RADIUS - 0.01 else LADDER_MOUNT_RADIUS - 0.01) - 0.03
        _gp = _lr + (_home_p[:2] - _lr) * (_want / _sd)
        _path[-1] = (float(_gp[0]), float(_gp[1]))
        _swp = [list(map(float, q)) for q in _path]  # the floor-plan route, for the SONIC steering layer
        if (
            a.sonic_walk
        ):  # LINE UP, THEN WALK IN: route to a point out on the climbing line (ladder -> spawn, as far out as
            # the floor plan allows, 0.9 m down to 0.35 m) so the robot arrives facing the ladder instead of turning in place
            # beside it (room 1: wedged between ladder and wall, the bulb arm against the wall, 3 steering versions)
            _ln = (_gp - _lr) / torch.linalg.norm(_gp - _lr)
            for _d in (0.9, 0.7, 0.5, 0.35):
                _lu = (_gp + _ln * _d).tolist()
                _p1 = (
                    plan_grid(_grown, (_gx0, _gy0), 0.10, _start_xy.tolist(), _lu, inflate=0.0)
                    if _lowc
                    else plan_grid(_occ, (_gx0, _gy0), 0.10, _start_xy.tolist(), _lu, inflate=0.45)
                )
                if _p1 is not None:
                    _swp = [list(map(float, q)) for q in _p1] + [list(map(float, _gp.tolist()))]
                    print(f"[SWALK ] line-up point {_d:.2f} m out on the climbing line", flush=True)
                    break
        globals()["_sw_path"] = _swp
        if float(os.environ.get("FX_HAND_CLEAR", "0") or 0) > 0:  # the floor plan's distance field, for the hand check
            from scipy.ndimage import distance_transform_edt as _edt

            globals()["_sw_occd"] = (_edt(~_occ) * 0.10, _gx0, _gy0, 0.10)
        print(
            f"[WALK  ] S10 spawn {_sd:.3f} m from the ladder's root, S09 radius {LADDER_MOUNT_RADIUS:.3f} m: stopping at {_want:.3f} m"
        )
    _nav = (
        PathCommand(_path, _home_yaw, v_max=0.35)
        if a.walk_s09
        else WaypointCommand(_home_p[:2].cpu().numpy(), _home_yaw)
    )
    _act_idx = torch.tensor(_legs.act_idx, device=_dev)
    _blend = 0
    _walk_ok = False
    _walked = 0.0
    _xy_prev = _rb.data.root_pos_w[0, :2].clone()
    with torch.inference_mode():
        while walk_steps < a.walk_max_steps:
            _xy = _rb.data.root_pos_w[0, :2]
            _yaw = yaw_of(_rb.data.root_quat_w[0].cpu())
            _spd = float(_rb.data.root_lin_vel_w[0, :2].norm())
            _cmd = _nav(_xy.cpu().numpy(), _yaw, _spd)
            if _nav.arrived:
                _cmd[:] = 0.0
            _lt, _walking = _legs.act(_cmd)
            _lt = torch.as_tensor(_lt, device=_dev, dtype=_q_spawn.dtype)
            if _nav.arrived:  # standing on the spot: ease the legs onto the pose the climb teacher starts from
                _blend += 1
                _u = min(1.0, _blend / max(1, a.walk_blend))
                _lt = (1 - _u) * _lt + _u * _q_spawn[_act_idx]
            _tgt = _q_spawn.clone()  # arms, wrists and everything else held in the spawn (carry) pose
            _tgt[_act_idx] = _lt
            action = ((_tgt - _dflt) / FIATLUX_ACTION_SCALE)[None].repeat(base.num_envs, 1)
            if a.step_ladder and _fing.numel():
                action[:, _fing] = (0.0 - _dflt[_fing]) / 0.5
            if a.right_curl is not None:
                _w = min(1.0, (walk_steps + 1) / max(1.0, float(a.curl_ramp)))
                action[:, _cup_i] = (_cup_0 + (_cup_v - _cup_0) * _w - _dflt[_cup_i]) / 0.5
            if a.sonic_walk:  # fine-tuned SONIC walks, on take tokens picked by the steering layer
                action = _sonic_walk_action(walk_steps, action)
            obs, reward, terminated, truncated, extras = env.step(action)
            _lidar_dump()
            if _vw is not None:
                base.sim.render()
                _vc.update(0.0)
                _vw.append_data(_vc.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype("uint8"))
            if recorder is not None:
                if getattr(recorder, "sonic_on", False):
                    recorder.sonic = globals().pop("_sonic_rec", None)
                recorder.record_step(obs, action, reward, terminated, truncated)
                if _ego is not None:
                    _ego.capture()
                if _d455 is not None:
                    _d455.capture()
            walk_steps += 1
            if _s09_gate is not None and (
                a.sonic_walk or _nav.dist < 0.6
            ):  # S09's own arrival gate, conjunct by conjunct
                _vals = {}
                for _fn, _kw in AT_LADDER_WITH_BULB_CONJUNCTS:
                    try:
                        _vals[_fn.__name__] = bool(_fn(base, **_kw)[0])
                    except Exception as _e:  # noqa: BLE001
                        _vals[_fn.__name__] = f"error: {_e}"
                _all = all(v is True for v in _vals.values())
                _s09_gate["run"] = _s09_gate["run"] + 1 if _all else 0
                _s09_gate["best"] = max(_s09_gate["best"], _s09_gate["run"])
                if _s09_gate["first"] is None and _s09_gate["run"] >= _s09_gate["need"]:
                    _s09_gate["first"] = walk_steps
                    globals()["_s09_passed"] = True  # the steering's FX_HANDOVER_HOLD reads it
                    print(f"[S09   ] step {walk_steps}: S09's arrival gate held {_s09_gate['need']} steps: S09 SUCCESS")
                _s09_gate["last"] = _vals
            _walked += float((_rb.data.root_pos_w[0, :2] - _xy_prev).norm())
            _xy_prev = _rb.data.root_pos_w[0, :2].clone()
            if a.right_curl is not None:
                _bo, _bg = bulb_state()
                if walk_steps >= a.curl_ramp:
                    _grip_step(_bg)
                if _bg == _bg:
                    _bulb_log["grip_max"] = max(_bulb_log["grip_max"], _bg)
                    _bulb_log["walk_grip"] = _bulb_log.get("walk_grip", []) + [_bg]
                if _bo > 150 and _bulb_log["lost_at"] is None:
                    _bulb_log["lost_at"] = -walk_steps
                    print(f"[WALK  ] step {walk_steps}: the bulb is {_bo:.0f} mm from its seat: it has left the hand")
            if _nav.arrived and _blend == 1:
                _da = _rb.data.root_pos_w[0, :2] - _home_p[:2]
                print(
                    f"[WALK  ] arrival offset (before the leg ease): {float(_c * _da[0] + _s * _da[1]) * 1000:+.0f} mm ahead, "
                    f"{float(-_s * _da[0] + _c * _da[1]) * 1000:+.0f} mm left of the spawn"
                )
            if walk_steps % 100 == 0 or _nav.arrived and _blend == 1:
                print(
                    f"[WALK  ] step {walk_steps:4d}: {_nav.dist:.3f} m and {_math.degrees(_nav.yaw_err):+.1f} deg from the "
                    f"spawn; command vx {_cmd[0]:+.2f} vy {_cmd[1]:+.2f} wz {_cmd[2]:+.2f} ({'Walk' if _walking else 'Balance'}); "
                    f"pelvis {float(_rb.data.root_pos_w[0, 2]):.3f} m"
                    + (" -- ARRIVED, settling onto the spawn pose" if _nav.arrived and _blend == 1 else "")
                )
            if a.psi0:  # the climb happens inside this loop under Psi-0: the run's highest pelvis, for the result line
                globals()["_p0_pmax"] = (
                    max(globals().get("_p0_pmax", 0.0), float(_rb.data.root_pos_w[0, 2]))
                    if not bool((terminated | truncated).any())
                    else globals().get("_p0_pmax", 0.0)
                )
            if bool((terminated | truncated).any()):
                _tm = base.termination_manager
                print(
                    f"[WALK  ] the episode ENDED during the walk at step {walk_steps}: {[t for t in _tm.active_terms if bool(_tm.get_term(t)[0])]}"
                )
                if a.psi0:
                    _why = [t for t in _tm.active_terms if bool(_tm.get_term(t)[0])]
                    _p = globals().get("_sw", {}).get("psi0")
                    _lat = (
                        __import__("numpy").median(_p.latency_ms) if _p is not None and _p.latency_ms else float("nan")
                    )
                    print(
                        f"[PSI0  ] RESULT {'SUCCESS' if 'success' in _why else 'FAILED ' + str(_why)} at step {walk_steps}; highest pelvis "
                        f"{globals().get('_p0_pmax', float('nan')):.3f} m; S09 gate {'passed at step ' + str(_s09_gate['first']) if _s09_gate and _s09_gate['first'] else 'never passed'}; "
                        f"{_p.queries if _p is not None else 0} queries, median {_lat:.0f} ms",
                        flush=True,
                    )
                break
            if a.sonic_walk and not a.psi0:
                # S09 is done when its gate passes; the hand-over to the climb waits until the steering layer has
                # also SQUARED UP on the climbing spot (the climb clip starts facing the ladder from it), at most 20 s (6 s
                # timed out mid-square-up: the S09 gate already passes while the robot is still turning near the pre-spot)
                _al = globals().get("_sw", {}).get("aligned", False)
                _nr = globals().get("_sw", {}).get("near", False)  # FX_HANDOVER_TOL (off: always False)
                _hs = int(os.environ.get("FX_HANDOVER_SETTLE", "0") or 0)
                _still = globals().get("_sw", {}).get("still_n", 0) >= _hs if _hs > 0 else True
                if (
                    _s09_gate is not None
                    and _s09_gate["first"] is not None
                    and (((_al or _nr) and _still) or walk_steps - _s09_gate["first"] > 1000)
                ):
                    _walk_ok = True
                    print(
                        f"[SWALK ] hand-over at step {walk_steps}: {'squared up on the spot' if _al else ('near the spot, S09 passed (FX_HANDOVER_TOL)' if _nr else 'alignment timed out')}",
                        flush=True,
                    )
                    from fiatlux_task.groot import SONIC_JOINT_NAMES as _SJ
                    from sonic_bridge import bridged_tokens

                    # climb tokens IN PHASE with the expert: the expert's clip restarts at frame 0 at the hand-over
                    # (obs_builder.t = 0 below) and the training rows pair climb step k with clip token k, so SONIC gets
                    # the clip from frame 0 too. The 1 s bridge that was prepended here left SONIC 50 steps behind the
                    # expert for the whole climb. FX_HANDOVER_BRIDGE=1 restores it (for comparison only).
                    if os.environ.get("FX_HANDOVER_BRIDGE") == "1":
                        _qn = _rb.data.joint_pos[0, [list(_rb.joint_names).index(j) for j in _SJ]].cpu().numpy()
                        globals()["_dagger"]["tok"] = torch.as_tensor(
                            bridged_tokens(_qn, a.motion, _SJ, 50), device=_dev
                        )
                        globals()["_bridge_n"] = 50
                        print(
                            "[SWALK ] climb tokens: a 1 s bridge from the walking pose into the clip's first frame, then the clip",
                            flush=True,
                        )
                    else:
                        globals()["_dagger"]["tok"] = torch.as_tensor(
                            __import__("numpy").load(a.sonic_tokens)["token"], device=_dev
                        )
                        globals()["_bridge_n"] = 0
                        print("[SWALK ] climb tokens: the clip from frame 0, in phase with the expert", flush=True)
                    break
            elif _nav.arrived and _blend >= a.walk_blend:
                _walk_ok = True
                break
    if a.psi0 and walk_steps >= a.walk_max_steps:  # the budget ran out with the episode still live: not a success
        _p = globals().get("_sw", {}).get("psi0")
        print(
            f"[PSI0  ] RESULT FAILED ['step_budget'] at step {walk_steps}; highest pelvis {globals().get('_p0_pmax', float('nan')):.3f} m; "
            f"pelvis now {float(_rb.data.root_pos_w[0, 2]):.3f} m; S09 gate "
            f"{'passed at step ' + str(_s09_gate['first']) if _s09_gate and _s09_gate['first'] else 'never passed'}; "
            f"{_p.queries if _p is not None else 0} queries",
            flush=True,
        )
    if (
        _wog and a.right_curl is not None
    ):  # the climb starts with the ORIGINAL grip: cap, curl a.right_curl, no active curl
        _rb.write_joint_effort_limit_to_sim(_wog_lim0, joint_ids=_cup_i)
        print(
            f"[WALK  ] walk-only grip: back to effort {float(_wog_lim0.mean()):.2f} N.m and curl {a.right_curl:.3f} "
            f"(walk ended at curl {_bulb_log.get('curl', a.right_curl):.3f})",
            flush=True,
        )
        _bulb_log["curl"] = float(a.right_curl)
        _cup_v = torch.tensor([[hand_cup_dex3(a.right_curl)[k] for k in _cupd]], device=base.device)
    _r = _rb.data.root_pos_w[0]
    print(
        f"[WALK  ] {'HANDOVER' if _walk_ok else 'NO HANDOVER'} after {walk_steps} steps ({walk_steps / 50:.1f} s, "
        f"{_walked:.2f} m walked): {float(torch.linalg.norm(_r[:2] - _home_p[:2])) * 1000:.0f} mm and "
        f"{_math.degrees(abs(_nav.yaw_err)):.1f} deg off the spawn"
    )
    if _s09_gate is not None:
        print(
            f"[S09   ] {'PASSED' if _s09_gate['first'] is not None else 'NOT passed'} at the handover spot (longest hold "
            f"{_s09_gate['best']} steps, {_s09_gate['need']} needed); conjuncts at the handover: {_s09_gate['last']}"
        )
    if recorder is not None and hasattr(recorder, "_meta"):
        recorder._meta["walk_then_climb"] = {
            "walk_from": "S09 spawn" if a.walk_s09 else list(a.walk_from),
            "s09_start_moved_m": round(float(locals().get("_start_shift", 0.0)), 3) if a.walk_s09 else None,
            "path_room_frame": [[round(p[0] - float(_o[0]), 3), round(p[1] - float(_o[1]), 3)] for p in _path],
            "s09_gate": None
            if _s09_gate is None
            else {
                "passed": _s09_gate["first"] is not None,
                "first_pass_row": _s09_gate["first"],
                "longest_hold_steps": _s09_gate["best"],
                "conjuncts_at_handover": _s09_gate["last"],
            },
            "handover_row": walk_steps,
            "handed_over": _walk_ok,
            "walk_controller": "GR00T-WholeBodyControl Walk/Balance (wbc_walk.py), arms held in the spawn pose",
        }
    if not _walk_ok:
        a.max_steps = 0  # no climb: the loop below is skipped, the bag still closes with the walk
    else:
        obs_builder.t[:] = 0
        obs_builder.reset()  # history seeded from the CURRENT state, as at a fresh start
        _d = _r[:2] - _home_p[:2]
        _ref0 = obs_builder.ref_body_pos[obs_builder.t][:, obs_builder.root_mo]
        _db = quat_apply_inverse(_rb.data.root_quat_w, _ref0 - _rb.data.root_pos_w)[0]
        print(
            f"[WALK  ] handover offset from the spawn, in the spawn's frame: {float(_c * _d[0] + _s * _d[1]) * 1000:+.0f} mm ahead "
            f"(toward the ladder), {float(-_s * _d[0] + _c * _d[1]) * 1000:+.0f} mm left; the clip's first root is "
            f"{float(_db[0]):+.3f} m forward, {float(_db[1]):+.3f} m left of the robot (from the task's own spawn: about +0.25 / 0)"
        )
try:
    with torch.inference_mode():
        while steps < a.max_steps:
            obs_builder.update()  # buffers see the CURRENT state
            groups = obs_builder.groups()
            a_lm = net.act(groups)
            if a.zscore and steps % a.zscore == 0:
                import ladderman_obs as _lo  # noqa: E402

                _bits = []
                for _g in _lo.VECNORM_GROUPS:
                    _z = net._n(_g, groups[_g])[0].abs()
                    for _nm, _s, _e in _lo.offsets(_g):
                        _m = float(_z[_s:_e].max())
                        if _m > 4.0:
                            _bits.append(f"{_g}.{_nm} {_m:.1f}")
                _res = (a_lm - groups["ref_joint_pos_"])[0]
                print(
                    f"[ZSCORE] step {steps:4d}: residual |max| {float(_res.abs().max()):.2f}; terms over 4: "
                    + (", ".join(_bits) or "none")
                )
            if a.residual_ramp and steps < a.residual_ramp:
                import re as _re

                _rm = torch.tensor(
                    [bool(_re.fullmatch(a.ramp_joints, n)) for n in obs_builder.act_names], device=a_lm.device
                )
                _sc = torch.where(
                    _rm, torch.full_like(a_lm[0], (steps + 1) / a.residual_ramp), torch.ones_like(a_lm[0])
                )
                a_lm = groups["ref_joint_pos_"] + (a_lm - groups["ref_joint_pos_"]) * _sc
            if a.residual_scale != 1.0:
                a_lm = groups["ref_joint_pos_"] + (a_lm - groups["ref_joint_pos_"]) * a.residual_scale
            if a.smooth_residual > 0.0:
                # DIAGNOSTIC: exponential smoothing of the network's correction on the clip (not of the clip
                # itself), so the reference is still followed exactly and only the step-to-step flips are damped
                _res = a_lm - groups["ref_joint_pos_"]
                _prev = globals().get("_res_prev")
                if _prev is not None and steps > 0:
                    _res = a.smooth_residual * _prev + (1.0 - a.smooth_residual) * _res
                globals()["_res_prev"] = _res.clone()
                a_lm = groups["ref_joint_pos_"] + _res
            action = net.to_fiatlux(a_lm, obs_builder, match_torque=a.match_torque, wrist_from_ref=a.step_ladder)
            if a.step_ladder and _fing.numel():
                # the clip's holds are authored for a flat, open hand: finger targets 0, not the spawn curl
                action[:, _fing] = (0.0 - base.scene["robot"].data.default_joint_pos[:, _fing]) / 0.5
                if a.right_curl is not None:
                    # FX_CLIMB_CURL=<curl> (UNDER TEST, off by default): once the pelvis is above FX_CLIMB_CURL_Z m (default
                    # 1.6, i.e. near the top), the right hand closes to this curl in place of --right_curl. The top-out
                    # squeeze sat at 0.8-1.0 N in 6 runs that stood on the top with the bulb and got no credit, against the
                    # task's payload_held threshold of 1.0 N (successes 1.2-2.1 N); the walk and the climb itself keep 0.9.
                    if (
                        os.environ.get("FX_CLIMB_CURL")
                        and not globals().get("_ccurl_on")
                        and float(base.scene["robot"].data.root_pos_w[0, 2])
                        >= float(os.environ.get("FX_CLIMB_CURL_Z", "1.6"))
                    ):
                        globals()["_ccurl_on"] = True
                        _cup_v = torch.tensor(
                            [[hand_cup_dex3(float(os.environ["FX_CLIMB_CURL"]))[k] for k in _cupd]], device=base.device
                        )
                        print(
                            f"[BULB  ] climb step {steps}: pelvis above {os.environ.get('FX_CLIMB_CURL_Z', '1.6')} m, right hand "
                            f"curl {a.right_curl:.3f} -> {float(os.environ['FX_CLIMB_CURL']):.3f} (FX_CLIMB_CURL)",
                            flush=True,
                        )
                    _w = min(1.0, (steps + walk_steps + 1) / max(1.0, float(a.curl_ramp)))  # a walk already closed it
                    action[:, _cup_i] = (
                        _cup_0 + (_cup_v - _cup_0) * _w - base.scene["robot"].data.default_joint_pos[:, _cup_i]
                    ) / 0.5
                if a.left_grip is not None:
                    _lg = globals().setdefault("_lgrip", {"g": 0.0, "log": None})
                    if "lab" not in _lg:
                        import numpy as _np  # noqa: E402

                        _lg["lab"] = _np.load(pathlib.Path(a.motion) / "motion.npz")["object_contact"][:, 0]
                        _rj = list(base.scene["robot"].joint_names)
                        _sgn = {"left_hand_index_0_joint": -1, "left_hand_index_1_joint": -1, "left_hand_middle_0_joint": -1,
                                "left_hand_middle_1_joint": -1, "left_hand_thumb_2_joint": +1}  # fmt: skip
                        _lg["idx"] = [_rj.index(n) for n in _sgn]
                        _lim = base.scene["robot"].data.soft_joint_pos_limits[0, _lg["idx"]]
                        _lg["tgt"] = torch.clamp(
                            torch.tensor([s * a.left_grip for s in _sgn.values()], device=base.device),
                            _lim[:, 0],
                            _lim[:, 1],
                        )
                        print(
                            f"[LGRIP ] left fingers close to {[round(float(v), 2) for v in _lg['tgt']]} rad while the clip's left hand is on the top rail"
                        )
                    _t = min(int(obs_builder.t[0]), len(_lg["lab"]) - 1)
                    _on = a.left_grip_always or int(_lg["lab"][_t]) == 6
                    _lg["g"] = min(1.0, _lg["g"] + 0.1) if _on else max(0.0, _lg["g"] - 0.1)
                    if _on != _lg["log"]:
                        print(f"[LGRIP ] step {steps}: left hand {'CLOSING on the rail' if _on else 'opening'}")
                        _lg["log"] = _on
                    action[:, _lg["idx"]] = (
                        _lg["tgt"] * _lg["g"] - base.scene["robot"].data.default_joint_pos[:, _lg["idx"]]
                    ) / 0.5
            obs_builder.step(a_lm)  # record action, advance the clock
            if a.replay_actions:  # open-loop: the recorded bag's own actions replace the teacher's, row for row
                _ra = globals().get("_replay_rows")
                if _ra is None:
                    import h5py  # noqa: E402

                    with h5py.File(a.replay_actions, "r") as _f:
                        _ra = torch.as_tensor(
                            _f["data"][sorted(_f["data"].keys())[0]]["actions"][()], device=action.device
                        )
                    globals()["_replay_rows"] = _ra
                    print(f"[REPLAY] open-loop actions from {a.replay_actions}: {len(_ra)} rows")
                action = _ra[min(steps, len(_ra) - 1)][None].to(action.dtype).repeat(base.num_envs, 1)
            action_label = action  # what the teacher asked for: the bag's `actions` (the training label)
            if a.sonic_student:  # DAgger: the fine-tuned SONIC (blended with the expert by --dagger_beta) drives,
                # the expert's own action stays the label, on the states the student actually reaches
                _ds = globals().get("_dagger")
                if _ds is None:
                    import numpy as _np  # noqa: E402
                    from fiatlux_task.groot import SonicDecoder  # noqa: E402
                    from sonic_torch import (
                        SonicDecoderNet,  # noqa: E402
                        ladder_features,  # noqa: E402
                    )

                    _ck = torch.load(a.sonic_student, map_location="cpu", weights_only=False)
                    _net = SonicDecoderNet(int(_ck.get("extra", 0)))
                    _net.load_state_dict(_ck["state_dict"])
                    _net.eval()

                    class _TS:
                        def run(self, _o, feed):
                            x = torch.as_tensor(next(iter(feed.values())))
                            if (
                                _net.extra == 5 + 12
                            ):  # HIDDEN-INFORMATION TEST: 12 simulator-state oracle inputs before the ladder
                                from sonic_torch import oracle_from_scene  # noqa: E402

                                if not globals().get("_orc_warned"):
                                    print(
                                        "[ORACLE] SONIC gets 12 PRIVILEGED oracle inputs (root velocity, pelvis/ankle heights, ankles in the ladder frame) -- test only",
                                        flush=True,
                                    )
                                    globals()["_orc_warned"] = True
                                x = torch.cat([x, torch.as_tensor(oracle_from_scene(base), dtype=x.dtype)], 1)
                            if _net.extra and a.ladder_source == "lidar":  # PRIVILEGE-FREE: the head lidar scan only
                                import numpy as _np  # noqa: E402
                                from ladder_lidar import LadderLidar, level_points, to_features  # noqa: E402

                                _lt = globals().get("_lad_track")
                                if _lt is None:
                                    _M = _np.load(a.ladder_model)
                                    _lt = globals()["_lad_track"] = LadderLidar(
                                        _M["points"], float(_M["root_h"]), _M["step_dir"]
                                    )
                                    print(
                                        f"[LADDER] SONIC's ladder input = head-lidar estimate ({a.ladder_model}); no simulator pose",
                                        flush=True,
                                    )
                                _sd, _r = base.scene["mid360_lidar"].data, base.scene["robot"].data
                                _g = lambda v: v[0].detach().cpu().double().numpy()  # noqa: E731
                                from ladder_lidar import yaw_of as _ly

                                _e = _lt.update(
                                    level_points(_g(_sd.ray_hits_w), _g(_sd.pos_w), _g(_sd.quat_w)),
                                    odom=(_g(_sd.pos_w)[0], _g(_sd.pos_w)[1], float(_ly(_g(_sd.quat_w)))),
                                )
                                if _e is not None:
                                    globals()["_lad_last"] = to_features(
                                        _e, _g(_sd.pos_w), _g(_sd.quat_w), _g(_r.root_pos_w), _g(_r.root_quat_w)
                                    )
                                lf = globals().get("_lad_last", _np.array([0.85, 0.0, -0.79, 0.0, 1.0]))[
                                    None
                                ]  # before a first fit: the nominal spawn pose
                                globals()["_sonic_extra"] = _np.asarray(lf, dtype=_np.float32).reshape(
                                    -1
                                )  # the bag's sonic_ladder_est
                                x = torch.cat([x, torch.as_tensor(lf, dtype=x.dtype)], 1)
                            elif (
                                _net.extra
                            ):  # the SIMULATOR's ladder pose: PRIVILEGED -- training/diagnostic rollouts only
                                if not globals().get("_lad_warned"):
                                    print(
                                        "[LADDER] WARNING: SONIC's ladder input = simulator pose (+noise) -- PRIVILEGED, not for evaluation",
                                        flush=True,
                                    )
                                    globals()["_lad_warned"] = True
                                _r, _l = base.scene["robot"].data, base.scene["ladder"].data
                                _f = lambda v: v[0:1].detach().cpu().double().numpy()  # noqa: E731
                                lf = ladder_features(
                                    _f(_r.root_pos_w), _f(_r.root_quat_w), _f(_l.root_pos_w), _f(_l.root_quat_w)
                                )
                                if (
                                    a.ladder_noise
                                ):  # an ESTIMATED ladder: one error per rollout (bias) + small per-step jitter
                                    import numpy as _np  # noqa: E402

                                    _sp, _sz, _sy = a.ladder_noise
                                    _bias = globals().setdefault(
                                        "_lad_bias",
                                        _np.random.default_rng(a.seed + 7919).normal(0, 1, 4)
                                        * [_sp, _sp, _sz, _np.radians(_sy)],
                                    )
                                    _jit = _np.random.normal(0, 1, 4) * [
                                        _sp / 3,
                                        _sp / 3,
                                        _sz / 3,
                                        _np.radians(_sy) / 3,
                                    ]
                                    lf = lf.copy()
                                    lf[0, :3] += _bias[:3] + _jit[:3]
                                    _yw = _np.arctan2(lf[0, 3], lf[0, 4]) + _bias[3] + _jit[3]
                                    lf[0, 3], lf[0, 4] = _np.sin(_yw), _np.cos(_yw)
                                x = torch.cat([x, torch.as_tensor(lf, dtype=x.dtype)], 1)
                            with torch.no_grad():
                                return [_net(x).numpy()]

                    _dec = SonicDecoder(base)
                    _dec._session = _TS()
                    _ds = {"dec": _dec, "tok": torch.as_tensor(_np.load(a.sonic_tokens)["token"], device=base.device)}
                    globals()["_dagger"] = _ds
                    print(
                        f"[DAGGER] SONIC student {a.sonic_student} drives with beta {a.dagger_beta} (expert share); "
                        f"tokens {a.sonic_tokens}; labels = the expert's action",
                        flush=True,
                    )
                _p0 = None
                if a.psi0:  # EVALUATION from the task's OWN spawn (S10 alone): Psi-0 picks the token and the 14 fingers
                    _p0 = globals().get("_p0_climb")
                    if _p0 is None:
                        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "psi0"))
                        from chain_psi0_policy import INSTRUCTION, ChainPsi0  # noqa: E402

                        _p0 = globals()["_p0_climb"] = ChainPsi0(
                            base, a.psi0, a.psi0_instruction or INSTRUCTION, a.psi0_old_camera_order
                        )
                    _tk, _p0_hand = _p0.step()
                    _tk = _tk[None]
                else:
                    _tk = _zoh_token(_ds["tok"][min(steps, len(_ds["tok"]) - 1)])[
                        None
                    ]  # FX_TOKEN_HZ: Psi-0's token rate
                globals()["_sonic_extra"] = None
                _as = _ds["dec"].step(base, _tk)
                globals()["_sonic_rec"] = {
                    "token": _tk[0].detach().cpu().numpy(),
                    "phase": 1,
                    "clip_step": min(steps, len(_ds["tok"]) - 1),
                    "ladder_est": globals().get("_sonic_extra"),
                }  # the bag's SONIC columns for this row
                _bn = globals().get("_bridge_n", 0)
                _sw = globals().get("_sw")
                if (
                    _bn and steps < _bn and _sw is not None and "grip" in _sw
                ):  # fingers ease from the walking grip to the climb's
                    _hi = _sw["hands"]
                    _rdd = base.scene["robot"].data
                    _wg = ((_sw["grip"] - _rdd.default_joint_pos[0, _hi]) / 0.5)[None]
                    _u = (steps + 1) / _bn
                    action = action.clone()  # what is EXECUTED; the expert's label stays as it is
                    action[:, _hi] = (1 - _u) * _wg + _u * action[:, _hi]
                _bi = _ds["dec"].joint_ids
                action = action.clone()
                _beta = (
                    1.0 if steps < a.dagger_switch else a.dagger_beta
                )  # targeted DAgger: the expert drives up to the switch
                action[:, _bi] = _beta * action_label[:, _bi] + (1.0 - _beta) * _as[:, _bi]
                if (
                    _p0 is not None
                ):  # Psi-0's fingers replace the scripted cup / open hand (after every finger script above)
                    _rdh = base.scene["robot"].data
                    _lim = _rdh.soft_joint_pos_limits[0, _p0.hand_ids]
                    action[:, _p0.hand_ids] = (
                        (_p0_hand.clamp(_lim[:, 0], _lim[:, 1]) - _rdh.default_joint_pos[0, _p0.hand_ids]) / 0.5
                    )[None]
                if _beta > 0.0:  # SONIC's action history must hold what was EXECUTED (the blend), as in training
                    _dec, _rd = _ds["dec"], base.scene["robot"].data
                    _q, _dq = _rd.joint_pos[:, _bi], _rd.joint_vel[:, _bi]
                    _qt = _rd.default_joint_pos[:, _bi] + 0.5 * action[:, _bi]
                    _tau = _rd.joint_stiffness[:, _bi] * (_qt - _q) - _rd.joint_damping[:, _bi] * _dq
                    _dec._his_act[:, -1] = (
                        (_q + (_tau + _dec._kd_s * _dq) / _dec._kp_s) - _dec.sonic_default
                    ) / _dec._scale_s
            if a.action_noise > 0.0 and a.noise_start <= steps < a.noise_stop:
                # DART-style recovery data: the EXECUTED body targets carry smooth noise (an OU process, time
                # constant --noise_tau), the teacher sees the state that results and corrects it, and the bag
                # keeps the teacher's clean action as the label (`joint_pos_target` shows what was executed)
                _nz = globals().get("_ou_noise")
                if _nz is None:
                    _nz = torch.zeros_like(action)
                    import re  # noqa: E402

                    globals()["_ou_body"] = torch.tensor(
                        [
                            i
                            for i, n in enumerate(base.scene["robot"].joint_names)
                            if "_hand_" not in n and re.fullmatch(a.noise_joints, n)
                        ],
                        device=action.device,
                    )
                    print(
                        f"[NOISE ] OU noise on {len(globals()['_ou_body'])} body joints: sigma {a.action_noise} rad, "
                        f"tau {a.noise_tau} s, from step {a.noise_start}; bag actions = clean teacher labels"
                    )
                _k = math.exp(-0.02 / a.noise_tau)
                _nz = _k * _nz + math.sqrt(1.0 - _k * _k) * (a.action_noise / 0.5) * torch.randn_like(_nz)
                globals()["_ou_noise"] = _nz
                _bi = globals()["_ou_body"]
                action = action.clone()
                action[:, _bi] += _nz[:, _bi]

            obs, reward, terminated, truncated, extras = env.step(action)
            _lidar_dump()
            if _vw is not None and not bool((terminated | truncated).any()):
                base.sim.render()
                _vc.update(0.0)
                _vw.append_data(_vc.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype("uint8"))
            if recorder is not None:
                if getattr(recorder, "sonic_on", False):
                    recorder.sonic = globals().pop("_sonic_rec", None)
                recorder.record_step(obs, action_label, reward, terminated, truncated)
                if _ego is not None:  # one head-camera frame per recorded row, as the teleop driver
                    _ego.capture()
                if _d455 is not None:  # the D455 kit's camera, the same rows (d455.mp4)
                    _d455.capture()
            steps += 1
            if os.environ.get("FX_STEP_DUMP"):  # per-step joint/target/body dump to an npz, saved every 100 steps
                import numpy as _np  # noqa: E402

                _rd = base.scene["robot"].data
                _sd = globals().setdefault(
                    "_step_dump",
                    {
                        "names_act": list(obs_builder.act_names),
                        "names_joint": list(base.scene["robot"].joint_names),
                        "names_body": list(base.scene["robot"].body_names),
                    },
                )
                for _k, _v in (
                    ("a_lm", a_lm[0]),  # network target, LadderMan action units (23)
                    ("ref", groups["ref_joint_pos_"][0]),  # clip target, same units: residual = a_lm - ref
                    ("action", action[0]),  # what the benchmark was sent
                    ("q", _rd.joint_pos[0]),
                    ("q_tgt", _rd.joint_pos_target[0]),
                    ("qd", _rd.joint_vel[0]),
                    ("tau", _rd.applied_torque[0]),
                    ("body_pos", _rd.body_pos_w[0]),
                    ("root", _rd.root_pos_w[0]),
                    ("ladder_pos", base.scene["ladder"].data.root_pos_w[0]),
                    ("ladder_quat", base.scene["ladder"].data.root_quat_w[0]),
                    ("clip_t", torch.as_tensor(float(obs_builder.t[0]))),
                ):
                    _sd.setdefault(_k, []).append(_v.detach().float().cpu().numpy())
                if steps % 100 == 0:
                    _np.savez(
                        os.environ["FX_STEP_DUMP"],
                        **{k: (_np.array(v) if isinstance(v[0], str) else _np.stack(v)) for k, v in _sd.items()},
                    )

            # the gate conjuncts, read live so a run that never scores still says how close
            pel = float(base.scene["robot"].data.root_pos_w[0, 2])
            best["pelvis_max"] = max(best.get("pelvis_max", -9e9), pel)
            if a.right_curl is not None and not bool((terminated | truncated).any()):
                _bo, _bg = bulb_state()
                _bulb_log["off_last"] = _bo
                if steps + walk_steps > 15 and not os.environ.get(
                    "FX_WALK_ONLY_GRIP"
                ):  # after 15 steps (the default --curl_ramp)
                    _grip_step(_bg)  # (a walk already ran it); FX_WALK_ONLY_GRIP: the climb keeps the original grip
                _bulb_log["off_max"] = max(_bulb_log["off_max"], _bo)
                if _bg == _bg:
                    _bulb_log["grip_max"] = max(_bulb_log["grip_max"], _bg)
                if os.environ.get(
                    "FX_TRACE_GRIP"
                ):  # which hand, which link presses the bulb (the crush gate watches both)
                    _gl = []
                    for _sn in ("grip_contact", "grip_contact_left"):
                        if _sn in base.scene.sensors.keys():
                            _se = base.scene.sensors[_sn]
                            _fm = _se.data.force_matrix_w[0].norm(dim=-1).amax(dim=-1)  # per hand body
                            _k = int(_fm.argmax())
                            _gl.append((float(_fm[_k]), _sn, _se.body_names[_k]))
                    if _gl and max(g[0] for g in _gl) > float(os.environ["FX_TRACE_GRIP"]):
                        print(f"[GRIP  ] {steps:5d} " + "; ".join(f"{n}: {f:5.1f} N on {b}" for f, n, b in _gl))
                if os.environ.get("FX_HAND_DIAG"):  # CSV path: every step, the right hand and the bulb
                    _hd = _bulb_log.setdefault("diag", {})
                    _rb, _bb = base.scene["robot"], base.scene[_PAYLOAD]
                    _wi3 = _rb.body_names.index("right_wrist_yaw_link")
                    _wp3, _wq3 = _rb.data.body_link_pos_w[0:1, _wi3], _rb.data.body_link_quat_w[0:1, _wi3]
                    _bp3, _bq3 = _bb.data.root_link_pos_w[0:1], _bb.data.root_link_quat_w[0:1]
                    _rel = quat_apply_inverse(_wq3, _bp3 - _wp3)[0]  # bulb root in the wrist frame
                    _seat = _rel - _BULB_P[0]
                    _bv = _bb.data.root_lin_vel_w[0]
                    _hv = (
                        _rb.data.body_link_lin_vel_w[0, _wi3]
                        if hasattr(_rb.data, "body_link_lin_vel_w")
                        else _rb.data.body_lin_vel_w[0, _wi3]
                    )
                    _dt = base.step_dt
                    _acc = (_bv - _hd["bv"]) / _dt if "bv" in _hd else torch.zeros(3, device=base.device)
                    _hd["bv"] = _bv.clone()
                    _m = float(_bb.data.default_mass[0].sum()) if hasattr(_bb.data, "default_mass") else float("nan")
                    _need = _m * (
                        _acc - torch.tensor([0.0, 0.0, -9.81], device=base.device)
                    )  # net force the bulb must get
                    _se3 = base.scene.sensors["grip_contact"]
                    _fm3 = _se3.data.force_matrix_w[0].sum(
                        dim=1
                    )  # [hand bodies, 3]: force ON each hand body FROM the bulb
                    _onb = -_fm3.sum(dim=0)  # force on the bulb from the right hand
                    _pn = quat_apply(_wq3, torch.tensor([[0.0, 1.0, 0.0]], device=base.device))[
                        0
                    ]  # palm normal (world)
                    _f_into_palm = float(-(_onb @ _pn))  # bulb pushed toward the palm = +
                    _f_tan = float((_onb - (_onb @ _pn) * _pn).norm())
                    _n_ct = int((_fm3.norm(dim=-1) > 0.2).sum())
                    _top = sorted(
                        (
                            (float(_fm3[i].norm()), _se3.body_names[i].replace("right_hand_", ""))
                            for i in range(len(_fm3))
                        ),
                        reverse=True,
                    )[:2]
                    _tilt = float(torch.rad2deg(torch.acos(torch.clamp(_pn[2], -1, 1))))
                    _fi = _cup_i
                    _fpos, _ftgt = _rb.data.joint_pos[0, _fi], _rb.data.joint_pos_target[0, _fi]
                    _ftau = _rb.data.applied_torque[0, _fi].abs() / _rb.data.joint_effort_limits[0, _fi].clamp_min(1e-6)
                    if "fh" not in _hd:
                        _hd["fh"] = open(os.environ["FX_HAND_DIAG"], "w")
                        _hd["fh"].write(
                            "step,seat_dx_mm,seat_dy_mm,seat_dz_mm,seat_off_mm,slip_speed,bulb_speed,hand_speed,bulb_acc,need_N,hand_on_bulb_N,other_N,into_palm_N,tangential_N,links_in_contact,top_link,top_link_N,second_link,second_link_N,palm_tilt_deg,finger_err_max_deg,finger_torque_frac_max,hand_on_ladder_N,hand_on_ladder_link\n"
                        )
                    _other = float((_need - _onb).norm())
                    _sl = base.scene.sensors["diag_right_hand_ladder"]
                    _fl = _sl.data.force_matrix_w[0].sum(dim=1).norm(dim=-1)  # [hand bodies]
                    _kl = int(_fl.argmax())
                    _lad_n, _lad_link = (
                        float(_fl[_kl]),
                        _sl.body_names[_kl].replace("right_hand_", "").replace("right_", ""),
                    )
                    _hd["fh"].write(
                        f"{steps},{float(_seat[0]) * 1000:.1f},{float(_seat[1]) * 1000:.1f},{float(_seat[2]) * 1000:.1f},{float(_seat.norm()) * 1000:.1f},"
                        f"{float((_bv - _hv).norm()):.3f},{float(_bv.norm()):.3f},{float(_hv.norm()):.3f},{float(_acc.norm()):.2f},{float(_need.norm()):.2f},"
                        f"{float(_onb.norm()):.2f},{_other:.2f},{_f_into_palm:.2f},{_f_tan:.2f},{_n_ct},{_top[0][1]},{_top[0][0]:.2f},{_top[1][1]},{_top[1][0]:.2f},"
                        f"{_tilt:.1f},{float(torch.rad2deg((_fpos - _ftgt).abs().max())):.1f},{float(_ftau.max()):.2f},{_lad_n:.2f},{_lad_link}\n"
                    )
                    _hd["fh"].flush()
                if os.environ.get("FX_BULB_PRESS"):  # "A:B": what presses the bulb, every step in that window
                    _pa, _pb = (int(v) for v in os.environ["FX_BULB_PRESS"].split(":"))
                    if _pa <= steps <= _pb:
                        _se = base.scene.sensors["grip_contact"]
                        _fv = _se.data.force_matrix_w[0].sum(dim=1)  # [hand bodies, 3]: force on each from the bulb
                        _fn = _fv.norm(dim=-1)
                        _top = sorted(
                            ((float(_fn[i]), _se.body_names[i]) for i in range(len(_fn)) if float(_fn[i]) > 1.0),
                            reverse=True,
                        )[:3]
                        _net = _fv.sum(dim=0)
                        _bb = base.scene[_PAYLOAD]
                        _lz = float(base.scene["ladder"].data.root_pos_w[0, 2])
                        _bp = _bb.data.root_link_pos_w[0]
                        _bax = quat_apply(
                            _bb.data.root_link_quat_w[0:1], torch.tensor([[0.0, 0.0, 1.0]], device=base.device)
                        )[0]
                        _gc = _bp + 0.131 * _bax  # glass centre
                        _rbp = base.scene["robot"]
                        _dz = {
                            n: float((_rbp.data.body_link_pos_w[0, _rbp.body_names.index(n)] - _gc).norm())
                            for n in ("torso_link", "left_wrist_yaw_link", "right_shoulder_yaw_link")
                        }
                        print(
                            f"[PRESS ] {steps:5d} hand links on the bulb: "
                            + (", ".join(f"{b.replace('right_hand_', '')} {f:.0f} N" for f, b in _top) or "none")
                            + f" | net of all hand links {float(_net.norm()):.0f} N (x {float(_net[0]):+.0f} y {float(_net[1]):+.0f} z {float(_net[2]):+.0f})"
                            + f" | glass bottom {(float(_gc[2]) - 0.040 - (_lz + 1.1517)) * 1000:+.0f} mm over the platform top, root {(float(_bp[2]) - 0.021 - (_lz + 1.1517)) * 1000:+.0f}"
                            + f" | bulb speed {float(_bb.data.root_lin_vel_w[0].norm()):.2f} m/s | glass centre to torso {_dz['torso_link']:.2f}, left wrist {_dz['left_wrist_yaw_link']:.2f}, right shoulder {_dz['right_shoulder_yaw_link']:.2f} m"
                        )
                if _bo > 150.0 and _bulb_log["lost_at"] is None:
                    _bulb_log["lost_at"] = steps
                    print(f"[BULB  ] {steps:5d} the bulb is {_bo:.0f} mm from its seat: it has left the hand")
                if os.environ.get("FX_BULB_DEBUG") and steps <= int(os.environ["FX_BULB_DEBUG"]):
                    _rb = base.scene["robot"]
                    _bb = base.scene[_PAYLOAD]
                    _wi2 = _rb.body_names.index("right_wrist_yaw_link")
                    _rel = quat_apply_inverse(
                        _rb.data.body_link_quat_w[0:1, _wi2],
                        _bb.data.root_link_pos_w[0:1] - _rb.data.body_link_pos_w[0:1, _wi2],
                    )[0]
                    _fj = _rb.data.joint_pos[0, _cup_i]
                    _ob2 = obs_builder
                    _qe = _rb.data.joint_pos[0, _ob2.j_fx] - _ob2.ref_joint_pos[_ob2.t][0]
                    _qv = _rb.data.joint_vel[0, _ob2.j_fx]
                    _tg = _rb.data.joint_pos_target[0, _ob2.j_fx] - _rb.data.joint_pos[0, _ob2.j_fx]
                    _k = torch.argsort(_qv.abs(), descending=True)[:5].tolist()
                    print(
                        f"[BULBDBG] {steps:3d} root speed {float(_rb.data.root_lin_vel_w[0].norm()):.2f} m/s, root ang {float(_rb.data.root_ang_vel_w[0].norm()):.2f} rad/s; fastest joints (rad/s | target-pos deg | pos-ref deg): "
                        + ", ".join(
                            f"{_ob2.lm_joint_names[i].replace('_joint', '')} {float(_qv[i]):+.1f} | {float(torch.rad2deg(_tg[i])):+.0f} | {float(torch.rad2deg(_qe[i])):+.0f}"
                            for i in _k
                        )
                    )
                    print(
                        f"[BULBDBG] {steps:3d} bulb in the wrist frame {[round(float(v), 3) for v in _rel]} (seat {[0.119, 0.054, -0.131]}); bulb speed {float(_bb.data.root_lin_vel_w[0].norm()):.2f} m/s; "
                        f"wrist speed {float(_rb.data.body_lin_vel_w[0, _wi2].norm()):.2f} m/s; squeeze {_bg:.1f} N; cup joints (deg) {[round(float(torch.rad2deg(v))) for v in _fj]}"
                    )
                if steps % a.print_every == 0:
                    print(
                        f"[BULB  ] {steps:5d} off seat {_bo:4.0f} mm (max {_bulb_log['off_max']:.0f}); squeeze {_bg:4.1f} N (max {_bulb_log['grip_max']:.1f}, glass limit 50)"
                    )
            if steps % a.print_every == 0:
                print(
                    f"[STEP  ] {steps:5d}  phase {float(obs_builder.t[0]) / obs_builder.motion_len:5.2f}"
                    f"  pelvis {pel:6.3f} m  action |max| {float(action.abs().max()):6.2f}"
                    f"  ladder moved {float((base.scene['ladder'].data.root_pos_w[0] - _lad0).norm()) * 1000:5.0f} mm"
                    f"  root off ref {float((base.scene['robot'].data.root_pos_w[0] - obs_builder.ref_body_pos[obs_builder.t][0, obs_builder.root_mo]).norm()) * 1000:5.0f} mm"
                )

            if a.trace and steps % a.trace == 0:
                _r = base.scene["robot"].data
                _ob = obs_builder
                from isaaclab.utils.math import yaw_quat as _yq  # noqa: E402

                _e = (
                    quat_apply_inverse(_yq(_r.root_quat_w), _r.root_pos_w - _ob.ref_body_pos[_ob.t][:, _ob.root_mo])[0]
                    * 1000
                )
                _g = _r.projected_gravity_b[0]
                _je = _r.joint_pos[0, _ob.j_fx] - _ob.ref_joint_pos[_ob.t][0]
                _top = torch.argsort(_je.abs(), descending=True)[:5].tolist()
                _tau = _r.applied_torque[0, _ob.j_fx].abs() / _r.joint_effort_limits[0, _ob.j_fx]
                _tt = torch.argsort(_tau, descending=True)[:3].tolist()
                print(
                    f"[TRACE ] {steps:4d} root err fwd {float(_e[0]):+5.0f} left {float(_e[1]):+5.0f} up {float(_e[2]):+5.0f} mm; "
                    f"tilt fwd {float(torch.rad2deg(torch.atan2(_g[0], -_g[2]))):+5.1f} side {float(torch.rad2deg(torch.atan2(_g[1], -_g[2]))):+5.1f} deg; joints: "
                    + ", ".join(
                        f"{_ob.lm_joint_names[i].replace('_joint', '')} {float(torch.rad2deg(_je[i])):+.0f}"
                        for i in _top
                    )
                    + "; torque: "
                    + ", ".join(
                        f"{_ob.lm_joint_names[i].replace('_joint', '')} {float(_tau[i]) * 100:.0f}%" for i in _tt
                    )
                )
                _wb = base.scene.sensors["whole_body_contact"]
                _F = _wb.data.net_forces_w[0]
                _W = float(base.scene["robot"].root_physx_view.get_masses().sum()) * 9.81
                _grp = {
                    "L foot": "left_ankle",
                    "R foot": "right_ankle",
                    "L hand": "left_hand|left_wrist",
                    "R hand": "right_hand|right_wrist",
                }
                import re as _re  # noqa: E402

                _o = []
                for _k, _pat in _grp.items():
                    _ids = [j for j, n in enumerate(_wb.body_names) if _re.search(_pat, n)]
                    _f = _F[_ids].sum(0)
                    _o.append(f"{_k} x {float(_f[0]):+.0f} y {float(_f[1]):+.0f} z {float(_f[2]):+.0f}")
                _oth = [
                    (n, float(_F[j].norm()))
                    for j, n in enumerate(_wb.body_names)
                    if not _re.search("ankle|hand|wrist", n) and float(_F[j].norm()) > 20
                ]
                if os.environ.get("FX_TRACE_HAND_LINKS"):
                    _hl = [
                        (n, _F[j])
                        for j, n in enumerate(_wb.body_names)
                        if _re.search("hand|wrist", n) and float(_F[j].norm()) > 5
                    ]
                    if _hl:
                        print(
                            f"[HANDLK] {steps:4d} "
                            + "; ".join(
                                f"{n.replace('_link', '')} ({float(v[0]):+.0f},{float(v[1]):+.0f},{float(v[2]):+.0f})"
                                for n, v in _hl
                            )
                        )
                _ld = base.scene["ladder"].data
                _dl = quat_apply_inverse(_yq(_ld.root_quat_w), _ld.root_pos_w - _lad0[None])[0] * 1000
                _lg = quat_apply_inverse(_ld.root_quat_w, torch.tensor([[0.0, 0.0, -1.0]], device=base.device))[0]
                print(
                    f"[LADDER] {steps:4d} moved in its own frame x {float(_dl[0]):+5.1f} y(climb dir) {float(_dl[1]):+5.1f} z {float(_dl[2]):+5.1f} mm; "
                    f"tilt about x {float(torch.rad2deg(torch.atan2(_lg[1], -_lg[2]))):+.2f} about y {float(torch.rad2deg(torch.atan2(_lg[0], -_lg[2]))):+.2f} deg; "
                    f"speed {float(_ld.root_lin_vel_w[0].norm()) * 1000:.0f} mm/s"
                )
                _lc = base.scene.sensors.get("ladder_contact") if hasattr(base.scene.sensors, "get") else None
                if _lc is not None:
                    _net = _lc.data.net_forces_w[0].sum(0)
                    _fm = (
                        _lc.data.force_matrix_w[0].sum(0) if _lc.data.force_matrix_w is not None else None
                    )  # [robot bodies, 3]
                    _rob = _fm.sum(0) if _fm is not None else torch.zeros(3, device=base.device)
                    _gnd = _net - _rob
                    print(
                        f"[LADFRC] {steps:4d} on the ladder, world N: from the robot x {float(_rob[0]):+.0f} y {float(_rob[1]):+.0f} z {float(_rob[2]):+.0f}; "
                        f"from everything else (floor, fixture) x {float(_gnd[0]):+.0f} y {float(_gnd[1]):+.0f} z {float(_gnd[2]):+.0f}; ladder weight {float(_L_W):.0f}"
                    )
                print(
                    f"[FORCE ] {steps:4d} (N, world; weight {_W:.0f}) "
                    + "; ".join(_o)
                    + ("; other: " + ", ".join(f"{n} {v:.0f}" for n, v in _oth) if _oth else "")
                )
                if os.environ.get("FX_TRACE_COM"):
                    # the trainer-side twin was a LadderMan probe (archived 2026-12-12, in git history): clip frame, x toward the ladder
                    _rb = base.scene["robot"]
                    _mm = _rb.root_physx_view.get_masses().to(base.device)[0]
                    _cw = (_mm[:, None] * _rb.data.body_com_pos_w[0]).sum(0) / _mm.sum()
                    _bnm = list(_rb.body_names)
                    _qi = _rb.data.root_quat_w[:1]
                    _cc = _ob.to_clip(_cw[None], _qi)[0][0]
                    _out = []
                    for _sd in ("left", "right"):
                        _pa = _ob.to_clip(_rb.data.body_link_pos_w[:1, _bnm.index(f"{_sd}_ankle_roll_link")], _qi)[0][0]
                        _pr = _ob.to_clip(
                            _ob.ref_body_pos[_ob.t][:1, _ob.lm_body_names.index(f"{_sd}_ankle_roll_link")], _qi
                        )[0][0]
                        _out.append((_cc - _pa) * 1000)
                        _out.append((_pa - _pr) * 1000)
                    _pc = getattr(obs_builder, "_fx_prev_com", None)
                    _vx = float((_cc - _pc[0])[0] / (0.02 * max(1, steps - _pc[1]))) if _pc is not None else 0.0
                    obs_builder._fx_prev_com = (_cc.clone(), steps)
                    _jn = list(_rb.joint_names)
                    _lf = [j for j, n in enumerate(_jn) if n.startswith("left_hand_")]
                    if _lf:
                        _fq = torch.rad2deg(_rb.data.joint_pos[0, _lf])
                        _ft = _rb.data.applied_torque[0, _lf]
                        print(
                            f"[LFING ] {steps:4d} left finger joints (deg): "
                            + ", ".join(
                                f"{_jn[j].replace('left_hand_', '').replace('_joint', '')} {float(q):+.0f}"
                                for j, q in zip(_lf, _fq)
                            )
                            + f"; hardest finger torque {float(_ft.abs().max()):.2f} N m"
                        )
                    print(
                        f"[COM   ] {steps:4d} com-Lankle x {float(_out[0][0]):+5.0f} z {float(_out[0][2]):+5.0f}  com-Rankle x {float(_out[2][0]):+5.0f} mm  com vx {_vx:+5.2f} m/s"
                        f" | L ankle err x {float(_out[1][0]):+4.0f} y {float(_out[1][1]):+4.0f} z {float(_out[1][2]):+4.0f}  R ankle err x {float(_out[3][0]):+4.0f} y {float(_out[3][1]):+4.0f} z {float(_out[3][2]):+4.0f} mm"
                    )

            if os.environ.get("FX_TRACE_BULB") and steps % int(os.environ["FX_TRACE_BULB"]) == 0:
                from fiatlux_task.tasks.manager_based.fiatlux_task.mdp import rewards as _rw  # noqa: E402

                try:
                    print(
                        f"[BULBSK] {steps:4d} bulb vs socket: position error {float(_rw._bulb_socket_pos_error(base)[0]) * 1000:6.1f} mm (limit 15), "
                        f"orientation error {float(_rw._bulb_socket_ori_error(base)[0]):.3f} rad (limit 0.2)"
                    )
                except Exception as _e:  # a task without a socketed bulb
                    print(f"[BULBSK] not available: {_e!r}"[:160])
            if a.gate_table and steps % a.gate_table == 0:
                from fiatlux_task.tasks.manager_based.fiatlux_task import mdp as _mdp

                _t = base.cfg.terminations.success
                _fp = _real_gate if _real_gate is not None else (_t.func, dict(_t.params or {}))
                print(
                    f"[GATETB] {steps:4d} pelvis {pel:.3f} m | "
                    + " ".join(
                        f"{getattr(_f, '__name__', '?')}={bool(_f(base, **(_p or {}))[0])}"
                        for _f, _p in _mdp.conjuncts_of(*_fp)
                    )
                )
                from fiatlux_task.tasks.manager_based.fiatlux_task.mdp import balance_terms as _bt

                from isaaclab.utils.math import quat_apply as _qa
                from isaaclab.utils.math import quat_apply_inverse as _qai

                _r = base.scene["robot"]
                _ld = base.scene["ladder"]
                (_xl, _xh), (_yl, _yh) = _bt.STEP_LADDER_PLATFORM_FOOTPRINT
                _out = []
                for _fn in ("left_ankle_roll_link", "right_ankle_roll_link"):
                    _i = _r.body_names.index(_fn)
                    for _cx in _bt.FOOT_SOLE_X:
                        for _cy in (-_bt.FOOT_SOLE_HALF_Y, _bt.FOOT_SOLE_HALF_Y):
                            _w = (
                                _r.data.body_pos_w[0, _i]
                                + _qa(
                                    _r.data.body_quat_w[0:1, _i], torch.tensor([[_cx, _cy, 0.0]], device=base.device)
                                )[0]
                            )
                            _l = _qai(_ld.data.root_quat_w[0:1], (_w - _ld.data.root_pos_w[0])[None])[0]
                            _m = {
                                "x_lo": float(_l[0]) - _xl,
                                "x_hi": _xh - float(_l[0]),
                                "y_lo": float(_l[1]) - _yl,
                                "y_hi": _yh - float(_l[1]),
                            }
                            _k = min(_m, key=_m.get)
                            _out.append(
                                f"{_fn.split('_')[0]} {'toe' if _cx == max(_bt.FOOT_SOLE_X) else 'heel'} {'L' if _cy > 0 else 'R'} {_m[_k] * 1000:+.0f} mm ({_k})"
                            )
                print(
                    f"[SOLES ] {steps:4d} margin of each sole corner inside the platform footprint x [{_xl:.3f}, {_xh:.3f}] y [{_yl:.3f}, {_yh:.3f}] (ladder frame; negative = outside): "
                    + "; ".join(_out)
                )
            if _real_gate is not None and not best.get("gate_step"):
                if bool(_real_gate[0](base, **_real_gate[1])[0]):
                    best["gate_step"] = steps
                    print(f"[GATE  ] the task's success gate is true at step {steps} (pelvis {pel:.3f} m); continuing")
            done = terminated | truncated
            ep_steps = locals().get("ep_steps", 0) + 1
            ep_best = max(locals().get("ep_best", -9e9), pel)
            at_end = a.stop_at_clip_end and int(obs_builder.t[0]) >= obs_builder.motion_len - 1
            if at_end and not bool(done.any()):
                _ref_end = float(obs_builder.ref_body_pos[obs_builder.t][0, obs_builder.root_mo, 2])
                _fz = [
                    float(base.scene["robot"].data.body_pos_w[0, list(base.scene["robot"].body_names).index(n), 2])
                    for n in ("left_ankle_roll_link", "right_ankle_roll_link")
                ]
                _lz = float(base.scene["ladder"].data.root_pos_w[0, 2])
                print(
                    f"[EPISODE] ankles {_fz[0] - _lz:.3f} / {_fz[1] - _lz:.3f} m above the ladder's base (platform top 1.152, an ankle standing on it about 1.19)"
                )
                print(
                    f"[EPISODE] {gate_hits + 1}: reached the clip's end at step {ep_steps}; pelvis {pel:.3f} m "
                    f"(reference {_ref_end:.3f}), highest {ep_best:.3f} -> {'CLIMBED' if pel > _ref_end - 0.10 else 'not on top'}"
                )
                ep_steps, ep_best = 0, -9e9
                obs, _ = env.reset()
                obs_builder.t[:] = 0
                if a.rsi:
                    apply_rsi()
                obs_builder.reset()
                if a.lm_gains:
                    apply_lm_gains()
                gate_hits += 1
                if gate_hits >= a.episodes:
                    break
                continue
            if bool(done.any()):
                _tm = getattr(base, "termination_manager", None)
                _why = [t for t in (_tm.active_terms if _tm is not None else []) if bool(_tm.get_term(t)[0])]
                print(
                    f"[EPISODE] {gate_hits + 1}: ended at step {ep_steps}, highest pelvis {ep_best:.3f} m -> "
                    + ("SUCCESS (the task's own gate)" if "success" in _why else f"FAILED {_why}")
                )
                ep_steps, ep_best = 0, -9e9
                ids = done.nonzero(as_tuple=False).squeeze(-1)
                why = []
                tm = getattr(base, "termination_manager", None)
                if tm is not None:
                    for term in tm.active_terms:
                        try:
                            if bool(tm.get_term(term)[0]):
                                why.append(term)
                        except Exception:
                            pass
                print(
                    f"[RESET ] step {steps}: {len(ids)} env(s) done "
                    f"(terminated={bool(terminated.any())}, truncated={bool(truncated.any())})"
                    f" reason={why or 'unknown'}"
                )
                if a.rsi:
                    obs_builder.t[ids] = 0  # apply_rsi reads t; reset() would zero it after
                    apply_rsi()  # the env reset restores the benchmark spawn pose
                obs_builder.reset(ids)
                if a.lm_gains:
                    apply_lm_gains()  # the env reset restores the cfg's gains
                gate_hits += 1
                if gate_hits >= a.episodes:
                    break
finally:
    print(f"[RESULT] {steps} steps; highest pelvis {best.get('pelvis_max', float('nan')):.3f} m")
    if a.right_curl is not None:
        print(
            f"[RESULT] bulb: curl {a.right_curl:.3f}"
            + (
                f" (active grip {a.grip_band[0]:.0f}-{a.grip_band[1]:.0f} N, curl ranged {_bulb_log.get('curl_min', a.right_curl):.3f}-{_bulb_log.get('curl_max', a.right_curl):.3f})"
                if a.grip_band
                else ""
            )
            + f"; off seat at the last live step {_bulb_log['off_last']:.0f} mm, max {_bulb_log['off_max']:.0f} mm; "
            f"hardest squeeze {_bulb_log['grip_max']:.1f} N (glass limit 50); "
            + (
                f"LEFT THE HAND at step {_bulb_log['lost_at']}"
                if _bulb_log["lost_at"] is not None
                else "stayed in the hand"
            )
        )
    if _vw is not None:
        _vw.close()
        print(f"[RESULT] wrote video {a.video}")
    if recorder is not None:
        _n_open = recorder.close_in_flight() if hasattr(recorder, "close_in_flight") else 0
        if _n_open:
            print(f"[RESULT] closed {_n_open} episode(s) still running at the step limit as truncated")
        info = recorder.write(a.out, fmt=a.format)
        print(f"[RESULT] wrote bag {info['bag']} ({info['episodes']} episodes)")
    if _ego is not None and len(_ego):
        print(f"[RESULT] wrote head-camera video {_ego.write()} ({len(_ego)} frames)")
    if _d455 is not None and len(_d455):
        print(f"[RESULT] wrote D455 video {_d455.write()} ({len(_d455)} frames)")

env.close()
app.close()
