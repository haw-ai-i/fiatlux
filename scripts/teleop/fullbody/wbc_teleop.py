# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whole-body VR teleoperation: the operator's body drives the G1 through GEAR-SONIC.

Torso, arms and legs all come from the operator at once via encoder mode 2, rather than the legs
coming from a canned clip and the arms from wrist IK.

EXPECT IT TO BE SLOW. A task scene costs about 5x the physics of a bare one -- a substep is
31.4 ms against 6.2 ms -- so it runs at ~11% of real time. The tracker streams in wall clock while
the simulation runs in sim time, so a live operator is about six times too fast and the robot goes
down in roughly four seconds however well it is calibrated. Move at about a sixth of natural
speed.

This is a NEW driver on purpose. ``scripts/teleop/sonic_teleop.py`` stays exactly as it is and
keeps working -- it drives the arms by IK with SONIC handling only the legs, which is a different
control path, and the rail-hand and grasp behaviour tuned there does not carry over here.

Why it must run an XR session: Pico body data only flows while the operator is connected in an
IMMERSIVE session. The bridge coexists with Isaac Sim's own XR session, so the sim has to be the
thing rendering to the headset -- a headless drive loop gets a placeholder skeleton and nothing
else.

Run (three pieces):
    1. the CloudXR runtime                       (see teleop-captures/rail_vr.sh)
    2. conda activate vr_teleop && python body_bridge.py --skeleton
    3. python scripts/teleop/fullbody/wbc_teleop.py --task FIATLUX-S02-ClimbLadder-Teleop-v0

Stand still and face the robot's forward direction for the first second: that frame solves body
scale and the pelvis rest orientation, and sets the heading the clip-free reference is aligned to.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", default="FIATLUX-S02-ClimbLadder-Teleop-v0")
parser.add_argument("--seed", type=int, default=1, help="layout seed")
parser.add_argument("--port", type=int, default=47901, help="UDP port body_bridge streams to")
parser.add_argument("--steps", type=int, default=0, help="0 = run until interrupted")
parser.add_argument("--policy-gains", action="store_true", default=True,
                    help="use the policy's own PD gains (default: on, it survives far longer)")
parser.add_argument("--bench-gains", dest="policy_gains", action="store_false")
parser.add_argument("--calib-frames", type=int, default=50,
                    help="standing frames averaged before control starts")
parser.add_argument("--anchor-yaw", type=float, default=0.0,
                    help="degrees added to the XR anchor yaw on top of the measured alignment. "
                         "180 because the XR stage's forward and the body tracker's root forward "
                         "are ANTIPARALLEL -- aligning yaw alone puts the operator on the far side "
                         "of the robot looking at its front.")
parser.add_argument("--view-offset", type=float, default=0.8,
                    help="how far behind the robot the VR viewpoint sits, metres")
parser.add_argument("--physics-dt", type=float, default=0.010,
                    help="physics timestep; 0.01 halves the substeps per control step")
parser.add_argument("--encode-every", type=int, default=2,
                    help="reuse the encoder token for N control steps (decoder still runs every "
                         "step): the reference barely changes in 20 ms")
parser.add_argument("--no-bulb-hold", action="store_true",
                    help="CONTROL for the bulb-hold fix: leave the rest grip open on tasks that "
                         "spawn with the bulb in hand, which is how it behaved before.")
parser.add_argument("--spawn-standoff", type=float, default=0.0, metavar="M",
                    help="respawn the robot this far from the ladder, on its step-facing side, "
                         "instead of where the task puts it. S02 stands it 0.85 m out, where "
                         "MEASURED the nearest rung is 0.17 m beyond the arm even at 0.65 m -- so "
                         "the robot cannot touch the ladder without leaning, and the policy will "
                         "not lean. Below about 0.50 m the feet start spawning inside the "
                         "ladder's front legs. Driver-side only; the task's own spawn is "
                         "unchanged when this is 0.")
parser.add_argument("--reset-at", type=int, default=0, metavar="STEP",
                    help="TEST HOOK: fire one reset at this control step. The operator triggers "
                         "look no different to the code below, but they cannot be timed from a "
                         "script, so this is how the reset path gets regression-tested headlessly.")
parser.add_argument("--record", action="store_true",
                    help="per-take recording: every start..stop span from the headset's teleop "
                         "menu writes its OWN epNN/ folder with a finalized video, the operator's "
                         "skeleton for that take, a trace, and a meta.json naming the commit that "
                         "produced it. Works on any of the twelve subtasks.")
parser.add_argument("--record-fps", type=int, default=25,
                    help="video frame rate; the control loop is 50 Hz")
parser.add_argument("--record-start", choices=["auto", "toggle"], default="auto",
                    help="auto (default): a take opens the moment driving starts. toggle: "
                         "recording starts OFF and the B button (the UPPER face button, either "
                         "controller) arms it, pressed again to seal the take. Auto-started "
                         "takes contain the calibration and the walk into position; an operator "
                         "who arms it themselves produces takes that need no trimming. B works "
                         "in auto mode too, as pause/resume.")
parser.add_argument("--record-format", choices=["hdf5", "npz"], default="hdf5",
                    help="bag format. hdf5 (default): robomimic-style data/demo_<i> groups. "
                         "npz: a flat numpy archive, readable without h5py. Both score.")
parser.add_argument("--no-record-video", dest="record_video", action="store_false",
                    help="skip the MP4 and write data only. Rendering the follow cam costs sim "
                         "speed, which on a task scene is already the binding constraint.")
parser.add_argument("--record-images", action="store_true",
                    help="also capture the scene's own RGB cameras as JPEGs into "
                         "<take>/images/<camera>/. The file index is the recorded-step counter, "
                         "so frames line up 1:1 with bag rows. Costs sim speed.")
parser.add_argument("--images-stride", type=int, default=5,
                    help="capture every Nth recorded step for --record-images "
                         "(default 5 = 10 Hz at the 50 Hz control rate)")
parser.add_argument("--stop-on-success", dest="stop_on_success",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="seal the take the moment the success gate fires (default on). A take "
                         "that keeps running past it appends a second, failed episode and HALVES "
                         "the take's score.")
parser.add_argument("--out", default=None, help="directory for the trace csv")
parser.add_argument("--no-xr", action="store_true",
                    help="smoke test without a headset: no XR session, drive from whatever is "
                         "pumping the UDP port")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.xr = not args.no_xr
args.device = "cuda:0"
# AppLauncher forces device="cpu" in XR mode unless this is set, and the physics then runs on the
# CPU without saying so.
args.device_explicit = True
app = AppLauncher(args).app

import json  # noqa: E402
import time  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402

import fiatlux_task  # noqa: F401,E402
import fiatlux_teleop  # noqa: F401,E402
import gymnasium as gym  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_sonic_contract import DEFAULT_ANGLES, JOINT_ORDER, MUJOCO_FROM_ISAAC  # noqa: E402
from gear_sonic_pico import PicoSkeletonSource, parse_v3  # noqa: E402
from gear_sonic_policy import GearSonicPolicy  # noqa: E402

from isaaclab.devices.device_base import DeviceBase  # noqa: E402
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg  # noqa: E402
from isaaclab.devices.teleop_device_factory import create_teleop_device  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

_ROW = DeviceBase.MotionControllerDataRowIndex.INPUTS.value
_IDX = DeviceBase.MotionControllerInputIndex
_TR = DeviceBase.TrackingTarget.CONTROLLER_RIGHT
_TL = DeviceBase.TrackingTarget.CONTROLLER_LEFT


@dataclass
class SyncRetargeterCfg(RetargeterCfg):
    """Reads the face buttons off the controllers. Nothing else."""
    retargeter_type: type = None
    sim_device: str = "cpu"


class SyncRetargeter(RetargeterBase):
    """The face buttons: A -> re-zero, B -> record toggle.

    The controller BUTTONS are not on isaacteleop's ControllerTracker -- that only carries grip and
    aim poses. They arrive through Isaac Lab's own OpenXR device, as a data dict keyed by tracking
    target, which is exactly how sonic_teleop reads its record toggle. Creating the device here also
    means Isaac Lab applies the XR anchor from cfg.xr, which is otherwise ignored.

    Split the same way sonic_teleop splits them, so an operator who has used that driver already
    knows these: BUTTON_0 is A (lower), BUTTON_1 is B (upper). Returns both LEVELS -- the edge is
    detected by the caller, because a button sampled every control step would otherwise toggle
    fifty times a second while it is held.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

    @staticmethod
    def _btns(data, target):
        cd = data.get(target) if data else None
        if cd is None or len(cd) <= _ROW:
            return 0.0, 0.0
        inp = cd[_ROW]
        return float(inp[_IDX.BUTTON_0.value]), float(inp[_IDX.BUTTON_1.value])

    @staticmethod
    def _trigger(data, target):
        """Analog trigger, read IN THIS PROCESS.

        This driver used to take the trigger from the bridge's ``grip`` datagram -- which its own
        BodyStream never parsed, so the value was hardcoded 0.0 and the trigger did nothing. The
        path that was measured working reads it HERE instead: Isaac Lab's OpenXR device hands the
        controller row straight to a retargeter, same process as the policy, TRIGGER at index 2.
        SQUEEZE is deliberately left out -- it is easy to press just by holding the controller.
        """
        cd = data.get(target) if data else None
        if cd is None or len(cd) <= _ROW:
            return 0.0
        return float(cd[_ROW][_IDX.TRIGGER.value])

    def retarget(self, data):
        """[A, B, left trigger, right trigger]. The thumbstick is deliberately absent: it never
        reported a single event in a live session on this headset, while the trigger and face
        buttons in the same controller row did."""
        la0, la1 = self._btns(data, _TL)
        ra0, ra1 = self._btns(data, _TR)
        return torch.tensor([max(la0, ra0), max(la1, ra1),
                             self._trigger(data, _TL), self._trigger(data, _TR)],
                            device=self.cfg.sim_device, dtype=torch.float32)

    def get_requirements(self):
        return [RetargeterBase.Requirement.MOTION_CONTROLLER]


SyncRetargeterCfg.retargeter_type = SyncRetargeter


class BodyStream:
    """Latest v3 skeleton datagram, non-blocking.

    Always drains to the newest waiting datagram: the bridge streams at 50 Hz and the sim runs
    slower than real time in VR, so a queue that is read one-per-step falls further behind every
    step and the operator ends up driving the robot from their own past.
    """

    def __init__(self, port: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.latest = None
        self.count = 0
        self.sync = False
        self.grip = (0.0, 0.0)      # left, right analog trigger from the bridge, if it sends any

    def poll(self) -> str | None:
        while True:
            try:
                data, _ = self.sock.recvfrom(8192)
            except BlockingIOError:
                break
            msg = data.decode(errors="ignore")
            if msg.startswith("grip "):
                try:
                    _p = msg.split()
                    self.grip = (float(_p[1]), float(_p[2]))
                except Exception:
                    pass
            elif msg.startswith("sync"):
                self.sync = True           # a controller press, handled once by the caller
            elif msg.startswith("v3 "):
                self.latest = msg
                self.count += 1
        return self.latest


def _default_out() -> str:
    """Where takes land when --out is not given: ``teleop-captures`` BESIDE the repo, never /tmp.

    Outside the git tree on purpose -- a session is gigabytes of video and bags, which does not
    belong in the repo -- and never /tmp, which is tmpfs here, so a reboot would silently destroy
    a session's recordings. Derived from this file's location rather than hardcoded, so it
    follows the checkout instead of assuming one machine's layout, and overridable with
    FIATLUX_CAPTURES_DIR, the same variable sonic_teleop honours.
    """
    import time

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(os.path.dirname(here)))   # scripts/teleop/fullbody
    captures = os.environ.get("FIATLUX_CAPTURES_DIR",
                              os.path.join(os.path.dirname(repo), "teleop-captures"))
    return os.path.join(captures, "wbc-vr", "untitled-%s" % time.strftime("%Y%m%d-%H%M%S"))


def main() -> int:
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = max(1, int(round((1.0 / 50.0) / float(args.physics_dt))))
    for grp in ("policy", "privileged"):
        g = getattr(cfg.observations, grp, None)
        for t in ("ego_rgb", "torso_rgb", "wrist_rgb"):
            if g is not None and getattr(g, t, None) is not None:
                setattr(g, t, None)
    for c in ("torso_camera", "wrist_camera"):
        if getattr(cfg.scene, c, None) is not None:
            setattr(cfg.scene, c, None)
    if args.xr:
        cfg.sim.render.antialiasing_mode = "DLSS"
    # ANCHOR THE VIEW TO THE ROBOT. Without this the viewpoint sits wherever the env defaults put
    # it and the robot walks out of frame. `anchor_prim_path` is Isaac Lab's own support for a
    # viewpoint that tracks a moving prim, which is what a locomotion session needs.
    # NOTE: setting cfg.xr does NOTHING here. That field is read by Isaac Lab's OpenXRDevice,
    # a teleop device class this driver never instantiates, so the anchor was silently ignored and
    # the viewpoint stayed wherever the app put it. The anchor has to be created directly: an
    # XForm plus one carb setting, then moved each step to follow the robot.

    if args.record:
        # RTX video camera in the scene, posed per frame as a follow-cam. 960x544 because a height
        # divisible by 16 avoids an ffmpeg resize pass on every frame.
        from fiatlux_task.viz import make_video_camera_cfg

        cfg.scene.video_cam = make_video_camera_cfg(960, 544)
    if args.spawn_standoff > 0.0 and getattr(cfg.scene, "ladder", None) is not None:
        import math as _math

        from fiatlux_task.tasks.manager_based.fiatlux_task.mdp.place_terms import (
            step_face_dir_from_yaw, yaw_from_quat)

        _lx, _ly = cfg.scene.ladder.init_state.pos[:2]
        _was = _math.dist(cfg.scene.robot.init_state.pos[:2], (_lx, _ly))
        _fx, _fy = step_face_dir_from_yaw(yaw_from_quat(cfg.scene.ladder.init_state.rot))
        _z = cfg.scene.robot.init_state.pos[2]
        cfg.scene.robot.init_state.pos = (_lx + _fx * args.spawn_standoff,
                                          _ly + _fy * args.spawn_standoff, _z)
        print(f"[wbc] spawn moved in: {_was:.2f} m -> {args.spawn_standoff:.2f} m from the "
              "ladder, same facing", flush=True)
    env = gym.make(args.task, cfg=cfg).unwrapped
    env.reset(seed=args.seed)
    robot = env.scene["robot"]

    missing = [j for j in JOINT_ORDER if j not in robot.joint_names]
    if missing:
        print(f"[wbc] robot is missing {len(missing)} policy joints: {missing[:4]}...", flush=True)
        return 1
    body = [n for n in robot.joint_names if n in set(JOINT_ORDER)]
    if [JOINT_ORDER[i] for i in MUJOCO_FROM_ISAAC] != body:
        print("[wbc] JOINT ORDER MAP MISMATCH -- refusing to command the robot", flush=True)
        return 1

    pol = GearSonicPolicy(robot, device=args.device)
    if args.policy_gains:
        pol.apply_policy_gains(robot)
    ids = torch.as_tensor(pol.idx, device=env.device, dtype=torch.long)

    jp = robot.data.joint_pos.clone()
    jp[:, ids] = torch.as_tensor(DEFAULT_ANGLES, device=env.device, dtype=torch.float32)
    robot.write_joint_state_to_sim(jp, torch.zeros_like(robot.data.joint_vel))
    env.sim.forward()

    # The env's own action terms re-apply their joint targets every physics substep, so a target
    # written before env.step() never reaches the robot. The policy owns all 29 body joints here.
    silenced = []
    for name in ("arm_action", "left_arm_action"):
        term = env.action_manager._terms.get(name) if hasattr(env.action_manager, "_terms") else None
        if term is not None:
            term.apply_actions = lambda: None
            silenced.append(name)
    zero_action = torch.zeros((env.num_envs, env.action_space.shape[1]), device=env.device)
    print(f"[wbc] action terms silenced: {silenced or 'none found'}", flush=True)

    def _term_slice(name):
        """Where a named action term sits in the flat action vector.

        Computed from the manager's own term order rather than hardcoded: the action layout
        differs between hands (dex3 vs inspire) and between subtasks.
        """
        off = 0
        for n, t in getattr(env.action_manager, "_terms", {}).items():
            d = int(getattr(t, "action_dim", 0))
            if n == name:
                return slice(off, off + d)
            off += d
        return None

    # HOLD A PRE-GRASPED BULB. Six subtasks spawn with it already in the right hand (the env
    # re-seats it on the live palm through its ``settle_bulb`` event). The hand action terms are
    # NOT silenced -- they read this vector every substep -- so leaving it zero means an open palm,
    # and the payload is lost during the settle before the operator has any control (#102).
    # sonic_teleop solves it the same way: rest grip CLOSED on those legs, and the trigger
    # RELEASES rather than grasps. -1 closes, +1 opens.
    starts_closed = (getattr(getattr(cfg, "events", None), "settle_bulb", None) is not None
                     and not args.no_bulb_hold)
    rest_action = zero_action.clone()
    grip_slices = {n: _term_slice(n) for n in ("hand_action", "left_hand_action")}
    if starts_closed and grip_slices["hand_action"] is not None:
        rest_action[:, grip_slices["hand_action"]] = -1.0
        print("[wbc] this task spawns with the bulb in the RIGHT hand: that hand starts CLOSED, "
              "and the right trigger RELEASES it", flush=True)
    elif starts_closed:
        print("[wbc] task spawns bulb-in-hand but no hand_action term was found -- "
              "the bulb will be dropped at the settle", flush=True)

    RECALIB_FILE = "/tmp/wbc_recalibrate"

    def hands_overhead(msg):
        """Both wrists clearly above the head: a pose nobody strikes by accident."""
        parsed = parse_v3(msg)
        if parsed is None:
            return False
        _, pos, _, _ = parsed
        # Pico/OpenXR is Y-up, so height is index 1. HEAD 15, wrists 20 and 21.
        return pos[20][1] > pos[15][1] + 0.15 and pos[21][1] > pos[15][1] + 0.15

    # XR anchor, created by hand and re-posed to follow the robot.
    _anchor = None
    if args.xr:
        try:
            import carb
            from isaacsim.core.prims import SingleXFormPrim
            _anchor = SingleXFormPrim("/World/XRAnchor", position=(0.0, 0.0, 0.0))
            carb.settings.get_settings().set_string(
                "/xrstage/profile/ar/customAnchor", "/World/XRAnchor")
            print(f"[wbc] XR anchor created, following the robot at "
                  f"{args.view_offset:.1f} m", flush=True)
        except Exception as exc:
            print(f"[wbc] XR anchor failed ({exc}); the view will not follow", flush=True)

    # Isaac Lab teleop device: the only path to the controller buttons, and it also makes the XR
    # anchor in cfg.xr take effect.
    teleop = None
    try:
        devs = env.cfg.teleop_devices.devices
        name = "controller_rel" if "controller_rel" in devs else list(devs)[0]
        devs[name].retargeters = [SyncRetargeterCfg(sim_device=str(env.device),
                                                   retargeter_type=SyncRetargeter)]
        teleop = create_teleop_device(name, devs, {})
        print(f"[wbc] controller device '{name}' up -- A re-zeros, B toggles recording",
              flush=True)
    except Exception as exc:
        print(f"[wbc] controller buttons unavailable ({exc}); use the overhead-hands gesture",
              flush=True)

    stream = BodyStream(args.port)
    # No robot clip: the wrist term is reference ROBOT wrist angles, and a live operator does not
    # supply those. Left unset it stays zero, which IS the default pose's wrists (all six wrist
    # entries of DEFAULT_ANGLES are 0.0), so the hands sit neutral rather than anywhere arbitrary.
    src = PicoSkeletonSource(robot_clip=None)

    print(f"[wbc] waiting for body data on udp://127.0.0.1:{args.port} "
          f"-- start body_bridge.py --skeleton and connect the headset", flush=True)
    print("[wbc] STAND STILL facing the robot's forward direction while it calibrates", flush=True)
    frames, seen = [], 0
    while app.is_running() and len(frames) < args.calib_frames:
        if args.xr:
            env.sim.render()
        msg = stream.poll()
        if msg is not None and stream.count > seen:
            seen = stream.count
            if parse_v3(msg) is not None:
                frames.append(msg)
                if len(frames) % 10 == 0:
                    print(f"[wbc] calibrating {len(frames)}/{args.calib_frames}", flush=True)
    if len(frames) < args.calib_frames:
        print("[wbc] never received body data -- is the bridge running and the headset immersive?",
              flush=True)
        return 1
    # The neutral offset adds a pose stored in the CLIP's world frame to one in the TRACKER's
    # frame, which is not a transform: measured at 69 mm of fore/aft wrist asymmetry against 7 mm
    # for the operator's own pose.
    src.use_neutral_offset = False
    info = src.calibrate(frames[-1])
    # STATURE SCALING OFF. calibrate() solves it, but a bad stature read is worse than no scaling:
    # one run read the operator as 0.65 m and applied a 2.36x factor to every limb. It buys nothing
    # here anyway -- the clip's actor is 1.532 m in skeleton units and the operator measured 1.53,
    # a factor of 1.000. Set src.scale back to info["scale_to_clip"] to re-enable it.
    src.scale = 1.0
    print(f"[wbc] calibrated: operator {info['operator_stature_m']:.2f} m "
          f"(scale {info['scale_to_clip']:.3f}, not applied), "
          f"{info['valid_joints']}/24 joints valid", flush=True)

    src.update(frames[-1])
    src.set_start_heading(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
    print("[wbc] driving -- the robot follows your whole body", flush=True)
    print("[wbc] SYNC: press the right controller's A button, or raise both hands overhead 1 s",
          flush=True)

    _IDENT6 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], np.float32)
    _REF_ROOT_Z = 0.75

    # ---- RESET -------------------------------------------------------------------------------
    # The old handler only re-ran calibration: it never stood the robot up, and it calibrated at
    # the instant the trigger fired, so the hands-overhead gesture captured an ARMS-UP pose as the
    # operator's neutral. Reset is two phases now, and the headset's teleop-menu Reset button is
    # wired to the same path.
    _anchor_q = [np.array([1.0, 0.0, 0.0, 0.0])]
    _robot_q0 = [None]          # the robot's heading when the anchor was last aligned

    def _place_anchor():
        if _anchor is None:
            return
        rp = robot.data.root_pos_w[0].detach().cpu().numpy()
        q = _anchor_q[0]
        # FIRST PERSON FOLLOWS THE ROBOT'S HEADING. Frozen at the calibrated value, the play space
        # keeps pointing where the robot faced when the operator last re-zeroed, so the robot
        # turning underneath them reads as the world rotating and "face the same way as the robot"
        # becomes unachievable. Third person deliberately keeps the fixed orientation: a shot that
        # swings with every sway is unwatchable.
        if abs(args.view_offset) < 0.3 and _robot_q0[0] is not None:
            try:
                from gear_sonic_clip import heading_quat as _hq
                from gear_sonic_clip import quat_inv as _qi2
                from gear_sonic_clip import quat_mul as _qm2

                rq = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
                q = _qm2(_qm2(_hq(rq), _qi2(_robot_q0[0])), q)
            except Exception:
                q = _anchor_q[0]      # a bad frame must not take the session down
        yaw = 2.0 * float(np.arctan2(q[3], q[0]))
        back = abs(args.view_offset)
        try:
            _anchor.set_world_pose(
                position=(float(rp[0]) - back * float(np.cos(yaw)),
                          float(rp[1]) - back * float(np.sin(yaw)), 0.0),
                orientation=(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        except Exception:
            pass

    def _align_anchor():
        """Point the operator's play space the way the robot faces.

        set_start_heading maps the operator's MOTION onto the robot's heading; without this the
        anchor keeps identity orientation and their VIEW stays pinned to world +X, so they face one
        way and drive a robot facing another. The extra 180 deg is not a fudge: the XR stage's
        forward and the tracker's root forward are antiparallel.
        """
        d = src.delta_heading
        if d is None:
            return
        # Aim the play space with the HEADSET's own heading, not the hip-derived root. Anchor =
        # heading(robot) * inverse(head heading) puts the operator's view along the robot's
        # forward by construction. Falls back to the hip-derived delta if the head quaternion is
        # not available yet.
        _hh = src.head_heading()
        if _hh is not None:
            from gear_sonic_clip import heading_quat as _hq1
            from gear_sonic_clip import quat_inv as _qi1
            from gear_sonic_clip import quat_mul as _qm1

            d = _qm1(_hq1(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)),
                     _qi1(_hh))
        extra = np.radians(args.anchor_yaw)
        spin = np.array([np.cos(extra / 2.0), 0.0, 0.0, np.sin(extra / 2.0)])
        from gear_sonic_clip import heading_quat as _hq0
        from gear_sonic_clip import quat_mul as _qm
        _anchor_q[0] = _qm(spin, d)
        _robot_q0[0] = _hq0(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
        print(f"[wbc] anchor aligned to your facing: {src.delta_heading_deg():+.0f} deg",
              flush=True)
        _place_anchor()

    # The payload is held by finger CONTACT alone, so a state write that moves the wrist teleports
    # the hand out from under it -- measured at 0.13 m in a single step -- and the bulb is simply
    # left behind. Reset does exactly that kind of write, so it has to carry the payload along,
    # rigid to the wrist, the way sonic_teleop's _carry_payload does.
    _payload_name = None
    if starts_closed:
        try:
            _payload_name = cfg.events.settle_bulb.params["payload_cfg"].name
        except Exception:
            _payload_name = None
    _ee_bid = robot.body_names.index("right_wrist_yaw_link") \
        if "right_wrist_yaw_link" in robot.body_names else None

    def _carry_payload(write_fn):
        """Run a wrist-moving state write while keeping the in-hand payload with the hand."""
        if _payload_name is None or _ee_bid is None:
            write_fn()
            return
        from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

        payload = env.scene[_payload_name]
        ee = robot.data.body_state_w[:, _ee_bid, 0:7].clone()
        p_rel, q_rel = subtract_frame_transforms(
            ee[:, 0:3], ee[:, 3:7],
            payload.data.root_pos_w.clone(), payload.data.root_quat_w.clone())
        write_fn()
        env.scene.write_data_to_sim()
        env.sim.forward()
        ee = robot.data.body_state_w[:, _ee_bid, 0:7]
        p_new, q_new = combine_frame_transforms(ee[:, 0:3], ee[:, 3:7], p_rel, q_rel)
        payload.write_root_pose_to_sim(torch.cat([p_new, q_new], dim=-1))
        payload.write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device))

    def _stand_robot_up():
        def _write():
            root = robot.data.default_root_state[:1].clone()
            root[:, :3] += env.scene.env_origins[:1]
            robot.write_root_pose_to_sim(root[:, :7])
            robot.write_root_velocity_to_sim(root[:, 7:])
            jp = robot.data.default_joint_pos[:1].clone()
            # Hold the FINGERS where they are. The default pose is an open hand, so resetting
            # every joint prises a carried payload out of the grip: measured, the grip force
            # collapsed 29 N -> 4 N across a reset and the bulb was gone 48 steps later. Only
            # the 29 joints the policy drives get returned to default.
            keep = torch.ones(jp.shape[1], dtype=torch.bool, device=jp.device)
            keep[ids] = False
            jp[:, keep] = robot.data.joint_pos[:1, keep]
            jv = robot.data.default_joint_vel[:1].clone()
            jv[:, keep] = 0.0
            robot.write_joint_state_to_sim(jp, jv)
            robot.set_joint_position_target(jp)

        def _write_scene():
            # EVERYTHING, not just the robot. Standing the robot at its staged pose while the
            # ladder is still lying where it was knocked to is not a reset -- on the on-ladder
            # tasks it puts the robot back on a tread that is no longer there. Every rigid body
            # and articulation in the scene goes back to the pose it spawned at, which for the
            # staged tasks IS the staged layout, because the tiers write it into init_state.
            for _name, _obj in list(getattr(env.scene, "rigid_objects", {}).items()):
                try:
                    _st = _obj.data.default_root_state.clone()
                    _st[:, :3] += env.scene.env_origins
                    _obj.write_root_pose_to_sim(_st[:, :7])
                    _obj.write_root_velocity_to_sim(torch.zeros_like(_st[:, 7:]))
                except Exception as _exc:
                    print(f"[wbc] reset: {_name} not restored ({_exc})", flush=True)
            for _name, _art in list(getattr(env.scene, "articulations", {}).items()):
                if _art is robot:
                    continue
                try:
                    _st = _art.data.default_root_state.clone()
                    _st[:, :3] += env.scene.env_origins
                    _art.write_root_pose_to_sim(_st[:, :7])
                    _art.write_root_velocity_to_sim(torch.zeros_like(_st[:, 7:]))
                    _art.write_joint_state_to_sim(_art.data.default_joint_pos,
                                                  _art.data.default_joint_vel)
                except Exception as _exc:
                    print(f"[wbc] reset: {_name} not restored ({_exc})", flush=True)
            _write()

        _carry_payload(_write_scene)      # or reset silently costs the bulb
        pol.reset()

    _stamp = {"stamp": "nogit"}
    try:
        from fiatlux_teleop.teleop_recording import git_stamp

        _stamp = git_stamp(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))))
    except Exception:
        pass
    if args.out and _stamp["stamp"] != "nogit":
        args.out = f"{args.out.rstrip('/')}-{_stamp['stamp']}"
        print(f"[wbc] session -> {args.out}", flush=True)

    _menu_reset, _menu_take = [False], [0]
    _keepalive = []

    # ---- per-take recording ------------------------------------------------------------------
    # Same shape as the bare-stage driver's, so takes from either are directly comparable: a take
    # is a start..stop span that seals into its own folder the moment it ends, carrying the commit
    # that produced it. The headset's teleop menu already sends start/stop on the same bus as
    # reset, so the operator needs no extra control.
    _take = {"n": 0, "vid": None, "ego": None, "img": None, "nrec": 0, "skel": None,
             "rows": [], "dir": None, "t0": 0.0}

    # The benchmark's own bag recorder. It produces the SAME artefact sonic_teleop does -- a
    # robomimic-style run.h5, a meta.json carrying the task's score, and score_report.txt -- so a
    # whole-body take drops straight into the existing scoring and dataset tooling. write() does
    # the scoring itself; there is no separate step to get wrong.
    _rec = None
    if args.record:
        try:
            from fiatlux_teleop.teleop_recording import TeleopTrajectoryRecorder

            _rec = TeleopTrajectoryRecorder(env, policy_spec="teleop_wholebody", seed=args.seed)
            _rec._meta["code"] = _stamp
        except Exception as exc:
            print(f"[wbc] bag recorder unavailable ({exc}); video and trace only", flush=True)

    # Follow-cam offset expressed in the ROBOT's frame, not the world's: (behind, right, up).
    # A world-fixed offset means a 180 deg turn shows the camera the robot's back, which is
    # exactly when a manipulation take becomes unreviewable. Rotating the offset by the robot's
    # yaw keeps the same over-the-shoulder angle whichever way it faces.
    _CAM_BEHIND, _CAM_RIGHT, _CAM_UP = -2.2, -1.6, 0.9
    # The policy sways continuously, so raw yaw would jitter the camera every frame. Track it
    # with a first-order filter; 0.04 settles a 180 deg turn in about a second at 50 Hz.
    _CAM_YAW_GAIN = 0.04
    _cam_yaw = [None]

    def _follow_pose(rp):
        """(eye, target) for the third-person camera, in the robot's own frame."""
        q = robot.data.root_quat_w[0].detach().cpu().numpy()     # wxyz
        yaw = float(np.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                               1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])))
        if _cam_yaw[0] is None:
            _cam_yaw[0] = yaw
        else:
            # shortest way round, so crossing +-pi does not send the camera the long way
            d = (yaw - _cam_yaw[0] + np.pi) % (2.0 * np.pi) - np.pi
            _cam_yaw[0] += _CAM_YAW_GAIN * float(d)
        c, sn = np.cos(_cam_yaw[0]), np.sin(_cam_yaw[0])
        ex = float(rp[0]) + _CAM_BEHIND * c - _CAM_RIGHT * sn
        ey = float(rp[1]) + _CAM_BEHIND * sn + _CAM_RIGHT * c
        # Aim at the robot itself, not a fixed world height: on the ladder the pelvis reaches
        # 1.9 m, and a camera pointed at 0.8 m would leave the robot at the top of the frame.
        return ((ex, ey, max(0.6, float(rp[2]) + _CAM_UP)),
                (float(rp[0]), float(rp[1]), max(0.4, float(rp[2]) - 0.25)))

    def _take_start():
        if not args.record or _take["dir"] is not None:
            return
        _take["n"] += 1
        d = os.path.join(args.out or _default_out(), f"ep{_take['n']:02d}")
        os.makedirs(d, exist_ok=True)
        _take["vid"] = None
        if args.record_video:
            try:
                from fiatlux_teleop.teleop_recording import StreamingVideoRecorder

                _take["vid"] = StreamingVideoRecorder(env, env.scene["video_cam"],
                                                      os.path.join(d, "video.mp4"),
                                                      fps=args.record_fps)
            except Exception as exc:
                print(f"[wbc] video unavailable ({exc}); recording data only", flush=True)
        # The ego camera is the robot's own head view, and it is the one that always shows the
        # manipulation: the third-person shot is worst at exactly the thing the ladder work is
        # about, which is where a hand or a foot lands. Task scenes carry it; the bare stage
        # does not, so this is silently skipped there.
        _take["ego"] = None
        if args.record_video and "ego_camera" in getattr(env.scene, "sensors", {}):
            try:
                from fiatlux_teleop.teleop_recording import StreamingVideoRecorder

                _take["ego"] = StreamingVideoRecorder(env, env.scene["ego_camera"],
                                                      os.path.join(d, "ego.mp4"),
                                                      fps=args.record_fps)
            except Exception as exc:
                print(f"[wbc] ego video unavailable ({exc})", flush=True)
        _take["img"], _take["nrec"] = None, 0
        if args.record_images:
            try:
                from fiatlux_teleop.teleop_recording import ImageCapture

                _take["img"] = ImageCapture(env, os.path.join(d, "images"),
                                            stride=args.images_stride)
                _cams = ", ".join(_take["img"].cameras) or "no RGB camera in this scene"
                print(f"[wbc] images: {_cams}", flush=True)
            except Exception as exc:
                print(f"[wbc] image capture unavailable ({exc})", flush=True)
        _take["skel"] = open(os.path.join(d, "skeleton.txt"), "w")
        _take["rows"], _take["dir"], _take["t0"] = [], d, time.perf_counter()
        print(f"[wbc] TAKE {_take['n']} recording -> {d}", flush=True)

    def _take_stop():
        if not args.record or _take["dir"] is None:
            return
        d, secs = _take["dir"], time.perf_counter() - _take["t0"]
        for _which in ("vid", "ego"):
            if _take.get(_which) is not None:
                try:
                    _take[_which].write()
                except Exception as exc:
                    print(f"[wbc] {_which} video close failed: {exc}", flush=True)
        if _take["skel"] is not None:
            _take["skel"].close()
        with open(os.path.join(d, "trace.csv"), "w") as fh:
            fh.write("t,pelvis_z\n")
            for r in _take["rows"]:
                fh.write(f"{r[0]:.4f},{r[1]:.4f}\n")
        low = min((r[1] for r in _take["rows"]), default=0.0)
        score = None
        if _rec is not None:
            # write() writes the bag, embeds the score in meta.json and emits score_report.txt --
            # the same artefact sonic_teleop produces, so this drops into the existing tooling.
            try:
                _rec.mark_episode_end()
                info = _rec.write(d, fmt=args.record_format)
                score = (info.get("score") or {}).get("mean_score")
                _rec.reset_buffers()
            except Exception as exc:
                print(f"[wbc] bag write failed: {exc}", flush=True)
        if score is None:
            # no bag: still leave a meta so the take is self-describing
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"take": _take["n"], "task": args.task, "seed": args.seed,
                           "seconds": round(secs, 1), "steps": len(_take["rows"]),
                           "lowest_pelvis_z": round(low, 3), "fell": bool(low < 0.45),
                           "commit": _stamp.get("commit"), "branch": _stamp.get("branch"),
                           "dirty": _stamp.get("dirty"),
                           "driver": os.path.basename(__file__)}, fh, indent=2)
        tag = f"score{score:.2f}" if score is not None else ("fell" if low < 0.45 else "stood")
        try:
            os.rename(d, f"{d}_{tag}")
        except OSError:
            pass
        print(f"[wbc] TAKE {_take['n']} sealed: {secs:.0f}s, {len(_take['rows'])} steps, {tag}"
              + ("" if score is not None else "  (no bag)"), flush=True)
        if _take.get("img") is not None:
            print(f"[wbc] images: {len(_take['img'])} frames per camera", flush=True)
        _take["vid"], _take["skel"], _take["dir"], _take["rows"] = None, None, None, []
        _take["img"], _take["ego"] = None, None

    def _on_teleop_command(event):
        msg = str(event.payload.get("message", "")).lower()
        if "reset" in msg:
            _menu_reset[0] = True
        elif "start" in msg:
            _menu_take[0] = 1
        elif "stop" in msg:
            _menu_take[0] = -1

    try:
        import carb as _carb
        from omni.kit.xr.core import XRCore as _XRCore

        _keepalive.append(
            _XRCore.get_singleton().get_message_bus().create_subscription_to_pop_by_type(
                _carb.events.type_from_string("teleop_command"), _on_teleop_command))
        print("[wbc] teleop menu wired -- Reset in the headset menu resets the robot", flush=True)
    except Exception as exc:
        print(f"[wbc] teleop menu unavailable ({exc}) -- hold both hands overhead to reset",
              flush=True)

    _align_anchor()

    if args.record and args.record_start == "auto":
        # Open one immediately; menu Start/Stop and the B button segment further takes. Relying on
        # Start alone means a session where it never arrives records nothing. Under
        # --record-start toggle the operator arms the first take themselves.
        _take_start()
    elif args.record:
        print("[wbc] recording ARMED but not rolling -- press B to start the first take",
              flush=True)

    rows, k, down = [], 0, False
    _gesture, _b_prev, _grip_seen = [0], [False], [False]
    _await_neutral, _neutral_n, _last_msg = 0, 0, [None]
    _wr = []
    while app.is_running() and (args.steps == 0 or k < args.steps):
        msg = stream.poll()
        # The controller is polled OUTSIDE the body-data block, for the same reason the reset
        # triggers are: after a bad fall the tracker often reports nothing, and that is exactly
        # when the operator reaches for a button.
        btn = None
        if teleop is not None:
            try:
                btn = teleop.advance()
            except Exception:
                btn = None
        if btn is not None and len(btn) > 1:
            # B (upper) arms and seals a take. RISING EDGE only: the level is read every control
            # step, so a held button would otherwise toggle fifty times a second.
            _b_now = float(btn[1]) > 0.5
            if _b_now and not _b_prev[0]:
                _menu_take[0] = -1 if _take["dir"] is not None else 1
            _b_prev[0] = _b_now
        if msg is not None:
            src.update(msg)
            # Hold both hands above your head for ~1 s to re-calibrate, or touch the sentinel file.
            # Calibration is otherwise fixed at startup, and a startup pose that was not a clean
            # stand is baked in for the session (one run read the operator as 0.65 m and applied a
            # 2.36x scale to every limb).
            if btn is not None and float(btn[0]) > 0.5:
                _gesture[0] = 999          # controller button
            elif stream.sync:
                stream.sync = False
                _gesture[0] = 999          # a controller press counts the same as the gesture
            elif hands_overhead(msg):
                _gesture[0] += 1
            else:
                _gesture[0] = 0
            _last_msg[0] = msg

        # Reset triggers, checked OUTSIDE the body-data block: after a bad fall the tracker often
        # reports nothing, and that is exactly when the menu button is the only way back.
        _scripted = bool(args.reset_at) and k == args.reset_at
        if (_menu_reset[0] or _gesture[0] > 50 or os.path.exists(RECALIB_FILE) or _scripted) \
                and not _await_neutral:
            how = ("menu" if _menu_reset[0] else "gesture" if _gesture[0] > 50
                   else "file" if os.path.exists(RECALIB_FILE) else "scripted")
            _menu_reset[0], _gesture[0], _await_neutral, _neutral_n = False, 0, 1, 0
            try:
                was = float(robot.data.root_pos_w[0, 2])
                _stand_robot_up()
                print(f"[wbc] RESET ({how}) -- pelvis {was:.2f} m -> "
                      f"{float(robot.data.root_pos_w[0, 2]):.2f} m. Now LOWER YOUR ARMS and stand "
                      "still; I will re-zero to you.", flush=True)
            except Exception as exc:
                print(f"[wbc] reset failed: {exc}", flush=True)
                _await_neutral = 0
            try:
                os.remove(RECALIB_FILE)
            except OSError:
                pass
        elif _await_neutral and _last_msg[0] is not None:
            # Never calibrate while the hands are up -- that captures an arms-up neutral, and then
            # every later arm raise stacks on top of a raised reference.
            _neutral_n = 0 if hands_overhead(_last_msg[0]) else _neutral_n + 1
            if _neutral_n >= 25:
                _await_neutral, _neutral_n = 0, 0
                try:
                    info = src.calibrate(_last_msg[0])
                    src.set_start_heading(
                        robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
                    _align_anchor()
                    print(f"[wbc] RE-ZEROED: operator {info['operator_stature_m']:.2f} m "
                          "-- mirroring again", flush=True)
                except Exception as exc:
                    print(f"[wbc] re-zero failed: {exc}", flush=True)
        q_w = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
        sj, so, sw = src.terms(0, q_w)
        if sj is None:
            env.step(rest_action)
            continue
        enc = GearSonicPolicy.encoder_obs_clip(
            mode="smpl", smpl_joints_hist=sj, smpl_orn_hist=so, wrists_hist=sw,
            motion_q_hist=[np.zeros(29, np.float32)] * 10,
            motion_dq_hist=[np.zeros(29, np.float32)] * 10,
            # A 6D rotation of ZEROS is not a rotation, it is degenerate; the identity in the
            # deploy layout is [1,0,0, 1,0,0]. Likewise a reference height of 0 means the floor,
            # not a standing pelvis. Blanking these measurably changed outcomes on the bare stage.
            anchor_orn_hist=[_IDENT6] * 10, anchor_orn=_IDENT6,
            root_z=_REF_ROOT_Z, root_z_hist=[_REF_ROOT_Z] * 10)
        target = pol.step(robot, enc, encode_every=args.encode_every)
        robot.set_joint_position_target(
            torch.as_tensor(target, device=env.device, dtype=torch.float32).unsqueeze(0),
            joint_ids=ids)
        # The trigger RELEASES on bulb-in-hand legs and GRASPS everywhere else, so one control
        # means "do the thing the task needs" rather than a fixed direction.
        _trg = (0.0, 0.0)
        if btn is not None and len(btn) > 3:
            _trg = (float(btn[2]), float(btn[3]))          # in-process: left, right
        elif hasattr(stream, "grip"):
            _trg = tuple(stream.grip)                       # bridge datagram, as a fallback
        if (_trg[0] > 0.05 or _trg[1] > 0.05) and not _grip_seen[0]:
            _grip_seen[0] = True
            print(f"[wbc] TRIGGER received: left {_trg[0]:.2f} right {_trg[1]:.2f}", flush=True)
        for _slot, _t in (("hand_action", _trg[1]), ("left_hand_action", _trg[0])):
            if grip_slices.get(_slot) is None:
                continue
            rest_action[:, grip_slices[_slot]] = (
                (-1.0 + 2.0 * _t) if starts_closed else (1.0 - 2.0 * _t))
        _obs, _rew, _term, _trunc, _extras = env.step(rest_action)
        if _anchor is not None and (k % 5 == 0 or abs(args.view_offset) < 0.3):
            _place_anchor()
        # WRIST TELEMETRY. Settles whether the arms are actually tracked, and whether that changes
        # when the controllers are set down: the skeleton carries a per-joint validity flag, and a
        # joint that is being inferred rather than measured tends to read valid but barely move.
        if msg is not None:
            _pv = parse_v3(msg)
            if _pv is not None:
                _, _wp, _, _wv = _pv
                _wr.append((float(_wv[20]), float(_wv[21]),
                            _wp[20].copy(), _wp[21].copy(), _wp[15].copy()))
        if len(_wr) >= 250:
            _a = np.array([r[2] for r in _wr]); _b = np.array([r[3] for r in _wr])
            _h = np.array([r[4] for r in _wr])
            _va = float(np.mean([r[0] for r in _wr])); _vb = float(np.mean([r[1] for r in _wr]))
            print(f"[wrists] valid L {_va*100:.0f}% R {_vb*100:.0f}%  |  travel over {len(_wr)} "
                  f"frames: L {np.linalg.norm(_a.max(0)-_a.min(0))*1000:.0f} mm "
                  f"R {np.linalg.norm(_b.max(0)-_b.min(0))*1000:.0f} mm "
                  f"(head {np.linalg.norm(_h.max(0)-_h.min(0))*1000:.0f} mm)", flush=True)
            _wr.clear()
        z = float(robot.data.root_pos_w[0, 2])
        rows.append((k * env.step_dt, z, float(torch.linalg.norm(robot.data.root_lin_vel_w[0]))))

        if _menu_take[0]:
            (_take_start if _menu_take[0] > 0 else _take_stop)()
            _menu_take[0] = 0
        if _take["dir"] is not None:
            if _rec is not None:
                try:
                    # extras carries DRIVER signals with a leading env axis, not the env's info
                    # dict -- passing the latter put a scalar "log" entry in the buffer and the
                    # episode split then indexed a 1-D array. What belongs here is what the policy
                    # commanded: the 29 body-joint targets, which the 0-dim action term hides.
                    # rest_action, not zero_action: the grip command lives in it, and a bag
                    # whose actions column is all zeros cannot tell a closed hand from an open one.
                    _rec.record_step(_obs, rest_action, _rew, _term, _trunc,
                                     extras={"sonic_action": torch.as_tensor(
                                         target, device=env.device,
                                         dtype=torch.float32).unsqueeze(0)})
                except Exception as exc:
                    print(f"[wbc] bag step failed, disabling bag: {exc}", flush=True)
                    _rec = None
            _rp = robot.data.root_pos_w[0].detach().cpu().numpy()
            _take["rows"].append((k * env.step_dt, float(_rp[2])))
            if _take.get("img") is not None:
                # indexed by RECORDED steps, not loop steps, so the JPEGs line up with bag rows
                try:
                    _take["img"].maybe_capture(_take["nrec"])
                except Exception:
                    pass
            _take["nrec"] = _take.get("nrec", 0) + 1
            if msg is not None and _take["skel"] is not None:
                _take["skel"].write(msg + "\n")
            if k % max(1, round(50 / args.record_fps)) == 0:
                if _take["vid"] is not None:
                    try:
                        _take["vid"].capture(pose=_follow_pose(_rp))
                    except Exception:
                        pass
                if _take.get("ego") is not None:
                    try:
                        _take["ego"].capture()     # the robot carries this one; no pose to set
                    except Exception:
                        pass
            # One take = ONE episode. The scene does not reset on success here, so recording past
            # the gate appends a second, failed episode and halves the take's score.
            if args.stop_on_success and getattr(_rec, "_gate_fired", False):
                print("[wbc] success gate fired -- sealing the take", flush=True)
                _take_stop()
        if k % 250 == 0:
            # Heading drift, every 5 s. The calibrated delta is frozen at the re-zero, so this
            # grows the moment the operator turns; without it they only ever learn the alignment
            # at the instant they re-zero.
            _he = src.heading_error_deg(robot.data.root_quat_w[0].detach().cpu().numpy()
                                        .astype(np.float64))
            _hs = "" if _he is None else (
                f"  facing {_he:+.0f} deg" + ("  <- press A to re-zero" if abs(_he) > 25 else ""))
            print(f"  t={rows[-1][0]:6.1f}s  pelvis z {z:.2f} m  "
                  f"speed {rows[-1][2]:.2f} m/s  body frames {stream.count}{_hs}", flush=True)
        if z < 0.4 and not down:
            down = True
            print(f"[wbc] robot is down at t={rows[-1][0]:.1f}s -- it keeps driving; "
                  f"reset the session if you want to start over", flush=True)
        elif z > 0.55:
            down = False
        k += 1

    _take_stop()     # an open take at exit would leave an unfinalised video

    if args.out and rows:
        os.makedirs(args.out, exist_ok=True)
        p = os.path.join(args.out, "trace.csv")
        with open(p, "w") as fh:
            fh.write("t,pelvis_z,speed\n")
            for r in rows:
                fh.write(",".join(f"{v:.4f}" for v in r) + "\n")
        print(f"[wbc] trace -> {p}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
