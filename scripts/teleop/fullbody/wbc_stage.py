# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whole-body VR mirroring on a bare stage, built as a proper Isaac Lab environment.

THE SCENE IS THE COST. At the benchmark's own 8 solver iterations a physics substep is 31.4 ms
with the task scene and 6.2 ms without, and that 5x is the difference between running at ~11% of
real time and ~49% with a headset attached. It matters because the tracker streams in WALL CLOCK
while the simulation runs in sim time: at 11% a live body delivers about six frames of motion per
control step, a six-times-speed human, and the robot falls in about four seconds no matter how
well it is calibrated. Only the ladder is needed for climbing work and it is nearly free --
``--ladder`` costs one percentage point, because the 5x is the rest of the scene.

IT MUST BE A ManagerBasedEnv, not a raw ``SimulationContext``. An earlier driver (archived out of
the repo) built on the latter and XR never completed a frame: thousands of
``xrAcquireSwapchainImage(swapchain == NULL)`` errors and no AR view, because the XR frame loop is
driven by the environment class rather than by ``sim.render()``. So this holds nothing but a
ground plane, a light and the robot -- the working XR path at empty-scene speed.

Run it with ``teleop-captures/wbc_stage_vr.sh``.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--port", type=int, default=47901, help="UDP port body_bridge streams to")
parser.add_argument("--hand", default="dex3", choices=["dex3", "inspire"])
parser.add_argument("--steps", type=int, default=0, help="0 = run until interrupted")
parser.add_argument("--calib-frames", type=int, default=50)
parser.add_argument("--physics-dt", type=float, default=0.010)
parser.add_argument("--encode-every", type=int, default=2)
parser.add_argument("--max-frames-per-step", type=int, default=0,
                    help="cap on skeleton frames consumed per control step; this is the cap on how "
                         "fast the reference may move. 0 = uncapped (falls over)")
parser.add_argument("--neutral-offset", action="store_true",
                    help="map the operator's rest pose onto the clip actor's standing pose. OFF "
                         "by default: the clip neutral is stored in the CLIP's own world frame "
                         "(the actor's facing baked in) while the operator's pose is in the "
                         "TRACKER's frame, so adding them mixes two frames. Measured cost with it "
                         "on: the wrists sit 69 mm apart fore/aft and 86 mm apart in drop, "
                         "against 7 mm and 35 mm for the operator's own pose.")
parser.add_argument("--anchor-yaw", type=float, default=180.0,
                    help="degrees added to the XR anchor yaw on top of the measured alignment. "
                         "The default of 180 is not a fudge: the XR stage's forward and the body "
                         "tracker's root forward are ANTIPARALLEL, so aligning yaw alone put the "
                         "operator on the far side of the robot looking at its front -- 'I face "
                         "the robot and the robot faces me'. Measured in the headset, not derived.")
parser.add_argument("--no-anchor-yaw", action="store_true",
                    help="leave the XR anchor unrotated (the old behaviour)")
parser.add_argument("--view-height", type=float, default=0.0,
                    help="raise or lower the viewpoint, metres. With --view-offset 0 the operator "
                         "stands where the robot stands; a human is taller than a G1, so a small "
                         "negative value brings the eyeline down toward the robot's own.")
parser.add_argument("--view-offset", type=float, default=0.8,
                    help="metres behind the robot the viewpoint sits; 0 = on the robot")
parser.add_argument("--scale-to-clip", action="store_true",
                    help="scale the operator's skeleton to the clip actor. OFF by default: a bad "
                         "stature read (1.19 m for a standing operator) inflates every limb "
                         "target, and no scaling beats wrong scaling")
parser.add_argument("--no-xr", action="store_true", help="run without a headset")
parser.add_argument("--measure", action="store_true",
                    help="log the operator's reference joints beside the robot's own links, so "
                         "tracking fidelity can be measured rather than eyeballed")
parser.add_argument("--clip-reference", action="store_true",
                    help="drive the encoder from the SMPL CLIP instead of the operator, through "
                         "the identical measurement path. This is the BASELINE: an SMPL joint and "
                         "a G1 link origin are different physical points, so some rest error is "
                         "inherent and not a defect. Without this number, any operator rest error "
                         "is uninterpretable.")
parser.add_argument("--replay-file", default=None,
                    help="read skeleton frames straight from a capture, ONE per control step, "
                         "instead of over UDP. Measurement must not go through the socket: the "
                         "feeder outruns the consumer, the ~140-datagram kernel buffer fills "
                         "during the clip's still prologue, and everything after is dropped -- "
                         "which reads as a motionless operator and a robot that 'stands'.")
parser.add_argument("--wrist-signs", default="1,-1,1,1,-1,1",
                    help="per-joint sign for the six wrist angles, in block order "
                         "(L_roll,R_roll,L_pitch,R_pitch,L_yaw,R_yaw). The right side is mirrored "
                         "because the OPERATOR is mirrored and the robot is not -- its two wrists "
                         "have identical axes (measured). Change a single entry here rather than "
                         "editing the derivation when one axis turns the wrong way.")
parser.add_argument("--no-wrist", action="store_true",
                    help="feed the wrist block zeros, as before the operator's wrists were wired. "
                         "For measuring whether that block moves the robot's wrists at all.")
parser.add_argument("--leg-gain", type=float, default=1.0,
                    help="amplify how far the reference legs move from the operator's calibrated "
                         "stance. LEAVE AT 1.0. The policy reproduces ~82%% of a commanded lift, "
                         "and it is tempting to give back the missing fifth here -- but that 0.82 "
                         "is the policy protecting its own balance, not a reference that is too "
                         "small. Measured on the leg-lift capture: 1.0 stands (pelvis 0.74 m), "
                         "1.10 falls (0.14 m), 1.25 falls (0.07 m). To get the foot higher, lift "
                         "higher yourself, or give the robot a hand-hold.")
parser.add_argument("--grip-hold", type=float, default=None,
                    help="force both hands to this closure (0 open, 1 grasped) instead of reading "
                         "the triggers. For scripted replays, where there is no operator to pull "
                         "a trigger but the hands still have to hold the rail.")
parser.add_argument("--no-grip", action="store_true",
                    help="ignore the controller triggers instead of driving the hands with them")
parser.add_argument("--ladder-yaw", type=float, default=None,
                    help="ladder yaw in degrees. Default is the benchmark's LADDER_YAW_DEG turned "
                         "180: observed in the headset, the scene's own yaw puts the CLIMBABLE "
                         "face away from a robot approaching along -x, and the benchmark places "
                         "the robot at (0,0) with the ladder at (1.6,0), which is the same "
                         "relative geometry reproduced here.")
parser.add_argument("--ladder-standoff", type=float, default=0.75,
                    help="with --ladder: spawn the robot this far in front of the ladder instead "
                         "of at the origin 1.6 m away. Walking the robot there under teleop at "
                         "half speed burns the session before any climbing is attempted.")
parser.add_argument("--step-box", type=float, default=0.0,
                    help="spawn a kinematic box of this height (m) in front of the robot. Used to "
                         "find the tallest step the policy can actually make, which is the number "
                         "that says what a climbable structure would have to look like.")
parser.add_argument("--ladder", action="store_true",
                    help="add ONLY the step ladder to the bare stage. The task scene costs 5x a "
                         "bare one, but the ladder is a single kinematic body -- this measures "
                         "whether the cost is the ladder or everything else around it.")
parser.add_argument("--guide-protocol", default="lift", choices=["lift", "step"],
                    help="which prompted capture to run. 'lift' = knee raises in place. 'step' = "
                         "stepping UP, which carries the pelvis shift and torso lean that a raise "
                         "does not, and which a synthesised operator cannot fake.")
parser.add_argument("--guide", action="store_true",
                    help="with --capture: run a prompted protocol, showing each instruction in the "
                         "HEADSET and writing phase markers into the capture. Capture mode does "
                         "not drive the robot, so move at natural speed -- the robot's response is "
                         "measured afterwards by replaying the file one frame per control step.")
parser.add_argument("--capture", type=int, default=0,
                    help="record N raw skeleton frames to --out and exit WITHOUT driving the "
                         "robot. For working out the Pico conventions offline instead of guessing "
                         "them on a live operator.")
parser.add_argument("--reset-at", type=int, default=0, metavar="STEP",
                    help="TEST HOOK: fire one reset at this control step. The operator triggers "
                         "cannot be timed from a script, and the file trigger is shared with any "
                         "live session, so this is how the reset path gets tested in isolation.")
parser.add_argument("--record", action="store_true",
                    help="per-take recording, the way sonic_teleop does it: every start..stop span "
                         "from the headset's teleop menu writes its OWN epNN/ folder holding a "
                         "finalized video, the operator's skeleton for that take, and a trace. A "
                         "bad take is deleted on its own without touching the rest of the session.")
parser.add_argument("--record-fps", type=int, default=25,
                    help="video frame rate. The control loop is 50 Hz; halving it keeps the encode "
                         "off the critical path on a stage that already runs at ~49%% of real time.")
parser.add_argument("--foot-ik", action="store_true",
                    help="DIRECT FOOT CONTROL. Solve the six leg joints for the operator's own "
                         "foot displacement and add it to what the policy commands, instead of "
                         "routing it through the encoder. Measured, a 20-50 mm foot command sits "
                         "about 10:1 under the robot's own balance jitter and never reaches the "
                         "foot; this is the same treatment that made the wrists work. The legs "
                         "carry the robot's weight, unlike the wrists, so the offset is BOUNDED "
                         "and the policy keeps authority over the rest of the pose.")
parser.add_argument("--foot-gain", type=float, default=1.0,
                    help="operator foot displacement -> commanded robot foot displacement")
parser.add_argument("--foot-limit", type=float, default=0.25, metavar="M",
                    help="cap on the commanded offset, metres. The default clears ONE LADDER "
                         "TREAD: the ladder's rises are 235-240 mm (steps at z 0.47/0.71/0.94, "
                         "platform 1.18), and a 240 mm lift command delivered 269 mm in about a "
                         "second with the foot free.")
parser.add_argument("--foot-deadband", type=float, default=0.012, metavar="M",
                    help="ignore commands below this, so standing still commands nothing")
parser.add_argument("--foot-offset-clamp", type=float, default=0.5, metavar="RAD",
                    help="most any leg joint may be offset from the policy's own command, in "
                         "total. This is the bound that keeps the policy in charge of balance.")
parser.add_argument("--foot-step-clamp", type=float, default=0.08, metavar="RAD",
                    help="most any leg joint may move in ONE control step (default 0.08 rad). "
                         "This is what makes a large lift safe: the target is held and the loop "
                         "walks to it over ~0.3 s instead of commanding the whole thing at once.")
parser.add_argument("--no-foot-swing-only", dest="foot_swing_only", action="store_false",
                    help="offset a foot even when it is carrying weight or the robot is falling. "
                         "DANGEROUS and off by default: a loaded foot delivered 3 mm of an 80 mm "
                         "command against 98 mm unloaded, so it buys nothing, and taking a leg "
                         "while the robot is going down stops it ever catching itself.")
parser.add_argument("--foot-probe", default="", metavar="AMP,PERIOD,AXIS[,SIDE[,WAVE]]",
                    help="TEST HOOK: drive a waveform instead of the tracker, e.g. 0.04,2.0,z or "
                         "0.24,4.0,z,left,step. WAVE is sin (default) or step -- step holds zero "
                         "for half a period then the full amplitude, which is what measures "
                         "whether a lift REACHES a height and how long it takes to get there.")
parser.add_argument("--hold-base", type=float, default=0.0, metavar="Z",
                    help="TEST HOOK: pin the pelvis at this height every step, so the feet hang "
                         "free. Isolates LOAD as the variable when measuring --foot-ik: on the "
                         "ground a foot carries the robot and cannot be moved by shifting its "
                         "joint targets, and the question is whether an unloaded one can.")
parser.add_argument("--record-start", choices=["auto", "toggle"], default="auto",
                    help="auto (default): a take opens the moment driving starts. toggle: "
                         "recording starts OFF and the B button (the UPPER face button, either "
                         "controller) arms it, pressed again to seal the take. An auto-started "
                         "take contains the calibration and the walk into position; one the "
                         "operator arms themselves needs no trimming. B works in auto mode too, "
                         "as pause/resume.")
parser.add_argument("--no-record-video", dest="record_video", action="store_false",
                    help="skip the MP4 and write the trace and skeleton only. Rendering the follow "
                         "cam costs sim speed, and the stage is already at ~49%% of real time.")
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.xr = not args.no_xr
args.device = "cuda:0"
args.device_explicit = True   # AppLauncher silently forces CPU physics in XR mode otherwise
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from dataclasses import dataclass  # noqa: E402

from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.devices.device_base import DeviceBase, DevicesCfg  # noqa: E402
from isaaclab.devices.openxr.openxr_device import OpenXRDeviceCfg  # noqa: E402
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg  # noqa: E402
from isaaclab.devices.teleop_device_factory import create_teleop_device  # noqa: E402

_ROW = DeviceBase.MotionControllerDataRowIndex.INPUTS.value
_IDX = DeviceBase.MotionControllerInputIndex
_TR = DeviceBase.TrackingTarget.CONTROLLER_RIGHT
_TL = DeviceBase.TrackingTarget.CONTROLLER_LEFT


@dataclass
class GripRetargeterCfg(RetargeterCfg):
    retargeter_type: type = None
    sim_device: str = "cpu"


class GripRetargeter(RetargeterBase):
    """Both controllers' TRIGGER and SQUEEZE, read IN THE SIM PROCESS.

    The first attempt read them in body_bridge.py and forwarded them over UDP, and it never
    worked: isaacteleop's ControllerTracker carries grip and aim POSES, and its snapshot is a
    struct whose inputs live under named fields -- not the array the bridge tried to index. The
    path that does work is the one sonic_teleop uses: Isaac Lab's own OpenXR device hands the
    controller row to a retargeter, with TRIGGER at index 2 and SQUEEZE at 3. Same wire, same
    process as the policy, no datagram in between.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

    @staticmethod
    def _grip(data, target):
        cd = data.get(target) if data else None
        if cd is None or len(cd) <= _ROW:
            return 0.0
        inp = cd[_ROW]
        # TRIGGER ONLY (operator preference). SQUEEZE is deliberately not folded in: it is easy to
        # press incidentally while holding the controller, and a hand that closes when you merely
        # grip the device is worse than one that needs an explicit pull. Add
        # max(..., float(inp[_IDX.SQUEEZE.value])) here to take either.
        return float(inp[_IDX.TRIGGER.value])

    @staticmethod
    def _b(data, target):
        """B, the UPPER face button. BUTTON_1 in sonic_teleop's map; BUTTON_0 is A."""
        cd = data.get(target) if data else None
        if cd is None or len(cd) <= _ROW:
            return 0.0
        return float(cd[_ROW][_IDX.BUTTON_1.value])

    def retarget(self, data):
        import torch as _t

        # [left trigger, right trigger, B on either controller]. The button rides along on the
        # same device because creating a second one would mean a second OpenXR subscription.
        return _t.tensor([self._grip(data, _TL), self._grip(data, _TR),
                          max(self._b(data, _TL), self._b(data, _TR))],
                         device=self.cfg.sim_device, dtype=_t.float32)

    def get_requirements(self):
        return [RetargeterBase.Requirement.MOTION_CONTROLLER]
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isaaclab.envs.mdp as mdp  # noqa: E402
from fiatlux_task.robots.g1 import G1_DEX3_CFG, G1_INSPIRE_CFG  # noqa: E402
from gear_sonic_contract import DEFAULT_ANGLES, JOINT_ORDER, MUJOCO_FROM_ISAAC  # noqa: E402
from gear_sonic_pico import PicoSkeletonSource, parse_v3  # noqa: E402
from gear_sonic_policy import GearSonicPolicy  # noqa: E402

RECALIB_FILE = "/tmp/wbc_recalibrate"
CONTROL_HZ = 50


@configclass
class BareSceneCfg(InteractiveSceneCfg):
    """A ground plane, a light and the robot. Nothing else -- the scene is the cost."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot = G1_DEX3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ladder: RigidObjectCfg | None = None
    step_box: RigidObjectCfg | None = None
    video_cam = None
    # Foot contact, added only when --foot-ik asks for it: direct foot control needs to know
    # which foot is carrying the robot, because a loaded one cannot be moved at all.
    wbc_foot_load = None


@configclass
class ActionsCfg:
    """A manager env requires an action term. This one is silenced at runtime: the policy writes
    joint targets directly, and any action term would overwrite them every physics substep."""

    joints = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.0)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.concatenate_terms = True

    policy = PolicyCfg()


@configclass
class BareEnvCfg(ManagerBasedEnvCfg):
    scene = BareSceneCfg(num_envs=1, env_spacing=4.0)
    observations = ObservationsCfg()
    actions = ActionsCfg()

    def __post_init__(self):
        self.sim.dt = 0.010
        self.decimation = 2
        self.sim.render_interval = self.decimation


class BodyStream:
    """Latest v3 skeleton datagram, non-blocking; always drains to the newest waiting one."""

    def __init__(self, port: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.latest, self.count = None, 0
        self.grip = (0.0, 0.0)      # left, right analog trigger, newest value seen
        self.backlog = 0

    def poll(self, max_frames=0):
        """Take at most ``max_frames`` skeleton frames this step (0 = drain to the newest).

        DEFAULT IS 0, AND THE CAP IS A TRAP. Capping bounds how fast the reference may advance,
        but it does NOT stop the operator moving -- the frames it declines stay in the kernel's
        socket buffer, so every control step the driver falls further behind. At 49% of real time
        the sim takes ~25 steps per wall second while the tracker sends ~70 frames: a cap of 2
        consumes 50 and loses 20 every second. Within a few seconds the reference is seconds
        stale, then the ~140-datagram buffer overflows and the kernel discards the operator's NEW
        motion while the driver is still replaying old poses. Live, that reads as "I lifted my leg
        and the robot did nothing".

        Draining to the newest keeps the reference on the operator's CURRENT pose and cannot
        accumulate latency. The cost is that a fast operator hands the policy several frames of
        motion in one step; the honest answer to that is to move at the rate the sim reports,
        which it prints every 250 steps.
        """
        taken = 0
        while True:
            try:
                data, _ = self.sock.recvfrom(8192)
            except BlockingIOError:
                break
            m = data.decode(errors="ignore")
            if m.startswith("grip "):
                try:
                    _p = m.split()
                    self.grip = (float(_p[1]), float(_p[2]))
                except Exception:
                    pass
                continue
            if m.startswith("v3 "):
                self.latest, self.count = m, self.count + 1
                taken += 1
                if max_frames and taken >= max_frames:
                    break
        self.backlog = 0
        return self.latest


def _default_out() -> str:
    """Where takes land when --out is not given: the repo's own capture tree, never /tmp.

    /tmp is tmpfs on the workstation, so a reboot silently destroys a session's recordings.
    Derived from this file's location rather than hardcoded, so it follows the checkout.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))
    return os.path.join(repo, "teleop-captures", "wbc-stage", "untitled-%s" % __import__("time").strftime("%Y%m%d-%H%M%S"))


def main() -> int:
    cfg = BareEnvCfg()
    cfg.sim.dt = float(args.physics_dt)
    cfg.decimation = max(1, int(round((1.0 / CONTROL_HZ) / float(args.physics_dt))))
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.device = args.device
    if args.hand == "inspire":
        cfg.scene.robot = G1_INSPIRE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    if args.xr:
        cfg.sim.render.antialiasing_mode = "DLSS"

    if args.foot_ik:
        from isaaclab.sensors import ContactSensorCfg

        # NOT named *_contact on purpose. The benchmark's recorder discovers contact sensors by
        # that suffix and reads them through object_contact_forces, which needs a populated
        # filter and raises without one -- this sensor deliberately has no filter, because what
        # it wants is the ground reaction. Naming it out of that pattern keeps a teleop-only
        # sensor out of the benchmark's recording path entirely, with no change to shared code.
        cfg.scene.wbc_foot_load = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
            history_length=1, track_air_time=False)
    if args.ladder:
        # Straight from the task scene's own definition -- same USD, same cm->m scale, same
        # kinematic flag, same pose. A ladder that differs from the benchmark's is not a
        # measurement of anything.
        from fiatlux_task.assets import STEP_LADDER_USD
        from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import (
            LADDER_POSITION,
            LADDER_YAW_DEG,
            _quat_z_deg,
            _spawn_usd_as_rigid_body,
        )

        _yaw = args.ladder_yaw if args.ladder_yaw is not None else LADDER_YAW_DEG + 180.0
        cfg.scene.ladder = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ladder",
            spawn=sim_utils.UsdFileCfg(
                usd_path=STEP_LADDER_USD, func=_spawn_usd_as_rigid_body,
                scale=(0.01, 0.01, 0.01),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=LADDER_POSITION, rot=_quat_z_deg(_yaw)))
        print(f"[stage] ladder added at {LADDER_POSITION}, yaw {_yaw:.0f} deg"
              + ("" if args.ladder_yaw is not None else
                 f" (benchmark's {LADDER_YAW_DEG:.0f} turned 180 so the climbable face is "
                 "toward the robot)"), flush=True)
        if args.ladder_standoff > 0:
            _rx = float(LADDER_POSITION[0]) - abs(args.ladder_standoff)
            _init = cfg.scene.robot.init_state
            cfg.scene.robot = cfg.scene.robot.replace(
                init_state=_init.replace(pos=(_rx, float(LADDER_POSITION[1]), _init.pos[2])))
            print(f"[stage] robot spawned at x={_rx:.2f}, "
                  f"{abs(args.ladder_standoff):.2f} m in front of the ladder", flush=True)

    stamp = {"stamp": "nogit"}
    try:
        from fiatlux_teleop.teleop_recording import git_stamp

        stamp = git_stamp(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))))
    except Exception:
        pass
    if args.out and stamp["stamp"] != "nogit":
        # The session folder carries the code version that produced it. "-dirty" is not decoration:
        # this driver is not committed, so takes recorded now came from no commit at all, and a
        # bare SHA would claim otherwise.
        args.out = f"{args.out.rstrip('/')}-{stamp['stamp']}"
        print(f"[stage] session -> {args.out}", flush=True)

    if args.record:
        from fiatlux_task.viz import make_video_camera_cfg

        cfg.scene.video_cam = make_video_camera_cfg()
        print("[stage] recording armed -- Start in the teleop menu begins a take, Stop ends it",
              flush=True)

    if args.step_box > 0.0:
        _h = float(args.step_box)
        cfg.scene.step_box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/StepBox",
            spawn=sim_utils.CuboidCfg(
                size=(0.40, 0.70, _h),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.42, 0.0, _h / 2.0)))
        print(f"[stage] step box {_h*1000:.0f} mm tall, near edge 0.22 m in front of the robot",
              flush=True)

    env = ManagerBasedEnv(cfg)
    env.reset()
    robot = env.scene["robot"]
    print(f"[stage] bare env: {robot.num_joints} joints, {robot.num_bodies} bodies, "
          f"dt {cfg.sim.dt*1000:.0f} ms x {cfg.decimation} substeps", flush=True)

    missing = [j for j in JOINT_ORDER if j not in robot.joint_names]
    if missing:
        print(f"[stage] robot is missing {len(missing)} policy joints: {missing[:4]}", flush=True)
        return 1
    body = [n for n in robot.joint_names if n in set(JOINT_ORDER)]
    if [JOINT_ORDER[i] for i in MUJOCO_FROM_ISAAC] != body:
        print("[stage] JOINT ORDER MAP MISMATCH -- refusing to command the robot", flush=True)
        return 1

    # Silence the action term: it re-applies its own targets every physics substep.
    for name, term in (env.action_manager._terms.items()
                       if hasattr(env.action_manager, "_terms") else []):
        term.apply_actions = lambda: None
        print(f"[stage] action term '{name}' silenced", flush=True)
    zero_action = torch.zeros((env.num_envs, env.action_manager.total_action_dim),
                              device=env.device)

    pol = GearSonicPolicy(robot, device=args.device)
    pol.apply_policy_gains(robot)
    ids = torch.as_tensor(pol.idx, device=env.device, dtype=torch.long)
    ids_list = list(pol.idx)      # same map as a plain list, for looking a joint's slot up
    jp = robot.data.default_joint_pos.clone()
    jp[:, ids] = torch.as_tensor(DEFAULT_ANGLES, device=env.device, dtype=torch.float32)
    robot.write_joint_state_to_sim(jp, torch.zeros_like(robot.data.joint_vel))
    env.sim.forward()

    # XR anchor, created directly: cfg.xr is only read by Isaac Lab's OpenXRDevice, which this
    # driver does not instantiate, so setting it there is silently ignored.
    anchor = None
    if args.xr:
        try:
            import carb
            from isaacsim.core.prims import SingleXFormPrim
            anchor = SingleXFormPrim("/World/XRAnchor", position=(0.0, 0.0, 0.0))
            carb.settings.get_settings().set_string(
                "/xrstage/profile/ar/customAnchor", "/World/XRAnchor")
            print(f"[stage] XR anchor follows the robot at {args.view_offset:.1f} m", flush=True)
        except Exception as exc:
            print(f"[stage] XR anchor failed ({exc})", flush=True)

    replay = None
    if args.replay_file:
        replay = [ln for ln in open(args.replay_file).read().split("\n") if ln.startswith("v3 ")]
        print(f"[stage] replaying {len(replay)} frames from file, one per control step",
              flush=True)
    # When replaying from a file there is no socket: binding one would both fail against a live
    # session and re-introduce the very transport the file path exists to take out of the loop.
    stream = None if replay else BodyStream(args.port)
    src = PicoSkeletonSource(robot_clip=None)
    print("[stage] encoder mode 2 (smpl): your whole skeleton drives the robot, legs included",
          flush=True)
    print(f"[stage] waiting for body data on udp://127.0.0.1:{args.port}", flush=True)
    frames, seen, frames_seen = [], 0, 0
    if replay:
        frames = replay[:args.calib_frames] * (
            1 + args.calib_frames // max(1, len(replay[:args.calib_frames])))
        frames = frames[:args.calib_frames]
    while app.is_running() and not replay and len(frames) < args.calib_frames:
        env.sim.render()
        m = None if replay else stream.poll(0)
        if m is not None and stream.count > seen:
            seen = stream.count
            if parse_v3(m) is not None:
                frames.append(m)
    if len(frames) < args.calib_frames:
        print("[stage] no body data -- is the bridge running and the headset immersive?",
              flush=True)
        return 1
    # ---- where the operator stands and which way they look ------------------------------------
    # The anchor maps the XR stage into the sim. It was created with identity orientation and only
    # ever had its POSITION updated, so the operator's physical forward mapped to world +X no
    # matter which way they were actually facing, while their MOTION was mapped onto the robot's
    # heading by set_start_heading. Those two must be the same rotation or the operator faces one
    # way and drives a robot facing another.
    anchor_q = [np.array([1.0, 0.0, 0.0, 0.0])]

    def place_anchor():
        if anchor is None:
            return
        rp = robot.data.root_pos_w[0].detach().cpu().numpy()
        q = anchor_q[0]
        # Stand the operator BEHIND the robot along its own heading, not along world -X, so the
        # view stays behind it when it turns.
        yaw = 2.0 * float(np.arctan2(q[3], q[0]))
        back = abs(args.view_offset)
        try:
            anchor.set_world_pose(
                position=(float(rp[0]) - back * float(np.cos(yaw)),
                          float(rp[1]) - back * float(np.sin(yaw)),
                          float(args.view_height)),
                orientation=(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        except Exception:
            pass

    def align_anchor_to_operator():
        """Point the operator's play space the way the robot faces."""
        if args.no_anchor_yaw:
            return
        d = src.delta_heading
        if d is None:
            return
        extra = np.radians(args.anchor_yaw)
        spin = np.array([np.cos(extra / 2.0), 0.0, 0.0, np.sin(extra / 2.0)])
        from gear_sonic_clip import quat_mul as _qm
        anchor_q[0] = _qm(spin, d)
        print(f"[stage] anchor aligned to your facing: {src.delta_heading_deg():+.0f} deg"
              + (f" (+{args.anchor_yaw:.0f} manual)" if args.anchor_yaw else ""), flush=True)
        place_anchor()

    if args.capture:
        # Capture mode used to exit before calibration ever ran, so the anchor kept its identity
        # orientation and the operator stood nose to nose with the robot -- which makes "copy the
        # robot's LEFT knee" read as the mirror image of what is wanted. Calibrate and align here
        # too. The capture itself is unaffected either way (the tracker frame is the tracker
        # frame), but an operator who has to mentally un-mirror the cue will eventually get it
        # wrong, and a labelled capture whose labels are doubted is worthless.
        try:
            src.calibrate(frames[-1])
            if not args.scale_to_clip:
                src.scale = 1.0
            src.update(frames[-1])
            src.set_start_heading(
                robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
            align_anchor_to_operator()
        except Exception as exc:
            print(f"[stage] capture-mode anchor alignment failed ({exc}); "
                  "the view may face the robot rather than share its heading", flush=True)

        print(f"[stage] CAPTURE MODE: recording {args.capture} frames, robot will NOT be driven",
              flush=True)
        print("[stage] stand upright, face forward, arms at your sides, and hold still",
              flush=True)
        rec, seen2 = list(frames), (0 if replay else stream.count)

        # The protocol. Wall-clock seconds, because the operator lives in wall clock -- capture
        # mode does not drive the robot, so nothing here is slowed by the sim rate.
        # Each lift is bracketed by a still phase: the still frames give the rest position the
        # lift is measured against, and without them a "how far did the foot move" question has
        # no zero.
        GUIDE = [("STAND STILL\narms down, face forward", 6.0, "still")]
        if args.guide_protocol == "step":
            # A step is not a knee raise. What makes it a step is the pelvis moving over the
            # support foot and the torso leaning -- exactly the part a scripted operator cannot
            # invent, and the reason the synthesised version fell with no box in the scene.
            for _side in ("RIGHT", "LEFT"):
                for _rep in range(3):
                    # "Stand up ON it" rather than "step onto it": a mimed step raises the foot
                    # but never moves the pelvis, and the pelvis rise IS the weight transfer --
                    # the one thing a synthesised operator cannot fake and the reason for this
                    # capture. A first attempt read -8 to -25 mm of pelvis rise, i.e. none.
                    GUIDE.append((f"STEP UP\n{_side} foot on the step\nSTAND UP ON IT -- "
                                  "all your weight\nand hold",
                                  6.0, f"stepup_{_side.lower()}"))
                    GUIDE.append(("STEP BACK DOWN\nreturn to the SAME SPOT", 4.0, "still"))
        else:
            for _side in ("LEFT", "RIGHT"):
                for _rep in range(3):
                    GUIDE.append((f"LIFT YOUR {_side} KNEE\nas high as is comfortable, and HOLD",
                                  4.0, f"lift_{_side.lower()}"))
                    GUIDE.append(("PUT IT DOWN\nstand still", 3.0, "still"))
        GUIDE.append(("DONE -- you can stop", 3.0, "done"))

        # In-headset prompts. THREE rules learned by crashing the session:
        #   1. show_instruction REQUIRES prim_path_source -- it feeds it straight to a USD CopyPrim,
        #      and None raises inside C++ and takes the process down with a std::system_error that
        #      no Python `except` can catch.
        #   2. Create the widget ONCE. It was being recreated every second for the countdown,
        #      which meant delete_prim + CopyPrim on a live stage once a second; update_instruction
        #      just sets the text.
        #   3. If it fails once, never try again -- retrying every frame is what turned one bad
        #      call into a crash.
        _hud = {"ok": args.xr and anchor is not None, "made": False}

        def _say(text):
            """Put the instruction in front of the operator, not in a terminal they cannot see."""
            print(f"[stage] >>> {' | '.join(text.splitlines())}", flush=True)
            if not _hud["ok"]:
                return
            try:
                from pxr import Gf

                from isaaclab.ui.xr_widgets import show_instruction, update_instruction

                if not _hud["made"]:
                    show_instruction(text, prim_path_source="/World/XRAnchor",
                                     translation=Gf.Vec3d(0.0, 0.35, -1.1),
                                     display_duration=0, font_size=0.13,
                                     target_prim_path="/GuidePrompt")
                    _hud["made"] = True
                else:
                    update_instruction("/GuidePrompt", text)
            except Exception as exc:
                _hud["ok"] = False
                print(f"[stage] headset prompts unavailable ({exc}); follow the console",
                      flush=True)

        # THE ROBOT IS THE PROMPT. The text widget is a nice-to-have that has already taken one
        # session down; this cue uses only write_joint_state_to_sim, which this driver calls on
        # every reset anyway. The robot stands in front of the operator holding the pose being
        # asked for, so "copy the robot" needs no reading and cannot crash the run.
        _demo_pose = {}
        try:
            _jn = robot.joint_names
            _base = robot.data.default_joint_pos[:1].clone()
            for _tag, _side in (("lift_left", "left"), ("lift_right", "right"),
                                ("stepup_left", "left"), ("stepup_right", "right")):
                _q = _base.clone()
                _q[0, _jn.index(f"{_side}_hip_pitch_joint")] = -1.35   # thigh up
                _q[0, _jn.index(f"{_side}_knee_joint")] = 1.70         # knee folded
                _q[0, _jn.index(f"{_side}_ankle_pitch_joint")] = -0.35
                _demo_pose[_tag] = _q
            _demo_pose["still"] = _base.clone()
            _demo_pose["done"] = _base.clone()
        except Exception as exc:
            print(f"[stage] demo poses unavailable ({exc})", flush=True)

        def _show_pose(tag):
            q = _demo_pose.get(tag)
            if q is None:
                return
            try:
                robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            except Exception:
                pass

        gi, gstart, gsaid = 0, time.perf_counter(), None
        if args.guide:
            total = sum(d for _, d, _ in GUIDE)
            print(f"[stage] GUIDED CAPTURE: {len(GUIDE)} phases, about {total:.0f} s. "
                  "Watch the headset for each instruction.", flush=True)
            rec.append(f"# phase {GUIDE[0][2]}")
            _show_pose(GUIDE[0][2])

        while app.is_running() and len(rec) < args.capture:
            env.render() if hasattr(env, "render") else env.sim.render()
            if args.guide:
                el = time.perf_counter() - gstart
                if el >= GUIDE[gi][1]:
                    gi, gstart, el = gi + 1, time.perf_counter(), 0.0
                    if gi >= len(GUIDE):
                        break
                    rec.append(f"# phase {GUIDE[gi][2]}")
                    _show_pose(GUIDE[gi][2])
                    gsaid = None
                left = max(0.0, GUIDE[gi][1] - el)
                line = f"{GUIDE[gi][0]}\n{left:.0f}"
                if line != gsaid:
                    _say(line)
                    gsaid = line
            mm = None if replay else stream.poll(0)
            if mm is not None and stream.count > seen2:
                seen2 = stream.count
                rec.append(mm)
                if not args.guide and len(rec) % 100 == 0:
                    print(f"[stage] captured {len(rec)}/{args.capture}", flush=True)
        path = os.path.join(args.out or "/tmp", "pico_capture.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(rec))
        print(f"[stage] wrote {len(rec)} frames -> {path}", flush=True)
        sys.stdout.flush()
        os._exit(0)

    # The reference neutral: the clip actor's standing pose, which the policy is comfortable in.
    from gear_sonic_smpl import SmplClip as _SC
    try:
        _ref = _SC(os.path.expanduser(
            "~/gear_sonic_clips/walk_forward_amateur_001__A001_smpl.npz"))
        # Frame 353, NOT frame 0. Frame 0 has the actor's wrists 8 cm ABOVE the shoulders -- an
        # arms-UP pose. Using it as the neutral mapped the operator's arms-down stance onto raised
        # arms, so raising an arm added on top of that and the robot toppled. Frame 353 is the
        # actor standing still with the wrists 44 cm below the shoulders.
        _NEUTRAL_FRAME = 353
        _f = min(_NEUTRAL_FRAME, _ref.T - 1)
        _rn = _ref.smpl_joints[_f] - _ref.smpl_joints[_f][0]
        src.set_reference_neutral(_rn)
        print(f"[stage] reference neutral = clip frame {_f} (actor standing, arms down)",
              flush=True)
    except Exception as exc:
        print(f"[stage] no reference neutral ({exc}); sending absolute pose", flush=True)
        src.use_neutral_offset = False
    if not args.neutral_offset:
        src.use_neutral_offset = False
    src.leg_gain = float(args.leg_gain)
    src.use_wrist = not args.no_wrist
    info = src.calibrate(frames[-1])
    if not args.scale_to_clip:
        src.scale = 1.0
    print(f"[stage] calibrated: operator {info['operator_stature_m']:.2f} m, "
          f"scale {src.scale:.3f}{'' if args.scale_to_clip else ' (scaling OFF)'}", flush=True)
    src.update(frames[-1])
    src.set_start_heading(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
    # AFTER calibration, not before: align_anchor_to_operator needs delta_heading, which
    # set_start_heading is what produces. Called earlier it silently returns and the anchor keeps
    # identity orientation -- the facing bug, back again.
    align_anchor_to_operator()
    print("[stage] mirroring -- raise both hands overhead ~1 s to re-sync", flush=True)

    # Paired reference/robot links. Human and G1 proportions differ, so absolute distance means
    # little; what matters is whether a limb MOVES when the operator's does, and the same way.
    PAIRS = [("L_elbow", 18, "left_elbow_link"), ("R_elbow", 19, "right_elbow_link"),
             ("L_wrist", 20, "left_wrist_yaw_link"), ("R_wrist", 21, "right_wrist_yaw_link"),
             ("L_knee", 4, "left_knee_link"), ("R_knee", 5, "right_knee_link"),
             ("L_ankle", 7, "left_ankle_roll_link"), ("R_ankle", 8, "right_ankle_roll_link")]
    pairs = [(n, j, robot.body_names.index(b)) for n, j, b in PAIRS if b in robot.body_names]
    meas = []
    LEG_JOINTS = [f"{s_}_{j}_joint" for s_ in ("left", "right")
                  for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                            "ankle_pitch", "ankle_roll",
                            "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
    leg_ids = [robot.joint_names.index(n) for n in LEG_JOINTS if n in robot.joint_names]
    leg_names = [n for n in LEG_JOINTS if n in robot.joint_names]
    foot_ids = [robot.body_names.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")
                if b in robot.body_names]
    ik_lfoot = robot.body_names.index("left_ankle_roll_link") \
        if "left_ankle_roll_link" in robot.body_names else None
    ik_rfoot = robot.body_names.index("right_ankle_roll_link") \
        if "right_ankle_roll_link" in robot.body_names else None
    # DIRECT FOOT CONTROL. The six joints of each leg, and the body whose position they move.
    IK_LEG_J = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ik_leg_ids = {s_: [robot.joint_names.index(f"{s_}_{j}_joint") for j in IK_LEG_J]
                  for s_ in ("left", "right")
                  if all(f"{s_}_{j}_joint" in robot.joint_names for j in IK_LEG_J)}
    ik_foot_bid = {"left": ik_lfoot, "right": ik_rfoot}
    # ONE damped least-squares step, no iteration and nothing written to the sim. Iterating needs
    # the kinematics to advance between steps, which on a live articulation means teleporting the
    # joints and putting them back twice a frame -- too invasive to do underneath a physics step.
    # The damping is MEASURED instead: at lam 0.02 a single step delivers 96% of a horizontal
    # command and 77-99% of a vertical one. Vertical is the hard direction because a standing leg
    # sits near its extension singularity, where the vertical column of the Jacobian is small:
    # a 30 mm lift costs 0.57 rad of leg travel, a 50 mm lift 0.94. Lowering the damping further
    # does not help, it overshoots -- lam 0.005 turned a 50 mm command into 81 mm.
    IK_LAM = 0.02

    def foot_pos_body(side):
        """This foot's position in the PELVIS frame -- the frame an offset is meaningful in."""
        from isaaclab.utils.math import subtract_frame_transforms

        bid = ik_foot_bid.get(side)
        b = robot.data.root_state_w[:1, 0:7]
        pp, _ = subtract_frame_transforms(b[:, 0:3], b[:, 3:7],
                                          robot.data.body_pos_w[:1, bid],
                                          robot.data.body_quat_w[:1, bid])
        return pp[0].cpu().numpy().astype(float)

    def foot_jac(side):
        """Linear rows of this foot's world-frame Jacobian, leg columns only."""
        bid = ik_foot_bid.get(side)
        cols = [6 + i for i in ik_leg_ids[side]]
        return robot.root_physx_view.get_jacobians()[0, bid, 0:3, :][:, cols]

    def foot_ik_delta(side, err_body):
        """Leg-joint delta that moves this foot by err_body, given in the robot's base frame.

        ONE damped step on the CURRENT error. The loop calls this every control step against a
        held target, so the 50 Hz loop is the iteration -- which is what makes a step-height lift
        reachable at all. A single solve cannot get there: it is a linearisation about a nearly
        straight standing leg, where the vertical column of the Jacobian is small, so 30 mm
        already costs 0.57 rad and 50 mm costs 0.94. As the knee bends the same column grows and
        each further millimetre is cheaper, which only an iterated solve can exploit.

        The Jacobian PhysX hands back is in the WORLD frame -- comparing it against a pelvis-frame
        measurement is what made the first check look like a 100% error when it was only a yaw --
        so the command is rotated into world before the solve.
        """
        bid = ik_foot_bid.get(side)
        if bid is None or side not in ik_leg_ids:
            return None
        from isaaclab.utils.math import quat_apply as _qa

        cols = [6 + i for i in ik_leg_ids[side]]
        dpw = _qa(robot.data.root_quat_w[:1],
                  torch.as_tensor([err_body], device=env.device, dtype=torch.float32))[0]
        J = robot.root_physx_view.get_jacobians()[0, bid, 0:3, :][:, cols]
        dq = J.T @ torch.linalg.solve(
            J @ J.T + (IK_LAM ** 2) * torch.eye(3, device=J.device), dpw)
        return torch.clamp(dq, -args.foot_step_clamp, args.foot_step_clamp).cpu().numpy()

    # Where each foot was when its command left the deadband. The offset is servoed relative to
    # THAT, not to wherever the foot happens to be, or the target would drift with the policy's
    # own leg motion and the lift would never arrive.
    foot_ref = {}
    foot_hold = {}
    # Soft joint limits, so an absolute command can never ask for a pose the leg does not have.
    _jlo, _jhi = {}, {}
    for _s2, _jj in ik_leg_ids.items():
        _lim = robot.data.soft_joint_pos_limits[0, _jj].cpu().numpy()
        _jlo[_s2], _jhi[_s2] = _lim[:, 0].copy(), _lim[:, 1].copy()

    # Which foot is carrying the robot. MEASURED, not inferred from height: on a ladder both
    # feet are on treads at different heights, so "the higher one is swinging" is wrong exactly
    # where it matters. A loaded foot is skipped because it CANNOT be moved -- commanding one up
    # delivered 3 mm of an 80 mm command (gain 0.03), against 98 mm (gain 1.23) unloaded.
    foot_sensor = env.scene.sensors.get("wbc_foot_load") if args.foot_ik else None
    foot_body_row = {}
    if foot_sensor is not None:
        try:
            _bn = foot_sensor.body_names
            foot_body_row = {("left" if n.startswith("left") else "right"): i
                             for i, n in enumerate(_bn)}
            print(f"[stage] foot contact sensor up: {list(_bn)}", flush=True)
        except Exception as exc:
            print(f"[stage] foot contact unavailable ({exc}); the load gate is off", flush=True)
            foot_sensor = None

    # A leg is handed over only after it has been CLEARLY unloaded for this many consecutive
    # control steps, and never while the robot is off its feet.
    SWING_N, SWING_HOLD, UPRIGHT_Z = 15.0, 12, 0.55
    swing_run = {"left": 0, "right": 0}

    def foot_free(side):
        """True when this foot is genuinely swinging and it is safe to take the leg.

        The first version asked only "is this foot under 40 N right now", and that is the wrong
        question in the one case that matters. A robot that has begun to fall has BOTH feet
        unloaded -- so the gate opened exactly when the policy needed its legs to catch itself,
        the legs were driven to an IK solution instead, and it could never recover. Hence three
        conditions rather than one: clearly unloaded, unloaded for a while, and upright.
        """
        if foot_sensor is None or side not in foot_body_row:
            return False
        if float(robot.data.root_pos_w[0, 2]) < UPRIGHT_Z:
            swing_run[side] = 0                # on the floor or on the way there: hands off
            return False
        try:
            f = float(torch.linalg.norm(foot_sensor.data.net_forces_w[0, foot_body_row[side]]))
        except Exception:
            return False
        swing_run[side] = swing_run[side] + 1 if f < SWING_N else 0
        return swing_run[side] >= SWING_HOLD

    foot_probe = None
    if args.foot_probe:
        _fp = args.foot_probe.split(",")
        foot_probe = (float(_fp[0]), float(_fp[1]), _fp[2].strip().lower(),
                      (_fp[3].strip().lower() if len(_fp) > 3 else "left"),
                      (_fp[4].strip().lower() if len(_fp) > 4 else "sin"))
        print(f"[stage] FOOT PROBE: {foot_probe[0]*1000:.0f} mm on {foot_probe[3]} foot, "
              f"{foot_probe[2]} axis, period {foot_probe[1]:.1f}s, {foot_probe[4]}", flush=True)
    foot_log = []

    WRIST_J = ["left_wrist_roll_joint", "right_wrist_roll_joint",
               "left_wrist_pitch_joint", "right_wrist_pitch_joint",
               "left_wrist_yaw_joint", "right_wrist_yaw_joint"]
    wrist_ids = [robot.joint_names.index(n) for n in WRIST_J if n in robot.joint_names]
    wrist_log = []
    # measured from the articulation: roll +/-113 deg, pitch and yaw +/-92.5 deg
    WRIST_LIM_HI = np.array([1.97, 1.97, 1.61, 1.61, 1.61, 1.61], np.float32)
    WRIST_LIM_LO = -WRIST_LIM_HI
    try:
        WRIST_SIGN = np.array([float(v) for v in args.wrist_signs.split(",")], np.float32)
        assert WRIST_SIGN.size == 6
    except Exception:
        WRIST_SIGN = np.ones(6, np.float32)
        print("[stage] bad --wrist-signs; using all +1", flush=True)
    print(f"[stage] wrist signs (L_roll,R_roll,L_pitch,R_pitch,L_yaw,R_yaw) = "
          f"{list(WRIST_SIGN.astype(int))}", flush=True)
    legs = []
    stand29 = [np.asarray(DEFAULT_ANGLES, np.float32)] * 10
    zeros29 = [np.zeros(29, np.float32)] * 10
    # A 6D rotation of ZEROS is not a rotation -- it is degenerate, and the mode-0 blocks are not
    # ignored just because the encoder is in smpl mode (blanking them measurably changed outcomes).
    # The identity rotation is the honest "no relative rotation" value: first two columns of I.
    # Identity in the DEPLOY 6D layout (row-wise pairs): rows (1,0) (0,1) (0,0). Do not "correct"
    # this to [1,0,0, 0,1,0] -- that is the data-collection layout, and the robot falls in 5 s.
    ident6 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], np.float32)
    # Likewise a reference root height of 0 means the floor; the operator's pelvis is ~0.75 m.
    REF_ROOT_Z = 0.75
    # ---- RESET -------------------------------------------------------------------------------
    # What an operator means by "reset" is "put the robot back on its feet and re-zero me to it".
    # The old handler did neither: it only re-ran calibration, and it ran it AT THE MOMENT the
    # hands were overhead -- capturing an arms-up pose as the operator's neutral, which is the
    # documented way to make every later arm raise stack on top of a raised reference and topple
    # the robot. So a reset actively made things worse, which is why it never seemed to work.
    #
    # Reset is therefore two phases: stand the robot up immediately, then wait for the operator to
    # LOWER their arms before taking the new neutral.
    SMPL_HEAD, SMPL_LSH, SMPL_RSH, SMPL_LWR, SMPL_RWR = 15, 16, 17, 20, 21
    HOLD_FRAMES = 25            # ~0.5 s of held gesture, not 50 CONSECUTIVE clean frames
    NEUTRAL_FRAMES = 25

    def stand_robot_up():
        """Back to the spawn pose, zero velocity, policy history dropped."""
        root = robot.data.default_root_state[:1].clone()
        root[:, :3] += env.scene.env_origins[:1]
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        jp = robot.data.default_joint_pos[:1].clone()
        # Only the 29 joints the policy drives go back to default; the fingers stay where they
        # are, so a reset never prises open a hand that is holding something.
        keep = torch.ones(jp.shape[1], dtype=torch.bool, device=jp.device)
        keep[ids] = False
        jp[:, keep] = robot.data.joint_pos[:1, keep]
        jv = robot.data.default_joint_vel[:1].clone()
        jv[:, keep] = 0.0
        robot.write_joint_state_to_sim(jp, jv)
        robot.set_joint_position_target(jp)
        pol.reset()

    def take_neutral(msg):
        info = src.calibrate(msg)
        if not args.scale_to_clip:
            src.scale = 1.0
        src.set_start_heading(robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
        return info

    # The Reset button in the headset's teleop menu publishes "reset" on the XR message bus as a
    # "teleop_command" event. Isaac Lab's OpenXRDevice is what normally listens for it, but this
    # driver runs its own body-tracking pipeline and never creates one -- so the button has been
    # publishing into a void. Subscribe to the same bus directly. (The panel comes from the
    # CloudXR client, not from Kit's XR UI, which this experience disables: xr.ui.enabled = false.)
    menu_reset, menu_take = [False], [0]
    # The subscription object must stay referenced for the life of the run: drop it and the
    # callback is collected and the Reset button goes quiet again.
    keepalive = []

    # ---- per-take recording ------------------------------------------------------------------
    # Same shape as sonic_teleop's: a take is a start..stop span, and each seals into its own
    # folder the moment it ends, so a good take is shareable immediately and a bad one is deleted
    # on its own. The headset's teleop menu already sends start/stop on the same bus as reset, so
    # the operator needs no extra control and no terminal.
    take = {"n": 0, "vid": None, "skel": None, "rows": [], "dir": None, "t0": 0.0}

    # Follow-cam offset expressed in the ROBOT's frame, not the world's: (behind, right, up).
    # A world-fixed offset means a 180 deg turn shows the camera the robot's back, which is
    # exactly when a take becomes unreviewable. Rotating the offset by the robot's yaw keeps the
    # same over-the-shoulder angle whichever way it faces.
    CAM_BEHIND, CAM_RIGHT, CAM_UP = -2.2, -1.6, 0.9
    # The policy sways continuously, so raw yaw would jitter the camera every frame. Track it
    # with a first-order filter; 0.04 settles a 180 deg turn in about a second at 50 Hz.
    CAM_YAW_GAIN = 0.04
    cam_yaw = [None]

    def follow_pose(rp):
        """(eye, target) for the third-person camera, in the robot's own frame."""
        q = robot.data.root_quat_w[0].detach().cpu().numpy()     # wxyz
        yaw = float(np.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                               1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])))
        if cam_yaw[0] is None:
            cam_yaw[0] = yaw
        else:
            # shortest way round, so crossing +-pi does not send the camera the long way
            d = (yaw - cam_yaw[0] + np.pi) % (2.0 * np.pi) - np.pi
            cam_yaw[0] += CAM_YAW_GAIN * float(d)
        c, sn = np.cos(cam_yaw[0]), np.sin(cam_yaw[0])
        ex = float(rp[0]) + CAM_BEHIND * c - CAM_RIGHT * sn
        ey = float(rp[1]) + CAM_BEHIND * sn + CAM_RIGHT * c
        # Aim at the robot itself, not a fixed world height: on the ladder the pelvis reaches
        # 1.9 m, and a camera pointed at 0.8 m would leave the robot at the top of the frame.
        return ((ex, ey, max(0.6, float(rp[2]) + CAM_UP)),
                (float(rp[0]), float(rp[1]), max(0.4, float(rp[2]) - 0.25)))

    def take_start():
        if not args.record or take["dir"] is not None:
            return
        take["n"] += 1
        d = os.path.join(args.out or _default_out(), f"ep{take['n']:02d}")
        os.makedirs(d, exist_ok=True)
        take["vid"] = None
        if args.record_video:
            try:
                from fiatlux_teleop.teleop_recording import StreamingVideoRecorder

                take["vid"] = StreamingVideoRecorder(env, env.scene["video_cam"],
                                                     os.path.join(d, "video.mp4"),
                                                     fps=args.record_fps)
            except Exception as exc:
                print(f"[stage] video unavailable ({exc}); recording data only", flush=True)
        take["skel"] = open(os.path.join(d, "skeleton.txt"), "w")
        take["rows"], take["dir"], take["t0"] = [], d, time.perf_counter()
        print(f"[stage] TAKE {take['n']} recording -> {d}", flush=True)

    def take_stop():
        if not args.record or take["dir"] is None:
            return
        d, secs = take["dir"], time.perf_counter() - take["t0"]
        if take["vid"] is not None:
            try:
                take["vid"].write()
            except Exception as exc:
                print(f"[stage] video close failed: {exc}", flush=True)
        if take["skel"] is not None:
            take["skel"].close()
        with open(os.path.join(d, "trace.csv"), "w") as fh:
            fh.write("t,pelvis_z,left_foot_z,right_foot_z\n")
            for r in take["rows"]:
                fh.write(",".join(f"{v:.4f}" for v in r) + "\n")
        low = min((r[1] for r in take["rows"]), default=0.0)
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump({"take": take["n"], "seconds": round(secs, 1),
                       "steps": len(take["rows"]), "lowest_pelvis_z": round(low, 3),
                       "fell": bool(low < 0.45), "ladder": bool(args.ladder),
                       "step_box_m": args.step_box,
                       "commit": stamp.get("commit"), "branch": stamp.get("branch"),
                       "dirty": stamp.get("dirty"),
                       "driver": os.path.basename(__file__)}, fh, indent=2)
        tag = "fell" if low < 0.45 else "stood"
        try:
            os.rename(d, f"{d}_{tag}_{secs:.0f}s")
        except OSError:
            pass
        print(f"[stage] TAKE {take['n']} sealed: {secs:.0f}s, {len(take['rows'])} steps, {tag}",
              flush=True)
        take["vid"], take["skel"], take["dir"], take["rows"] = None, None, None, []

    def _on_teleop_command(event):
        msg = str(event.payload.get("message", "")).lower()
        if "reset" in msg:
            menu_reset[0] = True
        elif "start" in msg:
            menu_take[0] = 1
        elif "stop" in msg:
            menu_take[0] = -1

    try:
        import carb as _carb
        from omni.kit.xr.core import XRCore as _XRCore

        keepalive.append(
            _XRCore.get_singleton().get_message_bus().create_subscription_to_pop_by_type(
                _carb.events.type_from_string("teleop_command"), _on_teleop_command))
        print("[stage] teleop menu wired -- Reset in the headset menu resets the robot",
              flush=True)
    except Exception as exc:
        print(f"[stage] teleop menu unavailable ({exc}) -- hold both hands overhead to reset",
              flush=True)

    # ---- hands on the triggers ---------------------------------------------------------------
    # The policy owns the 29 BODY joints; the Dex3 fingers are outside that set, so they can be
    # driven independently without touching what the policy commands. Blend each hand between its
    # open and power-grasp presets by that side's trigger, so a half-pull is a half-close.
    grip_ids, grip_open, grip_closed, grip_side = None, None, None, None
    grip_seen = [False]
    if not args.no_grip and args.hand == "dex3":
        try:
            from fiatlux_task.robots.g1 import (
                G1_DEX3_HAND_GRASP,
                G1_DEX3_HAND_OPEN,
                G1_DEX3_LEFT_HAND_GRASP,
                G1_DEX3_LEFT_HAND_OPEN,
            )

            _closed = {**G1_DEX3_LEFT_HAND_GRASP, **G1_DEX3_HAND_GRASP}
            _open = {**G1_DEX3_LEFT_HAND_OPEN, **G1_DEX3_HAND_OPEN}
            _names = [n for n in _closed if n in robot.joint_names]
            grip_ids = [robot.joint_names.index(n) for n in _names]
            grip_open = torch.tensor([[float(_open.get(n, 0.0)) for n in _names]],
                                     device=env.device, dtype=torch.float32)
            grip_closed = torch.tensor([[float(_closed[n]) for n in _names]],
                                       device=env.device, dtype=torch.float32)
            grip_side = torch.tensor([[0.0 if n.startswith("left") else 1.0 for n in _names]],
                                     device=env.device, dtype=torch.float32)
            print(f"[stage] triggers drive {len(_names)} finger joints "
                  "(left trigger = left hand)", flush=True)
        except Exception as exc:
            grip_ids = None
            print(f"[stage] hand grip unavailable ({exc})", flush=True)

    # The device that actually carries the trigger. Built here rather than taken from a task cfg,
    # because the bare stage has no teleop_devices of its own.
    teleop_dev = None
    if grip_ids is not None and args.xr:
        try:
            devs = DevicesCfg(devices={"grip": OpenXRDeviceCfg(
                retargeters=[GripRetargeterCfg(retargeter_type=GripRetargeter,
                                               sim_device=str(env.device))])})
            teleop_dev = create_teleop_device("grip", devs.devices, {})
            print("[stage] controller device up -- pull the TRIGGER to close that hand",
                  flush=True)
        except Exception as exc:
            print(f"[stage] controller device unavailable ({exc}); "
                  "falling back to the bridge's grip datagram", flush=True)

    if args.record and args.record_start == "auto":
        # Open one immediately. Menu Start/Stop and the B button still segment takes after this;
        # without it, a session where Start never reaches the driver would record nothing.
        take_start()
    elif args.record:
        print("[stage] recording ARMED but not rolling -- press B to start the first take",
              flush=True)

    rows, k, t0, last, gest = [], 0, time.perf_counter(), 0, 0
    await_neutral, neutral_n = 0, 0
    arms_down, last_msg, b_prev = [False], [None], [False]
    while app.is_running() and (args.steps == 0 or k < args.steps):
        # Poll the controller ONCE per step, at the top: the record button has to work after a
        # fall, which is exactly when the body tracker reports nothing.
        dev = None
        if teleop_dev is not None:
            try:
                dev = teleop_dev.advance()
            except Exception:
                dev = None
        if dev is not None and len(dev) >= 3:
            # B arms and seals a take. RISING EDGE only: the level is sampled every control step,
            # so a held button would toggle fifty times a second.
            b_now = float(dev[2]) > 0.5
            if b_now and not b_prev[0]:
                menu_take[0] = -1 if take["dir"] is not None else 1
            b_prev[0] = b_now
        if replay:
            m = replay[min(k, len(replay) - 1)]     # exactly one frame per control step
            frames_seen += 1
        else:
            m = stream.poll(args.max_frames_per_step)
        if m is not None:
            src.update(m)
            p = parse_v3(m)
            if p is not None:
                _, pos, _, _ = p
                last_msg[0] = m
                # Unity Y is up. Hold BOTH wrists above the head to reset.
                up = (pos[SMPL_LWR][1] > pos[SMPL_HEAD][1] + 0.10
                      and pos[SMPL_RWR][1] > pos[SMPL_HEAD][1] + 0.10)
                # Decay instead of zeroing: body tracking drops the odd frame, and a counter that
                # resets on any single bad frame can never finish the gesture while a human holds
                # a pose. This tolerates dropouts and still needs a sustained hold.
                gest = min(gest + 1, HOLD_FRAMES) if up else max(gest - 2, 0)
                if gest and gest % 8 == 0 and gest < HOLD_FRAMES and not await_neutral:
                    print(f"[stage] reset gesture {100*gest//HOLD_FRAMES}% -- keep holding",
                          flush=True)
                # arms down: the only pose a new neutral may safely be taken in
                arms_down[0] = (pos[SMPL_LWR][1] < pos[SMPL_LSH][1] - 0.15
                                and pos[SMPL_RWR][1] < pos[SMPL_RSH][1] - 0.15)

        if menu_take[0]:
            (take_start if menu_take[0] > 0 else take_stop)()
            menu_take[0] = 0

        # Reset triggers, checked OUTSIDE the body-data block on purpose: after a bad fall the
        # tracker often has nothing to report, and that is exactly when the menu button is the
        # only way back. The gesture and the file trigger are the fallbacks.
        scripted = bool(args.reset_at) and k == args.reset_at
        if (menu_reset[0] or gest >= HOLD_FRAMES or os.path.exists(RECALIB_FILE) or scripted) \
                and not await_neutral:
            how = ("menu" if menu_reset[0] else "gesture" if gest >= HOLD_FRAMES
                   else "file" if os.path.exists(RECALIB_FILE) else "scripted")
            menu_reset[0], gest, await_neutral, neutral_n = False, 0, 1, 0
            try:
                was = float(robot.data.root_pos_w[0, 2])
                stand_robot_up()
                now = float(robot.data.root_pos_w[0, 2])
                print(f"[stage] RESET ({how}) -- pelvis {was:.2f} m -> {now:.2f} m, back on its "
                      "feet. Now LOWER YOUR ARMS and stand still; I will re-zero to you.",
                      flush=True)
            except Exception as exc:
                print(f"[stage] reset failed: {exc}", flush=True)
                await_neutral = 0
            try:
                os.remove(RECALIB_FILE)
            except OSError:
                pass
        elif await_neutral and last_msg[0] is not None:
            # Do NOT calibrate while the hands are up -- that is what poisoned the neutral.
            neutral_n = neutral_n + 1 if arms_down[0] else 0
            if neutral_n >= NEUTRAL_FRAMES:
                await_neutral, neutral_n = 0, 0
                try:
                    info = take_neutral(last_msg[0])
                    align_anchor_to_operator()
                    print(f"[stage] RE-ZEROED: operator {info['operator_stature_m']:.2f} m "
                          "-- mirroring again", flush=True)
                except Exception as exc:
                    print(f"[stage] re-zero failed: {exc}", flush=True)
        q_w = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
        if args.clip_reference:
            sj, so, sw = _ref.terms(k % max(1, _ref.T), q_w)
        else:
            sj, so, sw = src.terms(0, q_w)
        if sj is not None:
            enc = GearSonicPolicy.encoder_obs_clip(
                mode="smpl", smpl_joints_hist=sj, smpl_orn_hist=so, wrists_hist=sw,
                # MEASURED against the ONNX (see ENCODER_BLOCKS_BY_MODE in the contract): in smpl
                # mode the encoder gathers ONLY smpl_joints, smpl_root_ori and the wrist block.
                # These motion/anchor/root_z arguments are ignored here -- they are kept because
                # the same call serves mode 0, not because they do anything in mode 2. Do not
                # "fix" them again: perturbing them does not move the token by one bit.
                motion_q_hist=stand29, motion_dq_hist=zeros29,
                anchor_orn_hist=[ident6] * 10, anchor_orn=ident6,
                root_z=REF_ROOT_Z, root_z_hist=[REF_ROOT_Z] * 10)
            target = pol.step(robot, enc, encode_every=args.encode_every)
            robot.set_joint_position_target(
                torch.as_tensor(target, device=env.device, dtype=torch.float32).unsqueeze(0),
                joint_ids=ids)
        # DIRECT FOOT CONTROL. Same treatment as the wrists below, with one difference that
        # decides the design: the wrists carry no load, the legs carry the robot. So this ADDS a
        # bounded offset to what the policy commanded rather than replacing it -- the policy keeps
        # authority over the whole pose and only the foot's placement is nudged.
        if args.foot_ik and ik_leg_ids:
            cmd = {}
            if foot_probe is not None:
                _amp, _per, _ax, _sd, _wave = foot_probe
                _ph = ((k / CONTROL_HZ) % max(1e-3, _per)) / max(1e-3, _per)
                _v = (_amp * (1.0 if _ph >= 0.5 else 0.0) if _wave == "step"
                      else _amp * math.sin(2.0 * math.pi * _ph))
                cmd[_sd] = [(_v if _ax == "x" else 0.0), (_v if _ax == "y" else 0.0),
                            (_v if _ax == "z" else 0.0)]
            else:
                _off = src.foot_offsets()
                if _off is not None:
                    for _i, _sd in enumerate(("left", "right")):
                        cmd[_sd] = list(np.asarray(_off[_i], dtype=float) * args.foot_gain)
            for _sd, _dp in cmd.items():
                _dp = np.clip(np.asarray(_dp, dtype=float), -args.foot_limit, args.foot_limit)
                if float(np.linalg.norm(_dp)) < args.foot_deadband:
                    foot_ref.pop(_sd, None)      # command released; next one re-latches
                    continue
                if args.foot_swing_only and not foot_free(_sd):
                    foot_ref.pop(_sd, None)
                    continue
                if _sd not in foot_ref:
                    foot_ref[_sd] = foot_pos_body(_sd)
                    foot_hold[_sd] = np.zeros(len(ik_leg_ids[_sd]))   # a joint-space OFFSET
                # SERVO, not a one-shot: the target is held and the error is re-solved every
                # control step, so the loop itself iterates the IK. A single solve linearises
                # about a nearly straight leg and cannot reach a step height; iterating can,
                # because each degree of knee bend makes the next millimetre cheaper.
                # ADDITIVE, and bounded. Commanding the leg absolutely reaches the target but
                # hands the policy's leg away, and a swing leg the policy cannot use is one it
                # cannot put down to catch itself: measured on the ladder, absolute command fell
                # by t=10s where the same run without it stood for 900 steps. So the offset is
                # added to what the policy commands and clamped, leaving it authority over the
                # rest of the pose. The cost is delivery -- the policy pulls back against the
                # offset, so expect roughly half of a large command to arrive.
                #
                # The iteration is still in COMMANDED space, not measured. Closing the loop on
                # the measured foot looks right and is not: the leg lags its command by 0.33 rad
                # under the policy's gains, so the error never closes, the per-step solve stays
                # pinned at its clamp, and the sum winds to the stops -- every command from 60 to
                # 240 mm ran away to 340-480 mm that way.
                _J = foot_jac(_sd)
                _pred_w = (_J @ torch.as_tensor(foot_hold[_sd],
                                                device=env.device, dtype=torch.float32))
                from isaaclab.utils.math import quat_apply as _qa2, quat_conjugate as _qc2

                _pred = _qa2(_qc2(robot.data.root_quat_w[:1]),
                             _pred_w.unsqueeze(0))[0].cpu().numpy().astype(float)
                _err = _dp - _pred
                _dq = foot_ik_delta(_sd, _err)
                if _dq is None:
                    continue
                _jids = ik_leg_ids[_sd]
                # ABSOLUTE command, which is what makes a large lift converge. Two weaker
                # formulations were measured first and both fail:
                #   base + one solve    -- a proportional term against a policy that keeps
                #                          commanding the leg back down. A 240 mm lift stalled
                #                          at 137 mm, wherever the two balanced.
                #   base + accumulated  -- integrates, but the leg's own tracking lag keeps the
                #                          error large while the sum grows, so it wound up to
                #                          the clamp and every command overshot to ~465 mm.
                # Commanding the leg absolutely removes the competing term: this is Newton IK
                # stepped by the control loop, with the MEASURED foot as feedback, so it stops
                # when the foot arrives. The policy loses this leg while the command is held --
                # acceptable only because the swing-leg gate means it is not carrying anything.
                foot_hold[_sd] = np.clip(foot_hold[_sd] + _dq,
                                         -args.foot_offset_clamp, args.foot_offset_clamp)
                # the policy's own command for these joints is what the offset is added TO
                _base = np.array([float(target[ids_list.index(j)]) if j in ids_list
                                  else float(robot.data.joint_pos[0, j]) for j in _jids])
                robot.set_joint_position_target(
                    torch.as_tensor(np.clip(_base + foot_hold[_sd], _jlo[_sd], _jhi[_sd]),
                                    device=env.device, dtype=torch.float32).unsqueeze(0),
                    joint_ids=_jids)
                if args.measure and ik_foot_bid.get(_sd) is not None:
                    # Joint-space tracking goes in the log too: if the foot does not move it
                    # matters whether the JOINTS did not move (the IK or the write is wrong) or
                    # whether they did and the foot stayed (the floor is holding it).
                    _ach = foot_pos_body(_sd) - foot_ref[_sd]
                    foot_log.append((k / CONTROL_HZ, _sd, float(_dp[0]), float(_dp[2]),
                                     float(_ach[0]), 0.0, float(_ach[2]),
                                     float(np.abs(_dq).max()),
                                     float(np.abs(robot.data.joint_pos[0, _jids].cpu().numpy()
                                                  - foot_hold[_sd]).max())))

        # DIRECT WRIST CONTROL. The encoder's wrist block is the intended route and it does not
        # work: measured A/B on the same capture, feeding the operator's wrists moves the robot's
        # ROLL a lot (range 0.52 -> 1.05 rad) and pitch/yaw almost not at all (0.37 -> 0.43),
        # though the commanded pitch and yaw had comparable range. The policy does not act on
        # those two. They are ordinary joints and the wrists carry no balance load, so writing
        # them after the policy costs nothing and gives 1:1 mirroring.
        if wrist_ids and src._wrist is not None and not args.no_wrist:
            _w = np.clip(src._wrist * WRIST_SIGN, WRIST_LIM_LO, WRIST_LIM_HI)
            robot.set_joint_position_target(
                torch.as_tensor(_w, device=env.device, dtype=torch.float32).unsqueeze(0),
                joint_ids=wrist_ids)

        if grip_ids is not None:
            if args.grip_hold is not None:
                gl = gr = float(args.grip_hold)
            else:
                gl, gr = (0.0, 0.0) if replay else stream.grip
            if dev is not None and len(dev) >= 2:
                gl, gr = float(dev[0]), float(dev[1])
            # Say it ONCE, on the driver side. The bridge logs what it reads, but the operator is
            # in a headset and cannot see either log; "did my trigger reach the robot at all" is
            # otherwise unanswerable without leaving the session.
            if (gl > 0.05 or gr > 0.05) and not grip_seen[0]:
                grip_seen[0] = True
                print(f"[stage] TRIGGER received: left {gl:.2f} right {gr:.2f}", flush=True)
            amt = grip_side * float(gr) + (1.0 - grip_side) * float(gl)
            robot.set_joint_position_target(
                grip_open + (grip_closed - grip_open) * amt, joint_ids=grip_ids)
        if args.hold_base:
            _rs = robot.data.default_root_state[:1].clone()
            _rs[:, :3] += env.scene.env_origins[:1]
            _rs[0, 2] = args.hold_base
            robot.write_root_pose_to_sim(_rs[:, :7])
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
        env.step(zero_action)
        # Every step when the view is ON the robot: in first person the anchor IS the head, and
        # re-posing it every 5th step turns the robot's own sway into 100 ms of camera judder.
        # Third person can stay lazy -- a viewpoint 0.8 m back barely moves.
        if anchor is not None and (k % 5 == 0 or abs(args.view_offset) < 0.3):
            place_anchor()
        if args.measure and wrist_ids:
            wrist_log.append([float(robot.data.joint_pos[0, i]) for i in wrist_ids])
        if args.measure and sj is not None:
            # The reference block is CANONICALISED (already rotated into the body frame), so the
            # robot's links must be put in the same frame before comparing. Comparing a body-frame
            # reference against world-frame links measures the robot's heading, not its tracking,
            # and flips sign as it turns -- which is what produced -0.6 "mirrored" readings.
            ref = np.asarray(sj[0]).reshape(24, 3)
            rp = robot.data.root_pos_w[0].detach().cpu().numpy()
            rq = robot.data.root_quat_w[0].detach().cpu().numpy().astype(float)
            yaw = np.arctan2(2.0 * (rq[0] * rq[3] + rq[1] * rq[2]),
                             1.0 - 2.0 * (rq[2] ** 2 + rq[3] ** 2))
            c, sn = np.cos(-yaw), np.sin(-yaw)
            Ry = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
            bp = robot.data.body_pos_w[0].detach().cpu().numpy()
            meas.append([ref[j] - ref[0] for _, j, _ in pairs]
                        + [Ry @ (bp[b] - rp) for _, _, b in pairs])
            # Leg symmetry. A leg that does not point where the torso points is a YAW fault, and
            # the joint angles alone will not show it -- the foot's own heading has to be compared
            # against the pelvis heading, in the pelvis frame.
            jp_all = robot.data.joint_pos[0].detach().cpu().numpy()
            bq = robot.data.body_quat_w[0].detach().cpu().numpy().astype(float)
            foot_yaw = []
            for bidx in foot_ids:
                fq = bq[bidx]
                fy = np.arctan2(2.0 * (fq[0] * fq[3] + fq[1] * fq[2]),
                                1.0 - 2.0 * (fq[2] ** 2 + fq[3] ** 2))
                foot_yaw.append(np.degrees((fy - yaw + np.pi) % (2 * np.pi) - np.pi))
            legs.append([jp_all[i] for i in leg_ids] + foot_yaw)
        if take["dir"] is not None:
            rp = robot.data.root_pos_w[0].detach().cpu().numpy()
            bp = robot.data.body_pos_w[0].detach().cpu().numpy()
            lf = float(bp[ik_lfoot, 2]) if ik_lfoot is not None else 0.0
            rf = float(bp[ik_rfoot, 2]) if ik_rfoot is not None else 0.0
            take["rows"].append((k / CONTROL_HZ, float(rp[2]), lf, rf))
            if m is not None and take["skel"] is not None:
                take["skel"].write(m + "\n")
            if take["vid"] is not None and k % max(1, round(CONTROL_HZ / args.record_fps)) == 0:
                try:
                    take["vid"].capture(pose=follow_pose(rp))
                except Exception:
                    pass

        k += 1
        z = float(robot.data.root_pos_w[0, 2])
        rows.append((k / CONTROL_HZ, z))
        if k - last >= 250:
            last = k
            rt = (k / CONTROL_HZ) / (time.perf_counter() - t0) * 100
            # Heading drift: the calibrated delta is frozen at the re-zero, so this grows the
            # moment the operator turns. Without it, alignment is only ever reported at re-zero.
            _he = src.heading_error_deg(
                robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64))
            _hs = "" if _he is None else (
                f"  facing {_he:+.0f} deg" + ("  <- re-zero" if abs(_he) > 25 else ""))
            print(f"  t={k/CONTROL_HZ:6.1f}s  pelvis z {z:.2f} m  "
                  f"{(frames_seen if replay else stream.count) / max(k, 1):.1f} frames/step  "
                  f"**{rt:.0f}% of real time**  (move at about {rt/100:.1f}x speed){_hs}",
                  flush=True)

    take_stop()      # an open take at exit would otherwise leave an unfinalised video

    if args.measure and len(meas) > 50:
        M = np.asarray(meas, dtype=float)
        n = len(pairs)
        print("\n[measure] does the robot follow the operator, limb by limb?", flush=True)
        print(f"{'limb':10s}{'operator range':>16}{'robot range':>14}{'correlation':>17}",
              flush=True)
        for i, (name, _, _) in enumerate(pairs):
            r = M[:, i, :]           # reference joint, pelvis-relative
            b = M[:, n + i, :]       # robot link, root-relative
            # Correlate POSITION about each signal's own mean, not frame-to-frame deltas: the
            # deltas are dominated by the robot's own jitter (2-4 mm/step) when the operator is
            # nearly still (0.5-2 mm/step), so a delta correlation measures noise against noise.
            rc, bc = r - r.mean(0), b - b.mean(0)
            travel_r = float(np.linalg.norm(r.max(0) - r.min(0)))
            travel_b = float(np.linalg.norm(b.max(0) - b.min(0)))
            if travel_r < 0.02:
                print(f"{name:10s}{travel_r*1000:13.0f} mm{travel_b*1000:11.0f} mm"
                      f"{'(operator still)':>17}", flush=True)
                continue
            cs = [float(np.corrcoef(rc[:, a], bc[:, a])[0, 1]) for a in range(3)]
            w = [float(np.std(rc[:, a])) for a in range(3)]
            corr = float(np.average(cs, weights=w)) if sum(w) > 0 else float(np.mean(cs))
            print(f"{name:10s}{travel_r*1000:13.0f} mm{travel_b*1000:11.0f} mm{corr:16.2f}",
                  flush=True)
        if wrist_log:
            _W = np.asarray(wrist_log)
            print("[measure] robot WRIST joints -- what the policy actually did", flush=True)
            for _i, _n in enumerate(WRIST_J[:_W.shape[1]]):
                print(f"    {_n:26s} mean {_W[:, _i].mean():+.3f}  range {_W[:, _i].ptp():.3f} rad",
                      flush=True)
        if foot_log:
            # The question this answers: does a commanded foot offset actually move the foot, or
            # does the balance controller absorb it? Compare the commanded displacement against
            # the foot's own travel over the same span, per axis.
            import collections

            print("[measure] DIRECT FOOT CONTROL -- commanded vs delivered", flush=True)
            by_side = collections.defaultdict(list)
            for row in foot_log:
                by_side[row[1]].append(row)
            for sd, rows_ in by_side.items():
                A = np.asarray([(r[0], r[2], r[3], r[4], r[6]) for r in rows_], dtype=float)
                if len(rows_[0]) > 7:
                    _dqm = np.asarray([r[7] for r in rows_], dtype=float)
                    _trk = np.asarray([r[8] for r in rows_], dtype=float)
                    print(f"    {sd:6s}{'joints':9s} per-step |dq| max {_dqm.max():.3f} rad, "
                          f"mean {_dqm.mean():.3f};  LEG TRACKING ERROR (actual vs commanded) "
                          f"mean {_trk.mean():.3f} rad, max {_trk.max():.3f}", flush=True)
                # REACH, which is the question a step-waveform probe asks: while the command is
                # held at its maximum, how high did the foot actually get, and how long did it
                # take? A gain figure answers neither.
                _cz = A[:, 2]
                _hi = _cz.max()
                if _hi > 1e-4:
                    _on = np.nonzero(_cz > 0.9 * _hi)[0]
                    if len(_on):
                        # first contiguous held window only -- a step waveform holds several
                        # times, and concatenating them makes the rise look many seconds long
                        _brk = np.nonzero(np.diff(_on) > 1)[0]
                        _on = _on[:_brk[0] + 1] if len(_brk) else _on
                        _reach = float(A[_on, 4].max())
                        _t0 = A[_on[0], 0]
                        _settle = [A[i, 0] - _t0 for i in _on if A[i, 4] >= 0.9 * _reach]
                        print(f"    {sd:6s}{'reach':9s} held {_hi*1000:5.0f} mm   "
                              f"foot got {_reach*1000:5.0f} mm ({_reach/_hi*100:.0f}%)   "
                              f"90% of it after {(_settle[0] if _settle else float('nan')):.2f} s",
                              flush=True)
                for ax, ci, fi in (("forward", 1, 3), ("up", 2, 4)):
                    cmd_p2p = float(A[:, ci].ptp())
                    if cmd_p2p < 1e-4:
                        continue
                    got = A[:, fi] - A[:, fi].mean()
                    want = A[:, ci] - A[:, ci].mean()
                    # Project the foot's travel onto the COMMANDED direction. Peak-to-peak alone
                    # would count balance jitter as delivered motion; the projection does not.
                    gain = float(np.dot(got, want) / max(1e-12, np.dot(want, want)))
                    corr = float(np.corrcoef(want, got)[0, 1]) if np.std(got) > 0 else 0.0
                    print(f"    {sd:6s}{ax:9s} commanded {cmd_p2p*1000:5.0f} mm p2p   "
                          f"delivered {gain*cmd_p2p*1000:5.0f} mm   gain {gain:.2f}   "
                          f"corr {corr:+.2f}   (foot p2p {A[:, fi].ptp()*1000:.0f} mm)",
                          flush=True)
        if legs:
            L = np.asarray(legs, dtype=float)
            nj = len(leg_ids)
            print("[measure] limb symmetry -- mean joint angle, left vs right", flush=True)
            half = nj // 2
            # Roll and yaw joints are MIRRORED: a symmetric pose gives them opposite signs, so
            # comparing L-R on those flags every correct pose as asymmetric. Compare magnitudes
            # for those and signed values for the rest.
            MIRRORED = ("roll", "yaw")
            for a in range(half):
                ln = leg_names[a]
                lv, rv = float(L[:, a].mean()), float(L[:, a + half].mean())
                mirrored = any(m in ln for m in MIRRORED)
                err = abs(abs(lv) - abs(rv)) if mirrored else abs(lv - rv)
                tag = "  <-- ASYMMETRIC" if err > 0.10 else ""
                how = "|L|-|R|" if mirrored else "  L-R  "
                print(f"    {ln.replace('left_', ''):20s} L {lv:+.3f}  R {rv:+.3f}   "
                      f"{how} {err:.3f} rad{tag}", flush=True)
            if L.shape[1] >= nj + 2:
                fl, fr = float(L[:, nj].mean()), float(L[:, nj + 1].mean())
                print(f"    foot heading vs pelvis:  L {fl:+.0f} deg   R {fr:+.0f} deg  "
                      f"(0 = foot points where the torso points)", flush=True)
        print("[measure] correlation: +1 = follows, 0 = unrelated, -1 = mirrored\n",
              flush=True)
    if args.measure and args.out and len(meas) > 50:
        os.makedirs(args.out, exist_ok=True)
        np.save(os.path.join(args.out, "paired.npy"), np.asarray(meas, dtype=float))
        print(f"[measure] paired reference/robot arrays -> {args.out}/paired.npy", flush=True)
    if args.out and rows:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "trace.csv"), "w") as fh:
            fh.write("t,pelvis_z\n")
            for r in rows:
                fh.write(f"{r[0]:.4f},{r[1]:.4f}\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
