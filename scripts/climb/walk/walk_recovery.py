"""Walk RECOVERY data from an S09 VR take: the take's own commands, re-run through the walking controller with small
pushes, so the bag shows what the controller does when the robot is slightly off the recorded state.

Why: replaying a take's recorded joint targets open loop falls in 1.7 s (measured 2026-11-30). The legs in a
take were never the operator's: the operator gave a walk command (`loco_cmd`) and the GR00T-WBC Walk/Balance
policy turned it into leg + waist targets, correcting balance every 20 ms. A model that copies only the
recorded targets never sees a correction. This re-creates them:

1. the robot, the carried bulb and the ladder are put in the take's first recorded state, on the benchmark task
   (Dex3, finger torque from the environment);
2. every 50 Hz step, the walk command is the take's own `loco_cmd`, plus a small proportional pull back onto the
   take's recorded path and heading (the operator's steering, made state-dependent; off when the take stands
   still and the robot is near its spot), clipped to the teleop's command limits;
3. the WBC (scripts/climb/walk/wbc_walk.py, the exact teleop contract) turns that into 15 leg + waist targets; arms
   and fingers take the take's recorded targets unchanged;
4. smooth OU noise (--noise rad, legs + waist only) is added to what is EXECUTED; the bag's `actions` keep the
   clean targets (the label), `joint_pos_target` shows what ran.

Bulb terminations stay on; S09's own gate ends the episode. The take's room was drawn unseeded, so it cannot be
rebuilt: the ladder (the gate's reference) and the crate are moved to the take's recorded poses and the rest of
the room comes from --layout_seed; a room with furniture on the take's path is refused up front ([BLOCKED]) and
walk_recovery_batch.sh moves on to the next room.

    python scripts/climb/walk/walk_recovery.py --bag <take>/run.h5 --out <dir> --noise 0.015 --layout_seed 0 \
        --headless --enable_cameras
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering", "lib"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json
import math
import os
import pathlib
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--bag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--task", default="FIATLUX-S09-CarryBulbToLadder-v0")
ap.add_argument("--layout_seed", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--noise", type=float, default=0.015, help="OU sigma (rad) on executed leg + waist targets; 0 = off")
ap.add_argument(
    "--carry",
    choices=["take", "climb"],
    default="take",
    help="'take': arms and fingers as the VR take held the bulb; 'climb': the take's walk (its commands, path, "
    "legs via the WBC) with the arms in the climb clip's first-frame pose and the bulb in the climb's cup grip "
    "-- so the walk arrives carrying the bulb exactly as S10 starts",
)
ap.add_argument("--clip", default=None, help="the climb clip (motion.npz + meta.json); required with --carry climb")
ap.add_argument("--noise_tau", type=float, default=0.1)
ap.add_argument("--noise_start", type=int, default=25)
ap.add_argument("--kp", type=float, default=1.0, help="path pull (1/s): m/s of command per m off the take's path")
ap.add_argument("--kyaw", type=float, default=1.0, help="heading pull (1/s)")
ap.add_argument("--check_only", action="store_true", help="only report whether the take's path is clear in this room")
ap.add_argument("--extra_steps", type=int, default=200, help="steps after the take ends (standing, path pull on)")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
assert a.carry != "climb" or a.clip, "--carry climb needs --clip"
a.enable_cameras = True
app = AppLauncher(a).app

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from climb_recording import ClimbTrajectoryRecorder, add_teleop_ego_camera, ego_video  # noqa: E402
from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402
from wbc_walk import WALK_THRESHOLD, WbcLegs, yaw_of  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

# --- the take -------------------------------------------------------------------------------------------------
with h5py.File(a.bag, "r") as f:
    meta = json.loads(f.attrs["meta"])
    d = f["data"][sorted(f["data"].keys())[0]]
    s = d["step_in_episode"][()]
    w = np.where(np.diff(s) < 0)[0]
    n = int(w[0]) + 1 if len(w) else len(s)  # the last row of a bag is the respawn pose: drop it
    keys = ("joint_pos", "joint_vel", "joint_pos_target", "robot_root_pos", "robot_root_quat", "robot_root_lin_vel",
            "robot_root_ang_vel", "fresh_bulb_pos", "fresh_bulb_quat", "ladder_pos", "ladder_quat", "bin_pos",
            "bin_quat", "loco_cmd", "old_bulb_pos", "old_bulb_quat")  # fmt: skip
    B = {k: d[k][:n] for k in keys}
names = meta["joint_names"] if isinstance(meta["joint_names"], list) else eval(meta["joint_names"])  # noqa: S307
take_yaw = np.array([yaw_of(q) for q in B["robot_root_quat"]])

# --- the env --------------------------------------------------------------------------------------------------
set_layout_seed(a.layout_seed)
cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
swap_robot_variant(cfg, "dex3")
cfg.seed = a.seed
add_teleop_ego_camera(cfg)
cfg.sim.physx.enable_scene_query_support = True  # for the path-clearance check below
env = gym.make(a.task, cfg=cfg)
base = env.unwrapped
rob = base.scene["robot"]
dev = base.device
term = base.action_manager.get_term(base.action_manager.active_terms[0])
assert term.action_dim == len(rob.joint_names), (term.action_dim, len(rob.joint_names))
os.makedirs(a.out, exist_ok=True)
recorder = ClimbTrajectoryRecorder(base, layout_seed=a.layout_seed, policy_spec=f"wbc_walk_recovery:{pathlib.Path(a.bag).parent.name}",
                                   seed=a.seed, checkpoint=a.bag, out_dir=a.out, fmt="hdf5")  # fmt: skip
recorder._meta["source"] = "walk_recovery"
recorder._meta["walk_recovery"] = {"take": a.bag, "noise_rad": a.noise, "noise_tau": a.noise_tau, "kp": a.kp,
                                   "kyaw": a.kyaw, "labels": "actions = clean WBC legs/waist + take arms/hands; "
                                   "joint_pos_target = executed (noisy)"}  # fmt: skip
ego = ego_video(base, a.out)
obs, _ = env.reset(seed=a.seed)

idx = torch.tensor([names.index(j) for j in rob.joint_names], device=dev)
T = lambda k: torch.as_tensor(B[k], dtype=torch.float32, device=dev)  # noqa: E731
jp, jv, jt = T("joint_pos")[:, idx], T("joint_vel")[:, idx], T("joint_pos_target")[:, idx]


def put(asset, pos, quat):
    asset.write_root_pose_to_sim(torch.cat([pos, quat])[None])
    asset.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))


rob.write_root_pose_to_sim(torch.cat([T("robot_root_pos")[0], T("robot_root_quat")[0]])[None])
rob.write_root_velocity_to_sim(torch.cat([T("robot_root_lin_vel")[0], T("robot_root_ang_vel")[0]])[None])
rob.write_joint_state_to_sim(jp[:1], jv[:1])
rob.set_joint_position_target(jt[:1])
for name, key in (
    ("fresh_bulb", "fresh_bulb"),
    ("ladder", "ladder"),
    ("bin", "bin"),
    ("old_bulb", "old_bulb"),
):  # the old bulb sits IN the crate: it moves with it
    if name in base.scene.keys():
        put(base.scene[name], T(f"{key}_pos")[0], T(f"{key}_quat")[0])
if (
    a.carry == "climb"
):  # arms to the climb's first frame, right hand in the cup, bulb seated on the wrist as S10 stages it
    from fiatlux_task.groot import SONIC_JOINT_NAMES
    from fiatlux_task.poses import hand_cup_dex3
    from sonic_bridge import clip_50hz

    from isaaclab.utils.math import quat_apply, quat_mul

    _cj, _ = clip_50hz(a.clip, SONIC_JOINT_NAMES)
    _rn = list(rob.joint_names)
    _arm = [
        (_rn.index(j), float(_cj[0, k]))
        for k, j in enumerate(SONIC_JOINT_NAMES)
        if any(x in j for x in ("shoulder", "elbow", "wrist"))
    ]
    _cup0, _cup9 = hand_cup_dex3(), hand_cup_dex3(0.9)
    _lh = [i for i, j in enumerate(_rn) if j.startswith("left_hand_")]
    q0 = jp[:1].clone()
    for i, v in _arm:
        q0[0, i] = v
    for k, v in _cup0.items():
        q0[0, _rn.index(k)] = v
    q0[0, _lh] = 0.0
    rob.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    base.sim.forward()
    base.scene.update(0.0)
    _wi = rob.body_names.index("right_wrist_yaw_link")
    _wp, _wq = rob.data.body_link_pos_w[:, _wi], rob.data.body_link_quat_w[:, _wi]
    _BP = torch.tensor([[0.1192, 0.0540, -0.1310]], device=dev)  # the bulb's seat in the wrist frame (record_climb.py)
    _BQ = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]], device=dev)
    put(base.scene["fresh_bulb"], (_wp + quat_apply(_wq, _BP))[0], quat_mul(_wq, _BQ)[0])
    print("[WALKREC] carry = the CLIMB's: arms in the clip's first frame, bulb in the cup grip (curl 0.9)", flush=True)
print(f"[WALKREC] take {pathlib.Path(a.bag).parent.name}: {n} steps, {np.linalg.norm(np.diff(B['robot_root_pos'][:, :2], axis=0), axis=1).sum():.2f} m; "
      f"layout {a.layout_seed}, noise {a.noise} rad on legs+waist, path pull kp {a.kp} kyaw {a.kyaw}", flush=True)  # fmt: skip


def path_blockers(r=0.25, heights=(0.40, 0.70, 1.00), step_m=0.10):  # lowest sphere clears the floor by 15 cm
    """What in THIS room sits on the take's path (the take's room was unseeded and cannot be rebuilt)."""
    import carb
    from omni.physx import get_physx_scene_query_interface

    sqi = get_physx_scene_query_interface()
    ign = ("Robot", "robot", "Bulb", "bulb", "ground", "Ground", "Ladder", "ladder", "bin", "Bin", "crate", "Crate")
    xy = B["robot_root_pos"][:, :2]
    pts, last = [], None
    for p in xy:
        if last is None or np.linalg.norm(p - last) >= step_m:
            pts.append(p)
            last = p
    hits = {}
    for p in pts[3:]:  # the first few are where the robot already stands
        for z in heights:

            def _cb(h, hits=hits):
                q = str(h.rigid_body) if getattr(h, "rigid_body", None) else str(h.collision)
                if not any(k in q for k in ign):
                    key = q.split("/")[4] if q.count("/") >= 4 else q
                    hits[key] = hits.get(key, 0) + 1
                return True

            sqi.overlap_sphere(r, carb.Float3(float(p[0]), float(p[1]), z), _cb, False)
    return hits


base.sim.render()
_blk = path_blockers()
if _blk:
    print(f"[BLOCKED] layout {a.layout_seed}: furniture on the take's path {_blk} -> not run", flush=True)
    env.close()
    app.close()
    sys.exit(0)
print("[WALKREC] the take's path is clear in this room", flush=True)
if a.check_only:
    env.close()
    app.close()
    sys.exit(0)

wbc = WbcLegs(rob)
wbc.reset()
legs = torch.as_tensor(wbc.act_idx, device=dev)
lo, hi = np.array([-0.8, -0.5, -1.0]), np.array([1.0, 0.5, 1.0])  # the teleop's command clip
ou = torch.zeros(len(wbc.act_idx), device=dev)
kk = math.exp(-0.02 / a.noise_tau)
ended, max_off = None, 0.0
with torch.inference_mode():
    for t in range(n + a.extra_steps):
        k = min(t + 1, n - 1)  # where the take was one step later
        cmd = B["loco_cmd"][t].astype(np.float64).copy() if t < n else np.zeros(3)
        xy = rob.data.root_pos_w[0, :2].cpu().numpy()
        yaw = yaw_of(rob.data.root_quat_w[0].cpu().numpy())
        e = B["robot_root_pos"][k, :2] - xy
        ey = math.atan2(math.sin(take_yaw[k] - yaw), math.cos(take_yaw[k] - yaw))
        off = float(np.linalg.norm(e))
        max_off = max(max_off, off)
        if np.linalg.norm(cmd) > WALK_THRESHOLD or off > 0.10 or abs(ey) > 0.15:  # the operator steers back
            c, sn = math.cos(yaw), math.sin(yaw)
            cmd[0] += a.kp * (c * e[0] + sn * e[1])
            cmd[1] += a.kp * (-sn * e[0] + c * e[1])
            cmd[2] += a.kyaw * ey
        cmd = np.clip(cmd, lo, hi).astype(np.float32)
        leg_t, _ = wbc.act(cmd)
        label = jt[min(t, n - 1)].clone()
        if a.carry == "climb":
            for i, v in _arm:
                label[i] = v
            _w = min(1.0, (t + 1) / 50.0)
            for k in _cup9:
                label[_rn.index(k)] = _cup0[k] + (_cup9[k] - _cup0[k]) * _w
            label[_lh] = 0.0
        label[legs] = torch.as_tensor(leg_t, device=dev, dtype=label.dtype)
        run = label.clone()
        if a.noise > 0 and t >= a.noise_start:
            ou = kk * ou + math.sqrt(1 - kk * kk) * a.noise * torch.randn_like(ou)
            run[legs] += ou
        act_run = ((run - term._offset[0]) / term._scale)[None]
        act_lab = ((label - term._offset[0]) / term._scale)[None]
        obs, rew, term_, trunc, _ = env.step(act_run)
        recorder.record_step(obs, act_lab, rew, term_, trunc)
        ego.capture()
        if t % 100 == 0:
            print(f"[WALKREC] step {t:4d} pelvis {rob.data.root_pos_w[0, 2]:.3f} m | off the take's path {off * 1000:.0f} mm, "
                  f"heading {math.degrees(ey):+.0f} deg | cmd {np.round(cmd, 2)}", flush=True)  # fmt: skip
        if bool((term_ | trunc)[0]):
            fired = [x for x in base.termination_manager.active_terms if bool(base.termination_manager.get_term(x)[0])]
            ended = (t, fired)
            break
succ = bool(ended) and any("success" in x for x in ended[1])
print(f"[RESULT] {'ENDED at step %d by %s' % ended if ended else 'ran out (%d steps) without ending' % (n + a.extra_steps)}"
      f"; max off the take's path {max_off * 1000:.0f} mm -> {'SUCCESS' if succ else 'FAILED'}", flush=True)  # fmt: skip
if ended:
    info = recorder.write(a.out, fmt="hdf5")
    print(f"[RESULT] wrote bag {info['bag']} ({info['episodes']} episodes)", flush=True)
if len(ego):
    print(f"[RESULT] wrote head-camera video {ego.write()} ({len(ego)} frames)", flush=True)
env.close()
app.close()
