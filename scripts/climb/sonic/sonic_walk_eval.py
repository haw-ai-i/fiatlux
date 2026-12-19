"""Does the fine-tuned SONIC WALK? S09 from a VR take's own start, driven ONLY by fine-tuned SONIC on the take's tokens.

The robot, the carried bulb, the ladder and the crate are put where the take started (as walk_recovery.py: the
take's room was unseeded, so the ladder and crate move to the take's poses and the rest of the room comes from
--layout_seed; rooms with furniture on the take's path are refused). Then every 50 Hz step SONIC (the fine-tuned
decoder, --decoder_pt) gets the take's own motion token for that step and drives all 29 body joints; the fingers
take the take's recorded targets. No walking controller, no expert, no privileged input. Bulb rules on; S09's own
arrival gate decides. Reports how far it gets, how far off the take's path, and the gate.

    python scripts/climb/sonic/sonic_walk_eval.py --bag <take>/run.h5 --tokens <take>.npz --decoder_pt <pt> --out <dir> \
        --layout_seed 2 --headless --enable_cameras
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering", "lib"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json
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
ap.add_argument("--tokens", required=True, help="the take's SONIC tokens (encode_bag_tokens.py npz)")
ap.add_argument(
    "--decoder_pt", required=True, help="fine-tuned SONIC decoder (sonic_ft_train.py); 'onnx' = the released one"
)
ap.add_argument("--check_only", action="store_true", help="only report whether the take's path is clear in this room")
ap.add_argument("--extra_steps", type=int, default=150, help="steps after the take ends (last token held)")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.enable_cameras = True
app = AppLauncher(a).app

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from climb_recording import ClimbTrajectoryRecorder, add_teleop_ego_camera, ego_video  # noqa: E402
from fiatlux_task.groot import SonicDecoder  # noqa: E402
from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402
from sonic_torch import SonicDecoderNet  # noqa: E402
from wbc_walk import yaw_of  # noqa: E402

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
recorder = ClimbTrajectoryRecorder(base, layout_seed=a.layout_seed, policy_spec=f"sonic_ft:{a.decoder_pt}", seed=a.seed,
                                   checkpoint=a.decoder_pt, out_dir=a.out, fmt="hdf5")  # fmt: skip
recorder._meta["source"] = "sonic_walk_eval"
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
print(
    f"[SONICWALK] take {pathlib.Path(a.bag).parent.name}: {n} steps, {np.linalg.norm(np.diff(B['robot_root_pos'][:, :2], axis=0), axis=1).sum():.2f} m; layout {a.layout_seed}",
    flush=True,
)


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

tok = torch.as_tensor(np.load(a.tokens)["token"][:n], device=dev)
dec = SonicDecoder(base)
if a.decoder_pt != "onnx":
    _ck = torch.load(a.decoder_pt, map_location="cpu", weights_only=False)
    assert int(_ck.get("extra", 0)) == 0, "this test is for the BLIND decoder (no extra inputs)"
    _net = SonicDecoderNet()
    _net.load_state_dict(_ck["state_dict"])
    _net.eval()

    class _TS:
        def run(self, _o, feed):
            with torch.no_grad():
                return [_net(torch.as_tensor(next(iter(feed.values())))).numpy()]

    dec._session = _TS()
print(f"[SONICWALK] decoder {a.decoder_pt}; {len(tok)} take tokens; fingers from the take", flush=True)
hands = torch.tensor([i for i, j in enumerate(rob.joint_names) if "_hand_" in j], device=dev)
ended, max_off = None, 0.0
with torch.inference_mode():
    for t in range(n + a.extra_steps):
        k = min(t + 1, n - 1)
        act = dec.step(base, tok[min(t, n - 1)][None])
        tgt_h = jt[min(t, n - 1)][hands]
        act[:, hands] = ((tgt_h - term._offset[0][hands]) / term._scale)[None]
        obs, rew, term_, trunc, _ = env.step(act)
        recorder.record_step(obs, act, rew, term_, trunc)
        ego.capture()
        xy = rob.data.root_pos_w[0, :2].cpu().numpy()
        off = float(np.linalg.norm(B["robot_root_pos"][k, :2] - xy))
        if not bool((term_ | trunc)[0]):  # an ended episode has already respawned the robot: not a walk position
            max_off = max(max_off, off)
        if t % 100 == 0:
            print(
                f"[SONICWALK] step {t:4d} pelvis {rob.data.root_pos_w[0, 2]:.3f} m | off the take's path {off * 1000:.0f} mm",
                flush=True,
            )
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
