"""Replay a recorded chain bag kinematically and dump the head lidar's scans, in ladder_lidar.py's dump format, so the
ladder estimator can be graded on IDENTICAL robot/ladder states under different lidar mounts / scan patterns.

    python scripts/climb/camera/lidar_replay_dump.py --take <chain dir>/L4_s301 --out x.npz --mount unitree --vfov -7 52
    python scripts/climb/steering/ladder_lidar.py grade --dumps x.npz --model scripts/climb/steering/ladder_lidar_model.npz

--mount body    : the old sim pose (mid360_link as the USD has it: upright, 0.416 m), zero offset
--mount unitree : fiatlux_task.sensors' own mount (Unitree's upside-down orientation; position and pitch as sensors.py sets them)
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--take", required=True)
p.add_argument("--out", required=True)
p.add_argument("--mount", choices=["body", "unitree"], default="unitree")
p.add_argument("--vfov", type=float, nargs=2, default=None, help="vertical FOV (sensor frame), default: the cfg's")
p.add_argument("--stride", type=int, default=5)
p.add_argument("--climb_rows", type=int, default=400, help="rows past the hand-over to include")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True  # the task scene carries the ego camera
app = AppLauncher(a).app

import random  # noqa: E402

import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    with h5py.File(os.path.join(a.take, "run.h5"), "r") as f:
        meta = json.loads(f.attrs["meta"])
        g = f["data"][sorted(f["data"].keys())[0]]
        s = g["step_in_episode"][()]
        w = np.flatnonzero(s[1:] < s[:-1])
        n = int(w[0]) + 1 if len(w) else len(s)
        ho = int((meta.get("walk_then_climb") or {}).get("handover_row") or n)
        n = min(n, ho + a.climb_rows)
        rec = {
            k: g[k][:n].astype(np.float32)
            for k in ("robot_root_pos", "robot_root_quat", "joint_pos", "joint_vel", "ladder_pos", "ladder_quat")
        }
    seed = int(meta["layout_seed"])
    set_layout_seed(seed)
    random.seed(seed)
    cfg = parse_env_cfg(meta["task_id"], num_envs=1)
    swap_robot_variant(cfg, "dex3")
    lc = cfg.scene.mid360_lidar
    if a.mount == "body":
        lc.offset.pos, lc.offset.rot = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    if a.vfov:
        lc.pattern_cfg.vertical_fov_range = tuple(a.vfov)
    print(
        f"[LIDAR] mount {a.mount}: offset pos {tuple(round(v, 5) for v in lc.offset.pos)} rot {tuple(round(v, 5) for v in lc.offset.rot)} | "
        f"vertical FOV {lc.pattern_cfg.vertical_fov_range}, {lc.pattern_cfg.channels} ch",
        flush=True,
    )
    env = gym.make(meta["task_id"], cfg=cfg)
    base = env.unwrapped
    base.reset(seed=seed)
    robot, ladder, lidar = base.scene["robot"], base.scene["ladder"], base.scene["mid360_lidar"]
    dev = base.device
    jidx = torch.tensor([meta["joint_names"].index(j) for j in robot.joint_names], device=dev)
    z6 = torch.zeros((1, 6), device=dev)

    def t(x):
        return torch.tensor(x, dtype=torch.float32, device=dev).unsqueeze(0)

    rows = {}
    dirs_t = None
    for i in range(0, n, a.stride):
        robot.write_root_pose_to_sim(torch.cat([t(rec["robot_root_pos"][i]), t(rec["robot_root_quat"][i])], -1))
        robot.write_root_velocity_to_sim(z6)
        robot.write_joint_state_to_sim(t(rec["joint_pos"][i])[:, jidx], t(rec["joint_vel"][i])[:, jidx])
        ladder.write_root_pose_to_sim(torch.cat([t(rec["ladder_pos"][i]), t(rec["ladder_quat"][i])], -1))
        ladder.write_root_velocity_to_sim(z6)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.scene.update(0.0)
        lidar.update(0.0, force_recompute=True)
        d = lidar.data
        for k, v in (("hits_w", d.ray_hits_w[0]), ("sensor_pos", d.pos_w[0]), ("sensor_quat", d.quat_w[0]),
                     ("ladder_pos", ladder.data.root_pos_w[0]), ("ladder_quat", ladder.data.root_quat_w[0]),
                     ("root_pos", robot.data.root_pos_w[0]), ("root_quat", robot.data.root_quat_w[0])):  # fmt: skip
            rows.setdefault(k, []).append(v.detach().float().cpu().numpy())
        rows.setdefault("step", []).append(np.array(i))
        if dirs_t is None:  # where the rays go, in the TORSO frame: proves the mount
            from isaaclab.utils.math import quat_apply, quat_apply_inverse

            it = robot.body_names.index("torso_link")
            tq, tp = robot.data.body_quat_w[0, it : it + 1], robot.data.body_pos_w[0, it : it + 1]
            st = lidar.ray_starts[0]
            dw = quat_apply(d.quat_w[0:1].repeat(len(st), 1), lidar.ray_directions[0])
            o_w = d.pos_w[0:1] + quat_apply(d.quat_w[0:1], st[0:1])
            dirs_t = quat_apply_inverse(tq.repeat(len(dw), 1), dw)
            el = torch.rad2deg(torch.asin(dirs_t[:, 2].clamp(-1, 1)))
            o_t = quat_apply_inverse(tq, o_w - tp)[0]
            hit = torch.isfinite(d.ray_hits_w[0]).all(1).float().mean()
            print(
                f"[LIDAR] ray origin in torso_link {o_t.cpu().numpy().round(4).tolist()} m | ray elevation (torso) "
                f"{el.min().item():+.1f} .. {el.max().item():+.1f} deg | {len(dw)} rays, {hit.item() * 100:.0f}% hit at row {i}",
                flush=True,
            )
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in rows.items()})
    print(f"[DONE ] {len(rows['step'])} scans -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 3
    sys.stdout.flush()
    os._exit(code)
