"""Write the benchmark Dex3 G1's per-joint PD gains, defaults and soft limits (as the simulator resolves them) to
JSON: the SONIC fine-tune needs them to turn recorded joint targets back into SONIC's own action units.

    python scripts/climb/sonic/dump_robot_gains.py --out $CLIMB_DATA/sonic_ft/robot_gains.json --headless --enable_cameras
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--task", default="FIATLUX-S10-ClimbWithBulb-v0")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
app = AppLauncher(a).app

import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

out = {}
for task in (a.task,):  # one env per process (S09 uses the same swapped-in robot)
    cfg = parse_env_cfg(task, device=a.device, num_envs=1)
    swap_robot_variant(cfg, "dex3")
    env = gym.make(task, cfg=cfg)
    env.reset(seed=0)
    r = env.unwrapped.scene["robot"]
    d = r.data
    out[task] = {
        "joint_names": list(r.joint_names),
        "stiffness": d.joint_stiffness[0].tolist(),
        "damping": d.joint_damping[0].tolist(),
        "default_joint_pos": d.default_joint_pos[0].tolist(),
        "soft_limits": d.soft_joint_pos_limits[0].tolist(),
        "action_scale": float(env.unwrapped.cfg.actions.joint_pos.scale),
    }
    env.close()
    print(f"[GAINS] {task}: {len(r.joint_names)} joints", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
print(f"[GAINS] wrote {a.out}")
app.close()
