"""Does PhysX actually carry the D455 kit's mass? And where do the head's sensor frames sit in OUR robot?

Builds S10 (Dex3) with the kit, then reads the masses / CoMs back from the PhysX view (not from USD), and prints the
mid360_link / d435_link / head_link poses relative to torso_link as the simulated robot has them.

    python scripts/climb/camera/d455_kit_check.py [--no_kit]
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--no_kit", action="store_true")
p.add_argument("--task", default="FIATLUX-S10-ClimbWithBulb-v0")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from d455_kit import add_d455_kit  # noqa: E402
from fiatlux_task.robots.g1 import swap_robot_variant  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402

from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, quat_inv, quat_mul  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    set_layout_seed(4)
    cfg = parse_env_cfg(a.task, num_envs=1)
    swap_robot_variant(cfg, "dex3")
    if not a.no_kit:
        add_d455_kit(cfg, visual=True, camera=False, mass=True)
    env = gym.make(a.task, cfg=cfg)
    base = env.unwrapped
    base.reset(seed=0)
    robot = base.scene["robot"]
    names = robot.body_names
    m = robot.root_physx_view.get_masses()[0]
    com = robot.root_physx_view.get_coms()[0]
    it = names.index("torso_link")
    print(
        f"[CHECK] {'NO KIT' if a.no_kit else 'WITH KIT'}: robot total {float(m.sum()):.3f} kg over {len(names)} bodies; "
        f"torso_link {float(m[it]):.3f} kg, CoM (PhysX, body frame) {com[it, :3].numpy().round(4).tolist()}",
        flush=True,
    )
    pw, qw = robot.data.body_pos_w[0], robot.data.body_quat_w[0]
    for b in ("mid360_link", "d435_link", "head_link"):
        if b not in names:
            print(f"[CHECK] {b}: not a body in this USD", flush=True)
            continue
        j = names.index(b)
        rel_p = quat_apply_inverse(qw[it : it + 1], (pw[j] - pw[it])[None])[0]
        rel_q = quat_mul(quat_inv(qw[it : it + 1]), qw[j : j + 1])
        r, pch, y = (torch.rad2deg(v)[0].item() for v in euler_xyz_from_quat(rel_q))
        print(
            f"[CHECK] {b} in torso_link: pos {rel_p.cpu().numpy().round(5).tolist()} m, rpy ({r:.2f}, {pch:.2f}, {y:.2f}) deg",
            flush=True,
        )
    print("[DONE ]", flush=True)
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
