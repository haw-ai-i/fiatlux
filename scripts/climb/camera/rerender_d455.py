"""Re-render a recorded chain's ``d455.mp4`` at another D455 tilt, by replaying the bag kinematically.

Nothing in the controllers reads the D455 image, so a run recorded at one tilt moved exactly as it would have at
another; only the camera pose (and the kit's CoM, by about 1 mm) differs. This rebuilds the scene the way
record_climb.py does (same task, ``set_layout_seed`` before ``parse_env_cfg``, Dex3 swap, ``add_d455_kit`` with the
same camera and mass), writes every bag row's robot root + joint state and the scene objects' poses, renders once
per row (record_climb renders once per env step: ``render_interval = decimation``), and streams ``cam_d455`` into
``d455.mp4`` with record_climb's own encoder settings (libx264, quality 8, 50 fps, macro block 8, poster = frame
100). One frame per bag row, the post-reset rows included, so frame k is row k exactly as in the original.

    python scripts/climb/camera/rerender_d455.py --take <chain dir>/L13_s410 --out <new dir>/L13_s410 --tilt 10

``--tilt 22.3`` (the recorded tilt) reproduces the original video: use it to check fidelity before trusting a
re-render. The bag and the rest of the take are NOT copied; the output folder gets d455.mp4, d455_poster.png and
rerender_meta.json (and run.h5 / meta.json as symlinks with --link).
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--take", required=True, help="folder holding run.h5 (a record_climb chain bag)")
p.add_argument("--out", required=True)
p.add_argument("--tilt", type=float, required=True, help="D455 axis, degrees BELOW horizontal")
p.add_argument("--renders", type=int, default=1, help="sim.render() calls per row (record_climb: 1 per step)")
p.add_argument("--end", type=int, default=0, help="stop after this many rows (0 = all; for quick checks)")
p.add_argument("--link", action="store_true", help="symlink the take's run.h5 / meta.json / logs into --out")
p.add_argument("--robot", default="dex3")
p.add_argument(
    "--task",
    default=None,
    help="OPT-IN: build this task instead of the bag's meta task_id (VR takes record the -Teleop-v0 twin, "
    "which lives in the teleop package and differs only in actions/cameras/terminations, not the scene)",
)
p.add_argument(
    "--layout_seed",
    type=int,
    default=None,
    help="OPT-IN: the layout to rebuild when the bag's meta has no layout_seed (the VR teleop recorder stores "
    "the --layout_seed it ran under as meta 'seed'); default: meta['layout_seed'], refused if absent",
)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.enable_cameras = True
a.headless = True
app = AppLauncher(a).app

import fiatlux_task.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import set_layout_seed  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d455_kit import TILT_MAX_UP, add_d455_kit  # noqa: E402


def main():
    bag = os.path.join(a.take, "run.h5")
    with h5py.File(bag, "r") as f:
        meta = json.loads(f.attrs["meta"])
        g = f["data"][sorted(f["data"].keys())[0]]
        n = len(g["step_in_episode"])
        if a.end:
            n = min(n, a.end)
        rec = {k: g[k][:n].astype(np.float32) for k in ("robot_root_pos", "robot_root_quat", "joint_pos", "joint_vel")}
        objs = {
            o: (g[f"{o}_pos"][:n].astype(np.float32), g[f"{o}_quat"][:n].astype(np.float32))
            for o in ("ladder", "fresh_bulb", "old_bulb", "bin", "socket")
            if f"{o}_pos" in g and f"{o}_quat" in g
        }
    names = meta["joint_names"]
    if a.layout_seed is not None:
        seed = a.layout_seed
        if "layout_seed" in meta and int(meta["layout_seed"]) != seed:
            raise SystemExit(f"--layout_seed {seed} contradicts the bag's layout_seed {meta['layout_seed']}")
    elif "layout_seed" in meta:
        seed = int(meta["layout_seed"])
    else:
        raise SystemExit("the bag's meta has no layout_seed: pass --layout_seed (VR takes: their meta 'seed')")
    task = a.task or meta["task_id"]
    set_layout_seed(seed)  # before parse_env_cfg, as record_climb does
    cfg = parse_env_cfg(task, num_envs=1)
    if a.robot != "inspire":
        from fiatlux_task.robots.g1 import swap_robot_variant

        swap_robot_variant(cfg, a.robot)
    vendor = abs(a.tilt - TILT_MAX_UP) > 1e-6
    add_d455_kit(cfg, a.tilt, visual=True, camera=True, mass=True, vendor_range=vendor or None)
    env = gym.make(task, cfg=cfg)
    base = env.unwrapped
    base.reset(seed=int(meta.get("seed", 0)))
    robot = base.scene["robot"]
    dev = base.device
    jidx = torch.tensor([names.index(j) for j in robot.joint_names], device=dev)
    cam = base.scene["cam_d455"]
    zeros6 = torch.zeros((1, 6), device=dev)
    written = [o for o in objs if o in base.scene.rigid_objects or o in base.scene.articulations]
    print(
        f"[RERENDER] {bag}: {n} rows, layout {seed}, tilt {a.tilt} deg down (vendor range {vendor}); objects written: {written}",
        flush=True,
    )

    def t(x):
        return torch.tensor(x, dtype=torch.float32, device=dev).unsqueeze(0)

    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "d455.partial.mp4")
    w = imageio.get_writer(tmp, fps=50, codec="libx264", quality=8, macro_block_size=8)
    poster = None
    for i in range(n):
        robot.write_root_pose_to_sim(torch.cat([t(rec["robot_root_pos"][i]), t(rec["robot_root_quat"][i])], -1))
        robot.write_root_velocity_to_sim(zeros6)
        robot.write_joint_state_to_sim(t(rec["joint_pos"][i])[:, jidx], t(rec["joint_vel"][i])[:, jidx])
        for o in written:
            pp, qq = objs[o]
            ent = base.scene[o]
            ent.write_root_pose_to_sim(torch.cat([t(pp[i]), t(qq[i])], -1))
            ent.write_root_velocity_to_sim(zeros6)
        base.scene.write_data_to_sim()
        for _ in range(a.renders):
            base.sim.render()
        cam.update(0.0)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        w.append_data(rgb)
        if i == 100 or poster is None:
            poster = rgb
        if i % 500 == 0:
            print(f"[RERENDER] row {i}/{n}", flush=True)
    w.close()
    os.replace(tmp, os.path.join(a.out, "d455.mp4"))
    imageio.imwrite(os.path.join(a.out, "d455_poster.png"), poster)
    if a.link:
        for fn in ("run.h5", "meta.json"):
            src = os.path.join(os.path.abspath(a.take), fn)
            if os.path.exists(src) and not os.path.lexists(os.path.join(a.out, fn)):
                os.symlink(src, os.path.join(a.out, fn))
        lg = os.path.abspath(a.take.rstrip("/")) + ".log"
        dst = os.path.abspath(a.out.rstrip("/")) + ".log"
        if os.path.exists(lg) and not os.path.lexists(dst):
            os.symlink(lg, dst)
    with open(os.path.join(a.out, "rerender_meta.json"), "w") as fo:
        json.dump(
            {
                "source_take": os.path.abspath(a.take),
                "tilt_deg_down": a.tilt,
                "vendor_range": vendor,
                "rows": n,
                "renders_per_row": a.renders,
                "objects_written": written,
                "layout_seed": seed,
                "task": task,
                "bag_task_id": meta["task_id"],
            },
            fo,
            indent=1,
        )
    print(f"[RERENDER] DONE {n} frames -> {a.out}/d455.mp4", flush=True)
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
    sys.stderr.flush()
    os._exit(code)  # Kit's shutdown can hang after the files are written
