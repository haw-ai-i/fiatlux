"""Does the D455 head kit COLLIDE now (``add_d455_kit(collision=True)``), and is its mass still exactly the same?

Builds S10 (Dex3) with the kit, then:
  1. mass   -- torso_link mass / CoM read back from PhysX (must not change between --no_collide and the default);
  2. query  -- PhysX overlap queries inside the D455 body and on top of the bracket: which collision shapes are there
               and which rigid body owns them (with collision: shapes under .../torso_link/d455_head, body torso_link;
               without: nothing of the kit);
  3. drop   -- a 5 cm, 0.1 kg box released 15 cm above the D455 in the torso frame; after 0.5 s its height above
               the kit's top is printed (with collision it rests on the kit; without it falls through it).

    python scripts/climb/camera/d455_kit_collision_check.py [--no_collide]
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--no_collide", action="store_true", help="the old render-only kit, for the A/B")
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

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

D455_IN_TORSO = (0.085, 0.0, 0.488)  # inside the D455 body (mesh extent x 0.057..0.114, z 0.472..0.504 at 22.3 deg)
BRACKET_TOP_IN_TORSO = (0.0, 0.0, 0.505)  # just under the bracket's top (z max 0.516)
KIT_TOP_Z = 0.516


def overlap(center, half=0.008):
    import carb
    from omni.physx import get_physx_scene_query_interface

    hits = []

    def report(h):
        hits.append((h.collision, h.rigid_body))
        return True

    get_physx_scene_query_interface().overlap_box(
        carb.Float3(half, half, half), carb.Float3(*center), carb.Float4(0.0, 0.0, 0.0, 1.0), report, False
    )
    return hits


def main():
    set_layout_seed(4)
    cfg = parse_env_cfg(a.task, num_envs=1)
    swap_robot_variant(cfg, "dex3")
    add_d455_kit(cfg, visual=True, camera=False, mass=True, collision=not a.no_collide)
    cfg.scene.drop_box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/DropBox",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -5.0)),
    )
    env = gym.make(a.task, cfg=cfg)
    base = env.unwrapped
    base.reset(seed=0)
    robot, box = base.scene["robot"], base.scene["drop_box"]
    tag = "NO COLLIDE" if a.no_collide else "COLLIDE"
    names = robot.body_names
    it = names.index("torso_link")
    m = robot.root_physx_view.get_masses()[0]
    com = robot.root_physx_view.get_coms()[0]
    print(
        f"[CHECK] {tag} mass: robot {float(m.sum()):.4f} kg; torso_link {float(m[it]):.4f} kg, "
        f"CoM {com[it, :3].numpy().round(5).tolist()}",
        flush=True,
    )

    def to_world(p_t):
        tp, tq = robot.data.body_pos_w[0, it], robot.data.body_quat_w[0, it]
        return tp + quat_apply(tq[None], torch.tensor(p_t, device=tp.device, dtype=tp.dtype)[None])[0]

    pelvis = robot.data.body_pos_w[0, names.index("pelvis")].tolist()
    print(
        f"[CHECK] {tag} query CONTROL inside pelvis: {len(overlap(pelvis, 0.02))} shape(s) (0 = the query itself is blind here)",
        flush=True,
    )
    for label, p_t in (("inside D455", D455_IN_TORSO), ("bracket top", BRACKET_TOP_IN_TORSO)):
        hits = overlap(to_world(p_t).tolist())
        kit = [h for h in hits if "d455_head" in h[0]]
        print(
            f"[CHECK] {tag} query {label}: {len(hits)} shape(s), kit shapes {len(kit)}"
            + "".join(f"\n          {c}  (body {b})" for c, b in hits),
            flush=True,
        )

    # drop test, in the torso frame: release 15 cm above the D455, step 0.5 s with zero actions
    start = to_world((D455_IN_TORSO[0], 0.0, KIT_TOP_Z + 0.15))
    st = box.data.default_root_state.clone()
    st[0, :3] = start
    st[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device)
    st[0, 7:] = 0.0
    box.write_root_state_to_sim(st)
    act = torch.zeros(base.action_space.shape, device=base.device)
    dt = base.step_dt
    from isaaclab.utils.math import quat_apply_inverse

    track = []
    for k in range(int(round(0.5 / dt))):
        base.step(act)
        r = quat_apply_inverse(
            robot.data.body_quat_w[0, it][None], (box.data.root_pos_w[0] - robot.data.body_pos_w[0, it])[None]
        )[0]
        track.append((k * dt, *[round(float(v), 3) for v in r], round(float(box.data.root_lin_vel_w[0, 2]), 2)))
    for t, x, y, z, vz in track[:15]:
        print(
            f"[TRACK] {tag} t {t:.3f} s: box centre torso-frame ({x:+.3f}, {y:+.3f}, {z:+.3f}) bottom {z - 0.025:+.3f}, vz {vz:+.2f}",
            flush=True,
        )
    tq = robot.data.body_quat_w[0, it]
    rel = box.data.root_pos_w[0] - robot.data.body_pos_w[0, it]
    rel_t = quat_apply_inverse(tq[None], rel[None])[0]
    print(
        f"[CHECK] {tag} drop: box centre in torso frame {rel_t.cpu().numpy().round(3).tolist()} m; "
        f"bottom {float(rel_t[2]) - 0.025:+.3f} m (D455 top 0.504, bracket top {KIT_TOP_Z:.3f}; compare with the "
        f"--no_collide run: the stock head may also catch it)",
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
