"""How much of the Mid-360's scan does the D455 head kit block? Offline ray cast in torso_link's frame.

Rays leave the Mid-360 origin over its real field of view (360 deg x -7..+52 deg in the SENSOR frame, 1 deg grid --
the real scan is non-repetitive but fills this band) and are tested against the three kit meshes at the given tilt.
The G1's own head shell is NOT used: head_link.STL is closed around the lidar (the real scan window is not modelled),
so the numbers are what the kit ADDS, not the head's own blockage. Two mounts are compared:
  * ``unitree``  -- every official unitree_ros G1 model (rev_1_0, mode_15, comp): upside down (roll 180 deg) at
                    (0.0003, 0, 0.4284), pitch 2.93 deg -> it looks DOWN, about -52..+7 deg in the torso frame;
  * ``fiatlux``  -- our sim robot (read back from PhysX): upright at (0.0003, 0, 0.4162), pitch 2.30 deg -> looks UP.
Also the +-25 deg, 32-channel pattern on our mount: the sim's pattern until 2026-12-05 and the one ladder_lidar_model.npz
was built from.
The Mid-360's optical origin relative to ``mid360_link`` is not published, so it is swept along the sensor's own z
(away from its base plate). The bracket's underside is at torso z 0.424, right at the official mount (0.428): an
origin inside the bracket is not physical, so read the rows with the origin >= 5 mm below the base plate.

    python scripts/climb/camera/lidar_occlusion.py --out <dir>
"""

import argparse
import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d455_kit import TILT_MAX_UP, kit_poses, mesh_path, rot_y  # noqa: E402

HEAD_MESH = mesh_path("head_link.STL")  # the G1's own head shell, kept beside the kit meshes
HEAD_POSE = np.array([0.0039635, 0.0, -0.044])
# head_link.STL is a CLOSED shell around the lidar (it blocks 100% of rays: the real head's scan window is not
# modelled), so it cannot be the baseline. The kit is tested on its own: an upper bound on what it adds.
USE_HEAD = False


def rot_x(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


MOUNTS = {
    "unitree": (
        np.array([0.0002835, 0.00003, 0.428434]),
        rot_y(0.05112069379091391) @ rot_x(math.pi),
    ),  # URDF rpy: Ry(p) @ Rx(r)
    "fiatlux": (np.array([0.0002835, 0.00003, 0.41618]), rot_y(0.04014257279586953)),
}


def placed(path, p, R):
    m = trimesh.load(path)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    m.apply_transform(T)
    return m


def rays(elev_range, n_elev, az_step=1.0):
    el = np.radians(np.linspace(elev_range[0], elev_range[1], n_elev))
    az = np.radians(np.arange(-180.0, 180.0, az_step))
    E, A = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    return d.reshape(-1, 3), E.ravel(), A.ravel()


def first_hit(mesh, o, d, max_range=1.0):
    loc, ri, _ = mesh.ray.intersects_location(np.repeat(o[None], len(d), 0), d, multiple_hits=False)
    hit = np.zeros(len(d), bool)
    if len(ri):
        rng = np.linalg.norm(loc - o, axis=1)
        hit[ri[rng < max_range]] = True
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tilt", type=float, default=TILT_MAX_UP)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    poses = kit_poses(a.tilt)
    head = placed(HEAD_MESH, HEAD_POSE, np.eye(3))
    kit = {n: placed(mesh_path(n + ".STL"), *poses[n]) for n in ("head_servo_link", "xl330_link", "d455_link")}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [
        ("unitree", "real Mid-360 (-7..+52)", (-7, 52), 60),
        ("fiatlux", "real Mid-360 (-7..+52)", (-7, 52), 60),
        ("fiatlux", "our sim pattern (+-25, 32 ch)", (-25, 25), 32),
    ]
    fig, axs = plt.subplots(len(cases), 1, figsize=(12, 3.2 * len(cases)), squeeze=False)
    for k, (mount, label, er, ne) in enumerate(cases):
        p0, R = MOUNTS[mount]
        d_s, E, A = rays(er, ne)
        d = d_s @ R.T  # sensor -> torso frame
        el_t = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
        az_t = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        rows = []
        for dz in (0.005, 0.01, 0.02, 0.03):  # optical origin along the sensor's own z, away from the base plate
            o = p0 + R @ np.array([0, 0, dz])
            hh = first_hit(head, o, d) if USE_HEAD else np.zeros(len(d), bool)
            parts = {n: first_hit(m, o, d) & ~hh for n, m in kit.items()}
            kk = np.any(list(parts.values()), axis=0)
            fwd = np.abs(az_t) < 45
            rows.append((dz, hh.mean(), kk.mean(), kk[fwd].mean(), {n: v.mean() for n, v in parts.items()}, hh, kk))
            print(
                f"[{mount:7s} | {label:30s} | origin {dz * 100:.1f} cm] torso-frame elevation {el_t.min():+.0f}..{el_t.max():+.0f} deg | "
                f"KIT blocks {kk.mean() * 100:5.1f}% "
                f"(forward +-45 deg: {kk[fwd].mean() * 100:5.1f}%) | by part: "
                + ", ".join(f"{n.split('_')[0]} {v * 100:.1f}%" for n, v in rows[-1][4].items()),
                flush=True,
            )
        hh, kk = rows[2][5], rows[2][6]  # the plot shows the 2 cm row
        ax = axs[k, 0]
        ax.scatter(az_t[~hh & ~kk], el_t[~hh & ~kk], s=1, c="#c9d3dc", label="clear")
        ax.scatter(az_t[hh], el_t[hh], s=1, c="#666666", label="G1 head shell (already)")
        ax.scatter(az_t[kk], el_t[kk], s=1, c="#d1495b", label="blocked by the D455 kit")
        ax.set_title(
            f"{mount} mount, {label}, origin 2 cm off the base plate: kit blocks {kk.mean() * 100:.1f}% of rays (forward +-45: {kk[np.abs(az_t) < 45].mean() * 100:.1f}%)"
        )
        ax.set_xlabel("azimuth in torso frame (deg, 0 = forward, + = left)")
        ax.set_ylabel("elevation (deg)")
        ax.set_xlim(-180, 180)
        ax.legend(loc="upper right", markerscale=8, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "lidar_occlusion.png"), dpi=110)
    print(f"[DONE ] {os.path.join(a.out, 'lidar_occlusion.png')}")


if __name__ == "__main__":
    main()
