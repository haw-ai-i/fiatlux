"""Motion-matching database for the walk steering layer (a stand-in for the high-level policy that will pick SONIC tokens).

Every row of the 10 S09 VR takes: the walk command the operator gave (`loco_cmd`), the leg joint angles at that moment
(for gait-phase continuity), the Dex3 finger targets, and the take's SONIC token. At run time the steering layer asks
for a walk command (toward the ladder, from the lidar estimate) and plays the take segment whose command and leg pose
match best, so SONIC is always fed real, intended walking motion.

    python scripts/climb/steering/build_walk_db.py --takes $CLIMB_DATA/s09_takes.txt --enc $CLIMB_DATA/sonic_ft/enc --out $CLIMB_DATA/sonic_ft/walk_db.npz
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--takes", required=True)
ap.add_argument("--enc", required=True)
ap.add_argument("--out", required=True)
ap.add_argument(
    "--arms_from_clip",
    default=None,
    help="re-encode every take's walk with the ARMS held in this climb clip's first-frame pose (the S10 carry), so "
    "the walk carries the bulb exactly as the climb starts and the hand-over needs no re-grip",
)
a = ap.parse_args()
LEGS = [
    f"{s}_{j}_joint"
    for s in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
HANDS = [f"{s}_hand_{j}_joint" for s in ("left", "right") for j in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")]  # fmt: skip
C, Q, H, T, BAG, ROW = [], [], [], [], [], []
for i, p in enumerate([x.strip() for x in open(a.takes) if x.strip()], start=1):
    tok = np.load(f"{a.enc}/walktake_{i}.npz")["token"]
    with h5py.File(p, "r") as f:
        m = json.loads(f.attrs["meta"])
        d = f["data"][sorted(f["data"].keys())[0]]
        s = d["step_in_episode"][()]
        w = np.where(np.diff(s) < 0)[0]
        n = int(w[0]) + 1 if len(w) else len(s)
        nm = m["joint_names"] if isinstance(m["joint_names"], list) else eval(m["joint_names"])  # noqa: S307
        q = d["joint_pos"][:n][:, [nm.index(j) for j in LEGS]]
        h = d["joint_pos_target"][:n][:, [nm.index(j) for j in HANDS]]
        c = d["loco_cmd"][:n]
    if a.arms_from_clip:
        import sys

        sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        from fiatlux_task.groot import SONIC_JOINT_NAMES as SJ
        from sonic_bridge import clip_50hz, encode

        with h5py.File(p, "r") as f:
            d = f["data"][sorted(f["data"].keys())[0]]
            body = d["joint_pos"][:n][:, [nm.index(j) for j in SJ]].astype(np.float64)
            rq = d["robot_root_quat"][:n].astype(np.float64)
        cj, _ = clip_50hz(a.arms_from_clip, SJ)
        arm = [k for k, j in enumerate(SJ) if any(x in j for x in ("shoulder", "elbow", "wrist"))]
        body[:, arm] = cj[0, arm]
        tok = encode(body, rq)
    C.append(c), Q.append(q), H.append(h), T.append(tok[:n]), BAG.append(np.full(n, i)), ROW.append(np.arange(n))
np.savez(a.out, s10_arms=bool(a.arms_from_clip), cmd=np.concatenate(C).astype(np.float32), legq=np.concatenate(Q).astype(np.float32), hands=np.concatenate(H).astype(np.float32),
         token=np.concatenate(T).astype(np.float32), bag=np.concatenate(BAG), row=np.concatenate(ROW), legs=np.array(LEGS), hand_names=np.array(HANDS))  # fmt: skip
cmd = np.concatenate(C)
print(
    f"[WALKDB] {len(cmd)} rows from {len(C)} takes; commands vx {cmd[:, 0].min():.2f}..{cmd[:, 0].max():.2f}, vy {cmd[:, 1].min():.2f}..{cmd[:, 1].max():.2f}, wz {cmd[:, 2].min():.2f}..{cmd[:, 2].max():.2f}; standing rows {(np.linalg.norm(cmd, axis=1) < 0.05).mean() * 100:.0f}%"
)
