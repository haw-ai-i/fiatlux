"""SONIC tokens of each bag's OWN recorded motion (one token per recorded row), with SONIC's released encoder.

Used for the VR walk takes (their own motion IS the intended walk) and for the row count of every other bag; the
intended-motion tokens the fine-tune actually trains on are built from these by sonic_ft_tokens.py.

    python scripts/climb/sonic/encode_bag_tokens.py --takes $CLIMB_DATA/sonic_ft/takes --out $CLIMB_DATA/sonic_ft/enc
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
from fiatlux_task.groot import SONIC_JOINT_NAMES  # noqa: E402
from sonic_bridge import encode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--takes", required=True, help="directory of <name>/run.h5")
ap.add_argument("--out", required=True)
ap.add_argument("--redo", action="store_true", help="re-encode bags that already have tokens")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for name in sorted(os.listdir(a.takes)):
    out = os.path.join(a.out, name + ".npz")
    if os.path.exists(out) and not a.redo:
        continue
    with h5py.File(os.path.join(a.takes, name, "run.h5"), "r") as f:
        m = json.loads(f.attrs["meta"])
        demos = sorted(f["data"].keys())
        if len(demos) != 1:
            print(f"{name}: skipped ({len(demos)} episodes)")
            continue
        d = f["data"][demos[0]]
        nm = m["joint_names"] if isinstance(m["joint_names"], list) else eval(m["joint_names"])  # noqa: S307
        jp = d["joint_pos"][()][:, [nm.index(j) for j in SONIC_JOINT_NAMES]].astype(np.float64)
        rq = d["robot_root_quat"][()].astype(np.float64)
    np.savez(out, token=encode(jp, rq))
    print(f"{name}: {len(jp)} steps", flush=True)
