"""INTENDED-motion tokens for the SONIC fine-tune: the token says what the robot should do, not what it did.

First test fine-tune: tokens encoded from each bag's OWN executed motion. In a pushed bag that motion already
contains the push and the recovery, so the token "explains" the corrective label and the decoder never has to
read the state: it learned to replay, and fell at step 257 like an open-loop replay. A tracker has to learn
"reference says X, state says Y, act to close the gap", so every row here gets the token of the motion that was
INTENDED at that moment:

  climb bags (clean, pushed, handover, dagger; a bag that walked first starts the clip at its hand-over row): the clip
      the bag's own task's expert tracks, at the expert's clip step (row - climb start). This is also what an evaluation
      feeds SONIC. The clip's tokens come from --task_tokens by the task the bag recorded (S02 / S04 / S10 / S12, the
      files encode_clip_tokens.py writes); a task not listed there falls back to --clip (S10's bulb36rf).
  walk-recovery bags: the original VR take's own tokens, at the same step (the recovery re-runs the take's
      commands on the take's clock), held at its last token after the take ends.
  walk re-runs in the climb's carry (walkcup): the take's tokens re-encoded with the arms held in the clip's first frame.
  VR takes: their own tokens (the take IS the intended walk).

Writes <out>/<name>.npz with 'token' (one row per bag row), in the layout sonic_ft_data.py reads.
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json
import os
import re

import h5py
import numpy as np
from fiatlux_task.groot import SONIC_JOINT_NAMES  # noqa: E402
from sonic_bridge import clip_50hz, encode  # noqa: E402  (SONIC's released encoder, self-contained)

ap = argparse.ArgumentParser()
ap.add_argument("--takes", required=True)
ap.add_argument("--own", required=True, help="tokens of each bag's own motion (encode_bag_tokens.py output)")
ap.add_argument(
    "--clip", required=True, help="the S10 climb clip (motion.npz + meta.json): walkcup arms, fallback tokens"
)
ap.add_argument(
    "--task_tokens", nargs="*", default=[], help="TASK=tokens.npz per climb task (e.g. S02=.../sonic_tokens.npz)"
)
ap.add_argument(
    "--takes_list", default=None, help="text file: the S09 VR take bags, one run.h5 per line, in walktake_<i> order"
)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# the climb clip at 50 Hz, SONIC order
jpos, quat = clip_50hz(a.clip, SONIC_JOINT_NAMES)
clip_tok = encode(jpos, quat)
print(f"[TOKENS] clip {a.clip}: {len(clip_tok)} steps at 50 Hz", flush=True)
task_tok = {}
for kv in a.task_tokens:
    k, _, path = kv.partition("=")
    task_tok[k] = np.load(path)["token"]
    print(f"[TOKENS] {k}: {len(task_tok[k])} clip tokens from {path}", flush=True)

for name in sorted(os.listdir(a.takes)):
    own = os.path.join(a.own, name + ".npz")
    if not os.path.exists(own):
        continue
    n = len(np.load(own)["token"])
    if name.startswith("walktake"):
        tok = np.load(own)["token"]
    elif name.startswith("walkcup"):  # the take's walk in the CLIMB's carry: arms held in the clip's first frame
        i = int(re.match(r"walkcup\d*__t(\d+)_", name).group(1))
        cache = os.path.join(a.out, f"_s10arms_walktake_{i}.npz")
        if not os.path.exists(cache):
            from sonic_bridge import encode

            if a.takes_list is None:
                raise SystemExit(f"[TOKENS] {name}: a walkcup bag needs --takes_list (the takes its t<i> indexes)")
            tk = [x.strip() for x in open(a.takes_list) if x.strip()][i - 1]
            with h5py.File(tk, "r") as f:
                mt = json.loads(f.attrs["meta"])
                dd = f["data"][sorted(f["data"].keys())[0]]
                nn = mt["joint_names"] if isinstance(mt["joint_names"], list) else eval(mt["joint_names"])  # noqa: S307
                bj = dd["joint_pos"][()][:, [nn.index(j) for j in SONIC_JOINT_NAMES]].astype(np.float64)
                rq = dd["robot_root_quat"][()].astype(np.float64)
            arm = [k for k, j in enumerate(SONIC_JOINT_NAMES) if any(x in j for x in ("shoulder", "elbow", "wrist"))]
            bj[:, arm] = jpos[0, arm]  # the clip's first frame (50 Hz, SONIC order), computed above
            np.savez(cache, token=encode(bj, rq))
        ref = np.load(cache)["token"]
        tok = ref[np.minimum(np.arange(n), len(ref) - 1)]
    elif name.startswith("walkrec"):
        i = int(re.match(r"walkrec\d*__t(\d+)_", name).group(1))
        ref = np.load(os.path.join(a.own, f"walktake_{i}.npz"))["token"]
        tok = ref[np.minimum(np.arange(n), len(ref) - 1)]
    else:  # a climb: the clip at the expert's clip step
        start = 0
        # ANY bag that walked first (walk_then_climb in its meta, whatever its name: 'handover...' or a 'dagger_...' practice
        # run) starts the clip at its hand-over row; only 'handover' bags were offset before, so every dagger_* walk-then-
        # climb row was trained with the clip token of step (walk length + k) instead of step k -- an upper-climb command
        # paired with the expert's floor-start action
        with h5py.File(os.path.join(a.takes, name, "run.h5"), "r") as f:
            _m = json.loads(f.attrs["meta"])
            _w = _m.get("walk_then_climb") or {}
            if name.startswith("handover") or _w.get("handed_over"):
                start = int(_w.get("handover_row", 0))
        _t = re.search(r"-(S\d\d)-", str(_m.get("task_id", "")))
        ct = task_tok.get(_t.group(1) if _t else "", clip_tok)
        tok = ct[np.clip(np.arange(n) - start, 0, len(ct) - 1)]
    np.savez(os.path.join(a.out, name + ".npz"), token=tok.astype(np.float32))
print(f"[TOKENS] wrote intended-motion tokens to {a.out}")
