"""A climb clip -> the SONIC tokens a student is fed in DAgger rollouts (``record_climb.py --sonic_tokens``).

The clip resampled to 50 Hz in SONIC's joint order, encoded with SONIC's released encoder (``sonic_bridge.encode``), then
the last frame held for ``--hold`` more steps. With the default hold of 39 this reproduces the S10 ``clip_tokens.npz``
the shipped chain policy was run with, bit for bit; the held rows only repeat the final token (a student past the clip's
end is fed its last token either way).

    python scripts/climb/sonic/encode_clip_tokens.py <clip dir> <out .npz>
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse

import numpy as np
from fiatlux_task.groot import SONIC_JOINT_NAMES  # noqa: E402
from sonic_bridge import clip_50hz, encode  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("clip", help="clip folder (motion.npz + meta.json)")
ap.add_argument("out", help="output .npz (key 'token', shape (steps, 64))")
ap.add_argument("--hold", type=int, default=39, help="extra steps holding the clip's last frame")
a = ap.parse_args()

jpos, quat = clip_50hz(a.clip, SONIC_JOINT_NAMES)
if a.hold > 0:
    jpos = np.concatenate([jpos, np.repeat(jpos[-1:], a.hold, 0)])
    quat = np.concatenate([quat, np.repeat(quat[-1:], a.hold, 0)])
tok = encode(jpos, quat)
np.savez(a.out, token=tok)
print(f"[TOKENS] {a.clip}: {len(tok)} steps ({len(tok) - a.hold} clip + {a.hold} held) -> {a.out}")
