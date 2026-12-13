"""A short BRIDGE into the climb clip for SONIC, encoded live: at the walk -> climb hand-over the robot is in a VR take's
carry pose, but the climb clip starts from the S10 spawn pose; feeding clip token 0 straight away asks SONIC for an
instant jump. This builds a 1 s reference that eases the joints from where the robot IS to the clip's first frame,
then continues with the clip itself, and encodes it with SONIC's own released encoder (same layout as
encode_bag_tokens.py, g1 mode). Uses only the robot's own joint angles (encoders) and the clip.
"""

from __future__ import annotations

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import json
import os

import numpy as np

ENCODER = os.path.expanduser("~/tools/sonic_models/policy/release/model_encoder.onnx")
ENCODER_DIM, N_FRAMES, STEP = 1762, 10, 5
OFF_JPOS, OFF_JVEL, OFF_ANCHOR = 4, 294, 601
FSQ_MIN, FSQ_MAX, FSQ_STEP = -0.625, 0.625, 0.0625


def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)  # fmt: skip


def _rot6d(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w)], -1)], -2)  # fmt: skip
    return r.reshape(*q.shape[:-1], 6)


def encode(jpos, quat):
    """(T, 64) FSQ-snapped SONIC tokens for a 50 Hz reference (jpos in SONIC order, wxyz pelvis quat)."""
    import onnxruntime as ort

    t = len(jpos)
    jvel = np.gradient(jpos, 0.02, axis=0)
    obs = np.zeros((t, ENCODER_DIM), np.float32)
    fr = np.minimum(np.arange(t)[:, None] + (np.arange(N_FRAMES) * STEP)[None], t - 1)
    obs[:, OFF_JPOS : OFF_JPOS + 290] = jpos[fr].reshape(t, -1)
    obs[:, OFF_JVEL : OFF_JVEL + 290] = jvel[fr].reshape(t, -1)
    conj = quat * np.array([1.0, -1.0, -1.0, -1.0])
    obs[:, OFF_ANCHOR : OFF_ANCHOR + 60] = _rot6d(_qmul(conj[:, None], quat[fr])).reshape(t, -1)
    s = ort.InferenceSession(ENCODER, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    tok = np.concatenate([s.run(None, {name: o[None]})[0] for o in obs])
    return np.clip(np.round(np.clip(tok, FSQ_MIN, FSQ_MAX) / FSQ_STEP) * FSQ_STEP, FSQ_MIN, FSQ_MAX).astype(np.float32)


def clip_50hz(clip_dir, sonic_names):
    z = np.load(os.path.join(clip_dir, "motion.npz"))
    m = json.load(open(os.path.join(clip_dir, "meta.json")))
    fps = float(m["fps"])
    src = np.arange(z["joint_pos"].shape[0]) / fps
    t50 = np.arange(0.0, src[-1] + 1e-9, 0.02)
    jp = np.stack([np.interp(t50, src, z["joint_pos"][:, m["joint_names"].index(j)]) for j in sonic_names], 1)
    q = z["body_quat_w"][:, m["body_names"].index("pelvis")][np.clip(np.round(t50 * fps).astype(int), 0, len(src) - 1)]
    return jp, q / np.linalg.norm(q, axis=1, keepdims=True)


def bridged_tokens(q_now, clip_dir, sonic_names, n_bridge=50):
    """Tokens for [n_bridge steps easing from q_now to the clip's first frame] + [the clip]."""
    jp, q = clip_50hz(clip_dir, sonic_names)
    w = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_bridge))[:, None]  # smooth ease
    bridge = (1 - w) * np.asarray(q_now)[None] + w * jp[:1]
    return encode(np.concatenate([bridge, jp]), np.concatenate([np.repeat(q[:1], n_bridge, 0), q]))
