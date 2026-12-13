"""Fine-tune GEAR-SONIC's decoder on sonic_ft_data.py's set (S09 teleop walks + S10 climb expert).

Starts from the released weights (sonic_torch.from_onnx), behaviour cloning on SONIC's own action units, loss in
radians of q_des (action x SONIC's per-joint scale) so a wrist and a hip count by the angle they move. Walk and
climb are sampled equally. Two bags are held out whole (one walk, one climb) and reported against the ORIGINAL
decoder on the same rows, so the number shows what fine-tuning changed.

    python scripts/climb/sonic/sonic_ft_train.py --data $CLIMB_DATA/sonic_ft/data.npz --out $CLIMB_DATA/sonic_ft/run1
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json
import os
import time

import numpy as np
import torch
from sonic_torch import from_onnx

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument(
    "--ladder_noise",
    type=float,
    nargs=3,
    default=[
        0.05,
        0.01,
        4.0,
    ],  # >= the lidar estimator's measured error (sd 3.5 cm fwd, 1.1 cm left, 3 deg; p90 6.7 cm, 4.7 deg)
    help="sigma of the error put on the ladder inputs each batch: forward/left (m), up (m), yaw (deg) -- the "
    "ladder pose a real robot would ESTIMATE (camera / lidar / marker), never the simulator's exact one",
)
ap.add_argument(
    "--init",
    default=None,
    help="start from this fine-tuned decoder (.pt with the same inputs) instead of "
    "the released weights: continue a model that already works (e.g. D5) and add one data source",
)
ap.add_argument(
    "--junction_weight",
    type=float,
    default=1.0,
    help="sampling weight, inside the climb half, of the rows in the first --junction_steps steps after a walk's "
    "hand-over (sonic_ft_data.py's J): every walk-then-climb failure happened there (bulb crushed / dropped "
    "at steps 130-360 from hand-overs the expert climbs from)",
)
ap.add_argument("--junction_steps", type=int, default=300)
ap.add_argument(
    "--walk_share", type=float, default=0.5, help="share of each batch drawn from walk rows (the rest climb)"
)
ap.add_argument(
    "--bulb_arm_weight",
    type=float,
    default=3.0,
    help="loss weight on the RIGHT (bulb) arm's 7 joints: blind SONIC climbed to the top but its bulb hand drifted "
    "into the platform edge at the wrist-rest (~step 1200) and left the bulb behind -- track that arm tighter",
)
ap.add_argument("--hold", nargs="+", default=["walktake_10", "climbclean__L9_s0"], help="bags held out whole")
a = ap.parse_args()
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

D = np.load(a.data)
X, Y, T, NAME = D["X"], D["Y"], D["T"], D["NAME"]
EXTRA = X.shape[1] - 994  # e.g. 5 ladder numbers (sonic_ft_data.py --ladder)
sc = torch.as_tensor(D["scale"], device=dev)
from fiatlux_task.groot import SONIC_JOINT_NAMES  # noqa: E402

jw = torch.ones(29, device=dev)
jw[[i for i, n in enumerate(SONIC_JOINT_NAMES) if n.startswith(("right_shoulder", "right_elbow", "right_wrist"))]] = (
    a.bulb_arm_weight
)
jw = jw / jw.mean()
held = np.isin(NAME, a.hold)
tr, va = np.nonzero(~held)[0], np.nonzero(held)[0]
J = D["J"] if "J" in D.files else np.full(len(T), -1)
cw = np.where((J[tr] >= 0) & (J[tr] < a.junction_steps), a.junction_weight, 1.0)  # within-climb row weight
w = np.where(
    T[tr] == 0, a.walk_share / max(1, (T[tr] == 0).sum()), (1 - a.walk_share) * cw / max(1e-9, cw[T[tr] == 1].sum())
)
print(
    f"[SONIC-FT] junction rows (first {a.junction_steps} steps after a hand-over): {int(((J[tr] >= 0) & (J[tr] < a.junction_steps)).sum())}"
    f", weight {a.junction_weight}",
    flush=True,
)
w = torch.as_tensor(w / w.sum())
Xg, Yg, Tg = torch.as_tensor(X, device=dev), torch.as_tensor(Y, device=dev), torch.as_tensor(T, device=dev)
m = from_onnx(extra=EXTRA).to(dev)
if a.init:
    _ck = torch.load(a.init, map_location="cpu", weights_only=False)
    _sd, _ie = dict(_ck["state_dict"]), int(_ck.get("extra", 0))
    if _ie == 5 and EXTRA == 5 + 12:  # a ladder model -> the oracle test: 12 new ZERO-weight columns before the ladder
        _w = _sd["net.0.weight"]  # input order 994 | oracle 12 | ladder 5, so the start model acts exactly like --init
        _sd["net.0.weight"] = torch.cat([_w[:, :994], torch.zeros(_w.shape[0], 12, dtype=_w.dtype), _w[:, 994:]], 1)
        print(f"[SONIC-FT] widened {a.init} (extra 5) with 12 zero-weight oracle inputs", flush=True)
    else:
        assert _ie == EXTRA, (a.init, _ie, EXTRA)
    m.load_state_dict(_sd)
    print(f"[SONIC-FT] starting from {a.init}", flush=True)
orig = from_onnx(extra=EXTRA).to(dev).eval()  # zero-weight extras: exactly the released decoder
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
vi = torch.as_tensor(va, device=dev)
tri = torch.as_tensor(tr, device=dev)
os.makedirs(a.out, exist_ok=True)


def noisy_ladder(x):
    """The last 5 inputs are the ladder (forward, left, up, sin yaw, cos yaw): perturb them as an estimate would be."""
    x = x.clone()
    sp, sz, sy = a.ladder_noise
    n = len(x)
    x[:, -5:-3] += sp * torch.randn(n, 2, device=x.device)
    x[:, -3] += sz * torch.randn(n, device=x.device)
    yaw = torch.atan2(x[:, -2], x[:, -1]) + torch.deg2rad(torch.tensor(sy, device=x.device)) * torch.randn(
        n, device=x.device
    )
    x[:, -2], x[:, -1] = torch.sin(yaw), torch.cos(yaw)
    return x


def rad_err(model, idx):
    with torch.no_grad():
        return {nm: float(((model(Xg[s]) - Yg[s]) * sc).abs().mean()) for k, nm in ((0, "walk"), (1, "climb"))
                for s in [idx[Tg[idx] == k]] if len(s)}  # fmt: skip


base = rad_err(orig, vi)
print(f"[SONIC-FT] {len(tr)} train rows, held out {list(a.hold)} ({len(va)} rows); ORIGINAL decoder on them: "
      + ", ".join(f"{k} {v:.3f} rad" for k, v in base.items()), flush=True)  # fmt: skip
t0, log = time.time(), []
for step in range(1, a.steps + 1):
    b = tri[torch.multinomial(w, a.batch, replacement=True).to(dev)]
    xb = Xg[b]
    if EXTRA >= 5:  # the ladder estimate is always the LAST 5 inputs (oracle inputs, if any, sit before it)
        xb = noisy_ladder(xb)
    loss = ((((m(xb) - Yg[b]) * sc) ** 2) * jw).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    if step % 2000 == 0 or step == a.steps:
        m.eval()
        v = rad_err(m, vi)
        m.train()
        log.append({"step": step, "loss": float(loss), **v})
        print(f"[SONIC-FT] step {step:6d} loss {float(loss):.5f} | held-out mean |q_des error|: "
              + ", ".join(f"{k} {x:.3f} rad (orig {base[k]:.3f})" for k, x in v.items()) + f" | {time.time() - t0:.0f} s", flush=True)  # fmt: skip
INPUTS = [
    "token(64): intended motion (clip / VR take)",
    "body angular velocity x10 (IMU)",
    "joint angle - default x10 (encoders)",
    "joint velocity x10 (encoders)",
    "own executed past actions x10",
    "gravity in body frame x10 (IMU)",
]
if EXTRA == 5 + 12:
    INPUTS.append(
        "ORACLE (12, hidden-information test): root velocity, pelvis/ankle heights, ankles in the ladder frame -- simulator state"
    )
if EXTRA >= 5:
    INPUTS.append(
        f"ladder pose estimate (5): sim pose + training noise {a.ladder_noise} (m, m, deg) -- needs a perception source on hardware"
    )
torch.save(
    {"state_dict": m.state_dict(), "extra": EXTRA, "inputs": INPUTS, "args": vars(a), "held_out": base},
    os.path.join(a.out, "sonic_decoder_ft.pt"),
)
json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
print(f"[SONIC-FT] saved {os.path.join(a.out, 'sonic_decoder_ft.pt')}")
