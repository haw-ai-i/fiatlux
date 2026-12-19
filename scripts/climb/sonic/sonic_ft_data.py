"""Fine-tune set for GEAR-SONIC's decoder: (994-number decoder input, SONIC action the bag's step asked for).

Per bag (staged under --takes/<name>/run.h5, intended-motion tokens from sonic_ft_tokens.py under --enc/<name>.npz):
  * the decoder input at step t is exactly what fiatlux_task.groot.SonicDecoder builds live: the token for step t,
    then 10-frame histories (oldest first; newest = the state the step was decided in, recorder row t-1) of body
    angular velocity, joint angle minus SONIC's default, joint velocity, SONIC's own past actions, and gravity in the
    body frame;
  * the label is the recorded joint target turned back into SONIC's action units. SonicDecoder sends SONIC's
    intended torque through the benchmark's PD gains (q_t = q + (tau_sonic + kd_ours dq) / kp_ours), so inverting
    it: tau = kp_ours (q_t - q) - kd_ours dq, q_des = q + (tau + kd_s dq) / kp_s, action = (q_des - default_s) / scale_s,
    with q, dq the state the step was decided in. Past actions in the history are the same inverted labels.
  * pushed bags (names containing 'walkrec', 'walkcup' or 'climbpush'): the label is the CLEAN target (offset +
    0.5 * actions, offset read off the rows before the pushes start);
  * 'dagger' bags (the student drove from step 0, no clean rows): offset = the robot's default pose;
  * 'handover' bags and DAgger hand-over practice runs: only the climb, rows after the handover; a practice run
    whose walk never handed over is skipped;
  * rows whose token window (t .. t+45) reaches the bag's last (respawn) row are dropped, and the first 11.

    python scripts/climb/sonic/sonic_ft_data.py --takes $CLIMB_DATA/sonic_ft/takes --enc $CLIMB_DATA/sonic_ft/enc_intent \
        --gains $CLIMB_DATA/sonic_ft/robot_gains.json --out $CLIMB_DATA/sonic_ft/data.npz
"""

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse
import json
import os

import h5py
import numpy as np
from fiatlux_task.groot import SONIC_JOINT_NAMES, _isaac_order
from sonic_torch import ORACLE_N, ladder_features, oracle_features

ap = argparse.ArgumentParser()
ap.add_argument("--takes", required=True)
ap.add_argument("--enc", required=True)
ap.add_argument("--gains", required=True)
ap.add_argument("--out", required=True)
ap.add_argument(
    "--oracle",
    action="store_true",
    help="HIDDEN-INFORMATION TEST: insert sonic_torch.oracle_features (12 privileged "
    "numbers: root velocity, pelvis/ankle heights, ankles in the ladder frame) before the ladder input",
)
ap.add_argument(
    "--ladder",
    action="store_true",
    help="append where the ladder is (sonic_torch.ladder_features, 5 numbers) at the state the step was decided in",
)
a = ap.parse_args()

G = next(iter(json.load(open(a.gains)).values()))
gn = G["joint_names"]
gi = [gn.index(j) for j in SONIC_JOINT_NAMES]
kp_o, kd_o = np.array(G["stiffness"])[gi], np.array(G["damping"])[gi]
def_o = np.array(G["default_joint_pos"])[gi]
def_s, kp_s, kd_s, sc_s = (_isaac_order(k).numpy().astype(np.float64) for k in range(4))
H = 10


def qrot_inv(q, v):
    w, u = q[:, :1], -q[:, 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def names_of(meta):
    n = meta["joint_names"]
    return n if isinstance(n, list) else eval(n)  # noqa: S307


X, Y, TASK, NAME, JUNC = [], [], [], [], []  # JUNC: steps since the walk's hand-over (-1: no hand-over)
for name in sorted(os.listdir(a.takes)):
    enc = os.path.join(a.enc, name + ".npz")
    if not os.path.exists(enc):
        continue
    tok = np.load(enc)["token"].astype(np.float32)
    with h5py.File(os.path.join(a.takes, name, "run.h5"), "r") as f:
        meta = json.loads(f.attrs["meta"])
        d = f["data"][sorted(f["data"].keys())[0]]
        s = d["step_in_episode"][()]
        w = np.where(np.diff(s) < 0)[0]
        n = int(w[0]) + 1 if len(w) else len(s)
        nm = names_of(meta)
        ix = [nm.index(j) for j in SONIC_JOINT_NAMES]
        q, dq = d["joint_pos"][:n][:, ix].astype(np.float64), d["joint_vel"][:n][:, ix].astype(np.float64)
        jt = d["joint_pos_target"][:n][:, ix].astype(np.float64)
        rq, aw = d["robot_root_quat"][:n].astype(np.float64), d["robot_root_ang_vel"][:n].astype(np.float64)
        rp, lp, lq = (d[k][:n].astype(np.float64) for k in ("robot_root_pos", "ladder_pos", "ladder_quat"))
        if a.oracle:
            orc = oracle_features(
                rp,
                rq,
                d["robot_root_lin_vel"][:n].astype(np.float64),
                d["joint_pos"][:n].astype(np.float64),
                nm,
                lp,
                lq,
            )
        dagger = name.startswith("dagger")
        pushed = "walkrec" in name or "walkcup" in name or "climbpush" in name or dagger
        act = (
            d["actions"][:n][:, ix].astype(np.float64) if pushed else None
        )  # (teleop takes carry 16-number arm actions)
    assert len(tok) >= n, (name, len(tok), n)
    label = jt
    if dagger:  # the student drove from step 0: no clean rows; the action term's offset is the robot default
        label = def_o + 0.5 * act
    elif pushed:
        off = jt[:20] - 0.5 * act[:20]
        assert np.abs(off - off.mean(0)).max() < 1e-4, name
        label = off.mean(0) + 0.5 * act
    start = 1
    _wtc = meta.get("walk_then_climb") or {}
    if dagger and _wtc and not _wtc.get("handed_over"):  # a hand-over practice run whose walk never handed over: no
        print(f"{name:32s}     0 rows | walk never handed over: no expert-labelled climb", flush=True)  # climb rows,
        continue  # and its walk rows carry the student's own actions, not labels (H2 took 3 such bags as climb rows)
    if name.startswith("handover") or (dagger and _wtc.get("handed_over")):  # walk-then-climb: the climb only
        start = int(_wtc.get("handover_row", 0)) + 1
    # SONIC action that each row's target means, given the state it was decided in (the row before)
    qp, dqp = np.vstack([q[:1], q[:-1]]), np.vstack([dq[:1], dq[:-1]])

    def to_sonic(target):  # joint target -> the SONIC action that SonicDecoder would turn into it
        tau = kp_o * (target - qp) - kd_o * dqp
        return ((qp + (tau + kd_s * dqp) / kp_s) - def_s) / sc_s

    a_s = to_sonic(label)  # the LABEL: what the expert/operator asked for (clean)
    a_x = to_sonic(jt)  # what was EXECUTED: SONIC's action history is its own executed past, not the labels
    ang = qrot_inv(rq, aw)
    grav = qrot_inv(rq, np.tile([0.0, 0.0, -1.0], (n, 1)))
    qrel = q - def_s
    lad = ladder_features(rp, rq, lp, lq) if a.ladder else np.zeros((n, 0))
    if not a.oracle:
        orc = np.zeros((n, 0))
    rows = range(max(start, H + 1), n - 46)
    for t in rows:
        h = slice(t - H, t)  # recorder rows t-10 .. t-1: the 10 newest states before step t
        X.append(
            np.concatenate(
                [
                    tok[t],
                    ang[h].ravel(),
                    qrel[h].ravel(),
                    dq[h].ravel(),
                    a_x[h].ravel(),
                    grav[h].ravel(),
                    orc[t - 1],
                    lad[t - 1],
                ]
            ).astype(np.float32)
        )
        Y.append(a_s[t].astype(np.float32))
    k = len(rows)
    TASK += [0 if name.startswith("walk") else 1] * k
    NAME += [name] * k
    JUNC += [t - start if start > 1 else -1 for t in rows]
    print(f"{name:32s} {k:5d} rows | label action range {np.abs(a_s[list(rows)]).max() if k else 0:.2f}", flush=True)
X, Y, TASK = np.stack(X), np.stack(Y), np.array(TASK, np.int8)
assert (
    X.shape[1] == 994 + (ORACLE_N if a.oracle else 0) + (5 if a.ladder else 0)
    and np.isfinite(X).all()
    and np.isfinite(Y).all()
)
np.savez(a.out, X=X, Y=Y, T=TASK, NAME=np.array(NAME), J=np.array(JUNC, np.int32), scale=sc_s.astype(np.float32))
print(f"[SONIC-DATA] {len(X)} rows (walk {int((TASK == 0).sum())}, climb {int((TASK == 1).sum())}) -> {a.out}")
