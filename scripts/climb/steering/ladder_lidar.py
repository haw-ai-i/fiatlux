"""Where is the ladder, from the robot's own head lidar (no simulator ground truth at run time).

The benchmark's Mid-360 lidar (32 channels, vertical field of view as fiatlux_task.sensors sets it -- ladder_lidar_model.npz
was built from +-25 deg scans --, 2 deg horizontal, ray-casts the ground and the ladder)
is a policy observation (`lidar_ranges`). This turns one scan into the 5 ladder numbers SONIC takes
(sonic_torch.ladder_features: forward, left, up of the ladder's root in the robot's heading frame, sin/cos of its
yaw relative to the robot), using only:
  * the scan, as points relative to the sensor (equivalently range x the pattern's known ray direction),
  * the sensor's roll/pitch (IMU + leg kinematics) to level it,
  * the pelvis-to-sensor transform (forward kinematics from the joint encoders),
  * a fixed point model of the ladder (its known shape, built once by build_model from simulator scans -- like a
    CAD model; never the ladder's pose).
Method: level the scan, find the floor as the lowest dense layer of hits, keep what stands above it (ladder hits),
and fit the model by 2-D ICP (x, y, yaw; the ladder stands on the floor), tracked from the previous estimate and
re-seeded over yaws when the fit degrades.

    python scripts/climb/steering/ladder_lidar.py build --dumps <lidar npz ...> --out ladder_lidar_model.npz
    python scripts/climb/steering/ladder_lidar.py grade --dumps <lidar npz ...> --model ladder_lidar_model.npz
"""

from __future__ import annotations

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import argparse

import numpy as np
from scipy.spatial import cKDTree


def qmat(q):
    """wxyz quaternion(s) [..., 4] -> rotation matrices [..., 3, 3]."""
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)  # fmt: skip


def yaw_of(q):
    w, x, y, z = (q[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_model(dumps, voxel=0.01):
    """Ladder-local points from scans + the TRUE ladder pose (shape only; offline)."""
    pts, roots = [], []
    for p in dumps:
        z = np.load(p)
        for h, lp, lq in zip(z["hits_w"], z["ladder_pos"], z["ladder_quat"]):
            h = h[np.isfinite(h).all(1)]
            h = h[h[:, 2] > 0.02]  # above the floor: the ladder is the only other ray target
            loc = (h - lp) @ qmat(lq)  # world -> ladder frame
            loc[:, 2] += lp[2]  # z measured from the FLOOR (the ladder stands on it), not from the ladder's root
            pts.append(loc)
            roots.append(lp[2])
    pts = np.concatenate(pts)
    sd = []
    for p in [d for d in dumps if "spawn" in d] or dumps:  # which way the climbing side faces, in the ladder's frame:
        z = np.load(
            p
        )  # where S10's own spawn stands (frame 0 of a spawn run). NOT the walk's approach point: that came
        k = 0  # in at ~45 degrees and put the climbing spot 45 degrees off the ladder's axis (hand-overs 40-50 deg off)
        v = ((z["root_pos"][k] - z["ladder_pos"][k]) @ qmat(z["ladder_quat"][k]))[:2]
        sd.append(v / np.linalg.norm(v))
    global STEP_DIR
    STEP_DIR = np.mean(sd, 0) / np.linalg.norm(np.mean(sd, 0))
    key = np.round(pts / voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return pts[idx], float(np.median(roots))


class LadderLidar:
    """Tracks the ladder pose in the LEVELLED sensor frame (sensor heading, z up)."""

    def __init__(self, model_pts, root_h, step_dir=None):
        self.m = np.asarray(model_pts, np.float64)
        self.root_h = float(root_h)  # the ladder root's height above the floor (part of the known shape)
        self.step_dir = None if step_dir is None else np.asarray(step_dir, np.float64)
        self.mxy = self.m.copy()
        self.prev = None  # (x, y, yaw) in the levelled sensor frame
        self.resid = None
        # TRACKER: the ladder hardly moves, so once locked a new scan may only NUDGE the estimate. On the ladder
        # (tread 2 up) the scans see less of it and single fits wander (5.8 cm / 27 deg at tread 2 vs 1.6 cm / 0.8 deg
        # at tread 1): a fit further than the gate from the odometry-carried estimate is rejected, an accepted one is
        # blended in by `alpha`; after `reacquire` rejections in a row the next fit is taken as is (the ladder moved)
        self.gate_pos, self.gate_yaw, self.alpha, self.reacquire = 0.04, np.radians(3.0), 0.2, 150
        self.rejects = 0
        # a fit whose median hit-to-model distance is above this re-seeds over headings (a right fit: ~0.4 cm on the
        # sim scans; the wrong side of the ladder: 1.3-3.3 cm); a re-seeded fit this good and twice as good as the
        # tracked one replaces it at once instead of waiting out the gate
        self.reseed_resid = 0.01

    def _icp(self, pts, x, y, yaw, iters=20, trim=0.9):
        """Each SCAN point -> its nearest MODEL point, in 3-D (the scan is a partial view of the model: on the ladder
        the head sees only part of it). The old model -> scan direction pulled every unseen model point onto the
        nearest visible hit and slid the fit 3-7 cm along the climbing axis even when started at the true pose;
        this direction stays within 0.2 cm there. The worst 10% of pairs are dropped. Solves x, y, yaw only."""
        if not hasattr(self, "_mtree"):
            self._mtree = cKDTree(self.m)
        for _ in range(iters):
            loc = (pts - [x, y, self.floor]) @ rz(yaw)  # scan -> ladder frame
            d, j = self._mtree.query(loc, distance_upper_bound=0.25)
            ok = np.isfinite(d)
            if ok.sum() < 20:
                return x, y, yaw, np.inf
            ok &= d <= np.quantile(d[ok], trim)
            a = (self.m[j[ok]] @ rz(yaw).T)[:, :2] + [x, y]  # matched model points, in the sensor frame
            b = pts[ok, :2]
            ca, cb = a.mean(0), b.mean(0)
            H = (a - ca).T @ (b - cb)
            th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            t = cb - R @ ca
            x, y = (R @ [x, y]) + t
            yaw += th
        d, _ = self._mtree.query((pts - [x, y, self.floor]) @ rz(yaw))  # fit quality: every hit should lie on the model
        return x, y, yaw, float(np.median(d))

    def _ok(self, r):
        """Task prior (not state): the robot approaches and climbs from the ladder's STEP side, so that side faces
        the sensor (the origin of the levelled frame)."""
        if not np.isfinite(r[3]) or self.step_dir is None:
            return np.isfinite(r[3])
        c, s_ = np.cos(r[2]), np.sin(r[2])
        face = np.array([c * self.step_dir[0] - s_ * self.step_dir[1], s_ * self.step_dir[0] + c * self.step_dir[1]])
        return float(face @ (-np.array([r[0], r[1]]))) > 0.0

    def update(self, pts_level, odom=None):
        """pts_level: [N, 3] scan points in the levelled sensor frame. odom: the sensor's (x, y, yaw) in the robot's
        ODOMETRY frame (IMU + leg kinematics), so the last fit is carried along as the robot walks instead of being
        held in a sensor frame that has moved on. Returns (x, y, z_floor, yaw) in the current levelled sensor frame,
        or None before a first fit."""
        if odom is not None and getattr(self, "prev_odom", None) is not None:
            ox, oy, oyaw = odom
            px, py, pyaw = self.prev_odom
            c, s_ = np.cos(oyaw), np.sin(oyaw)
            self.prev = (c * (px - ox) + s_ * (py - oy), -s_ * (px - ox) + c * (py - oy), pyaw - oyaw)
        p = pts_level[np.isfinite(pts_level).all(1)]
        if len(p) < 50:
            return None
        # the floor: the densest height layer near the bottom of the scan (not the lowest hit: with range noise that
        # is an outlier and put the floor -- and the ladder's height -- 3-4 cm low). Its spread is the sensor noise
        # estimate, which sets the ladder cut and the re-seed threshold (noiseless sim: 4 cm / 1 cm as before)
        zs = p[:, 2]
        bins = np.arange(zs.min(), zs.min() + 0.6, 0.02)
        hist, edges = np.histogram(zs, bins=bins)
        z0 = edges[int(np.argmax(hist))] + 0.01
        layer = zs[np.abs(zs - z0) < 0.08]
        self.floor = float(np.median(layer))
        self.noise = float(1.4826 * np.median(np.abs(layer - self.floor)))
        self.reseed_resid = 0.01 + 2.0 * self.noise
        lad = p[p[:, 2] > self.floor + max(0.04, 4.0 * self.noise)]
        if len(lad) < 20:
            return None
        cands = []
        if self.prev is not None:
            cands.append(self.prev)
        if self.prev is None or (self.resid is not None and self.resid > self.reseed_resid):
            c = lad[:, :2].mean(0)
            for yw in np.radians(np.arange(-180, 180, 30)):  # re-seed: centroid + 12 headings
                cands.append((c[0], c[1], yw))
        best = None
        for x, y, yw in cands:
            r = self._icp(lad, x, y, yw)
            r2 = self._icp(lad, r[0], r[1], r[2] + np.pi)  # the A-frame is nearly front/back symmetric: its twin
            if min(r[3], r2[3]) > 0.6 * max(r[3], r2[3]):  # no clear winner on fit: the step-side prior decides
                r = r if self._ok(r) or not self._ok(r2) else r2
            elif r2[3] < r[3]:  # one side fits clearly better: believe the scan (the walk can start BEHIND the
                r = r2  # ladder, room 3: there the prior picked the wrong side, 0.02 vs 3.3 cm fit)
            if not np.isfinite(r[3]):
                continue
            if (
                self.prev is not None
                and abs(np.angle(np.exp(1j * (r[2] - self.prev[2])))) > np.radians(60)
                and (r[3] > 0.6 * (self.resid or 1.0) or len(lad) < 150)
            ):
                continue  # a heading jump is believed only if it fits clearly better, on enough hits (at the top of the
                # ladder ~50 hits; with drifting odometry a fit there flipped 180 deg on a noisy residual)
            if best is None or r[3] < best[3]:
                best = r
        if best is None:  # no fit this scan: the last one, carried along by odometry
            return None if self.prev is None else (self.prev[0], self.prev[1], self.floor + self.root_h, self.prev[2])
        reacquired = self.resid is not None and best[3] < self.reseed_resid and best[3] < 0.5 * self.resid
        if self.prev is not None and self.rejects < self.reacquire and not reacquired:  # tracking: gate, then blend
            px, py, pyaw = self.prev
            dyaw = float(np.angle(np.exp(1j * (best[2] - pyaw))))
            if np.hypot(best[0] - px, best[1] - py) > self.gate_pos or abs(dyaw) > self.gate_yaw:
                self.rejects += 1
                return px, py, self.floor + self.root_h, pyaw  # keep the carried estimate
            best = (
                px + self.alpha * (best[0] - px),
                py + self.alpha * (best[1] - py),
                pyaw + self.alpha * dyaw,
                best[3],
            )
        self.rejects = 0
        self.prev, self.resid = best[:3], best[3]
        if odom is not None:  # remember the fit in the odometry frame
            ox, oy, oyaw = odom
            c, s_ = np.cos(oyaw), np.sin(oyaw)
            self.prev_odom = (ox + c * best[0] - s_ * best[1], oy + s_ * best[0] + c * best[1], oyaw + best[2])
        return best[0], best[1], self.floor + self.root_h, best[2]


def level_points(hits_w, sensor_pos, sensor_quat):
    """Scan hits -> the levelled sensor frame (sensor position, sensor heading, z up). Uses only the sensor-relative
    hit vectors and the sensor's roll/pitch; the sensor's world position/heading cancel out."""
    hits_w = hits_w[np.isfinite(hits_w).all(1)]
    rel = (hits_w - sensor_pos) @ qmat(sensor_quat)  # sensor frame (= range x ray direction)
    R = qmat(sensor_quat)
    Rl = rz(-yaw_of(sensor_quat)) @ R  # roll/pitch only
    return rel @ Rl.T


def to_features(est, sensor_pos, sensor_quat, root_pos, root_quat):
    """(x, y, z_floor, yaw) in the levelled sensor frame -> sonic_torch.ladder_features layout, relative to the
    pelvis in its heading frame. The pelvis->sensor transform is kinematics (both poses come from the same robot)."""
    x, y, zf, yw = est  # zf: the ladder ROOT's height in the levelled sensor frame
    sy, ry = yaw_of(sensor_quat), yaw_of(root_quat)
    p_w = sensor_pos + rz(sy) @ [x, y, zf]  # (relative use only: sensor_pos cancels against root_pos below)
    d = p_w - root_pos
    c, s = np.cos(ry), np.sin(ry)
    rel_yaw = sy + yw - ry
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2], np.sin(rel_yaw), np.cos(rel_yaw)])


def grade(dumps, model, root_h, step_dir=None):
    from sonic_torch import ladder_features

    errs = []
    for p in dumps:
        z = np.load(p)
        est = LadderLidar(model, root_h, step_dir)
        for i in range(len(z["step"])):
            pl = level_points(z["hits_w"][i], z["sensor_pos"][i], z["sensor_quat"][i])
            e = est.update(pl, odom=(z["sensor_pos"][i][0], z["sensor_pos"][i][1], float(yaw_of(z["sensor_quat"][i]))))
            truth = ladder_features(
                z["root_pos"][i : i + 1],
                z["root_quat"][i : i + 1],
                z["ladder_pos"][i : i + 1],
                z["ladder_quat"][i : i + 1],
            )[0]
            if e is None:
                errs.append([np.nan] * 4)
                continue
            f = to_features(e, z["sensor_pos"][i], z["sensor_quat"][i], z["root_pos"][i], z["root_quat"][i])
            dyaw = np.degrees(np.arctan2(np.sin(np.arctan2(f[3], f[4]) - np.arctan2(truth[3], truth[4])),
                                         np.cos(np.arctan2(f[3], f[4]) - np.arctan2(truth[3], truth[4]))))  # fmt: skip
            errs.append([f[0] - truth[0], f[1] - truth[1], f[2] - truth[2], dyaw])
        e = np.array(errs[-len(z["step"]) :])
        ok = np.isfinite(e).all(1)
        print(f"[GRADE] {p}: {ok.sum()}/{len(e)} frames estimated; |error| median/p90: "
              f"fwd {np.nanmedian(abs(e[:, 0])) * 100:.1f}/{np.nanpercentile(abs(e[:, 0]), 90) * 100:.1f} cm, "
              f"left {np.nanmedian(abs(e[:, 1])) * 100:.1f}/{np.nanpercentile(abs(e[:, 1]), 90) * 100:.1f} cm, "
              f"up {np.nanmedian(abs(e[:, 2])) * 100:.1f}/{np.nanpercentile(abs(e[:, 2]), 90) * 100:.1f} cm, "
              f"yaw {np.nanmedian(abs(e[:, 3])):.1f}/{np.nanpercentile(abs(e[:, 3]), 90):.1f} deg", flush=True)  # fmt: skip
    e = np.array(errs)
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "grade"])
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "build":
        m, rh = build_model(a.dumps)
        np.savez(a.out, points=m, root_h=rh, step_dir=STEP_DIR)
        print(f"[MODEL] {len(m)} ladder points, extent {m.min(0).round(2)} .. {m.max(0).round(2)} -> {a.out}")
    else:
        M = np.load(a.model)
        e = grade(a.dumps, M["points"], float(M["root_h"]), M["step_dir"] if "step_dir" in M.files else None)
        ok = np.isfinite(e).all(1)
        print(
            f"[GRADE] ALL: {ok.mean() * 100:.0f}% frames; error sd fwd {np.nanstd(e[:, 0]) * 100:.1f} cm, left "
            f"{np.nanstd(e[:, 1]) * 100:.1f} cm, up {np.nanstd(e[:, 2]) * 100:.1f} cm, yaw {np.nanstd(e[:, 3]):.1f} deg"
        )
