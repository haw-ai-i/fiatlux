"""Scripted walking for the walk-then-climb demos: the benchmark teleop's own leg controller, driven by a waypoint.

The legs and waist come from NVIDIA's GR00T-WholeBodyControl Walk / Balance ONNX policies, under exactly the
contract ``scripts/teleop/sonic_teleop.py`` uses for every teleop take (86-number observation x 6 steps of
history -> 15 targets: 12 leg joints + 3 waist joints; Walk while the speed command is above 0.05, Balance
otherwise). That contract is copied here, not imported: the teleop driver is one long ``main()`` and a
script, and it stays untouched.

What is new is the command source. Instead of a thumbstick, ``WaypointCommand`` steers the robot to a target
pose (position + heading) with a proportional velocity command in the robot's own frame, slowing near the goal
and turning in place first when the target is behind it. Its ``arrived`` flag is the handover condition.

Used by ``record_climb.py`` (``--walk_from``; ``--walk_s09`` also uses ``PathCommand``, ``physx_occupancy`` and
``plan_grid``), ``walk/walk_recovery.py`` and ``sonic/sonic_walk_eval.py``.
"""

from __future__ import annotations

import sys as _sys  # scripts/climb and its sub-folders on the path (sonic/, walk/, steering/)
from pathlib import Path as _P

for _d in ("", "sonic", "walk", "steering"):
    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / _d))

import collections
import math
import os

import numpy as np

_ONNX = "GR00T-WholeBodyControl-Walk.onnx"
_REPO = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)  # scripts/climb/walk/ -> repo root


def find_policy_dir() -> str:
    """Same search as sonic_teleop.py: SONIC_POLICY_DIR, then GR00T_WBC_DIR, then checkouts beside the repo."""
    explicit = os.environ.get("SONIC_POLICY_DIR")
    if explicit and os.path.isfile(os.path.join(explicit, _ONNX)):
        return explicit
    roots = [os.environ.get("GR00T_WBC_DIR", "")]
    roots += [
        os.path.join(_REPO, "..", "GR00T-WholeBodyControl"),
        os.path.join(_REPO, "..", "..", "GR00T-WholeBodyControl"),
        os.path.expanduser("~/GR00T-WholeBodyControl"),
    ]
    for root in roots:
        for layout in ("decoupled_wbc", "gr00t_wbc"):
            cand = os.path.join(root, layout, "sim2mujoco/resources/robots/g1/policy")
            if root and os.path.isfile(os.path.join(cand, _ONNX)):
                return os.path.normpath(cand)
    raise FileNotFoundError("GR00T-WholeBodyControl Walk/Balance ONNX not found; set SONIC_POLICY_DIR")


# --- the WBC contract, as in sonic_teleop.py -----------------------------------------------------------------
SONIC_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip
DEFAULT_15 = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0], dtype=np.float32)
DEFAULT_29 = np.zeros(29, dtype=np.float32)
DEFAULT_29[:15] = DEFAULT_15
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.5, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.5], dtype=np.float32)
HEIGHT_CMD = 0.74
OBS_DIM, HIST_LEN, N_ACT = 86, 6, 15
WALK_THRESHOLD = 0.05  # |command| above this runs Walk, below it Balance (as the teleop)


class WbcLegs:
    """GR00T-WBC Walk/Balance: (robot state, velocity command) -> 15 joint targets (legs + waist), radians."""

    def __init__(self, robot, policy_dir: str | None = None):
        import onnxruntime as ort

        d = policy_dir or find_policy_dir()
        self.walk = ort.InferenceSession(
            os.path.join(d, "GR00T-WholeBodyControl-Walk.onnx"), providers=["CPUExecutionProvider"]
        )
        self.bal = ort.InferenceSession(
            os.path.join(d, "GR00T-WholeBodyControl-Balance.onnx"), providers=["CPUExecutionProvider"]
        )
        self.in_name = self.walk.get_inputs()[0].name
        self.robot = robot
        jn = list(robot.joint_names)
        self.sidx = [jn.index(n) for n in SONIC_JOINTS]
        self.act_idx = self.sidx[:15]  # the 15 joints the policy drives, in the robot's own joint indices
        self.policy_dir = d
        self.reset()

    def _obs(self, cmd: np.ndarray) -> np.ndarray:
        r = self.robot.data
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0:3] = cmd * CMD_SCALE
        o[3] = HEIGHT_CMD
        o[7:10] = r.root_ang_vel_b[0].cpu().numpy() * ANG_VEL_SCALE
        o[10:13] = r.projected_gravity_b[0].cpu().numpy()
        q = r.joint_pos[0, self.sidx].cpu().numpy()
        qd = r.joint_vel[0, self.sidx].cpu().numpy()
        o[13:42] = (q - DEFAULT_29) * DOF_POS_SCALE
        o[42:71] = qd * DOF_VEL_SCALE
        o[71:86] = self.last_action
        return o

    def reset(self):
        """Clear the action history and warm the observation history with the CURRENT state (as the teleop)."""
        self.last_action = np.zeros(N_ACT, dtype=np.float32)
        z = np.zeros(3, dtype=np.float32)
        self.hist = collections.deque([self._obs(z)] * HIST_LEN, maxlen=HIST_LEN)

    def act(self, cmd: np.ndarray) -> tuple[np.ndarray, bool]:
        """15 joint targets (rad) for this step, and whether the Walk policy (not Balance) produced them."""
        self.hist.append(self._obs(cmd))
        walking = float(np.linalg.norm(cmd)) > WALK_THRESHOLD
        sess = self.walk if walking else self.bal
        self.last_action = sess.run(None, {self.in_name: np.concatenate(self.hist).astype(np.float32)[None]})[0][0]
        return self.last_action * ACTION_SCALE + DEFAULT_15, walking


def yaw_of(q) -> float:
    """Heading (rad) of a wxyz quaternion."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class WaypointCommand:
    """Velocity command [vx, vy, wz] (robot frame) that walks to a target pose and stops there.

    Far away: face the target and walk at it (turn in place first if it is more than ``turn_first`` off the
    nose). Close (within ``near``): hold the target HEADING and side-step / creep onto the spot. The WBC
    walks at roughly half the commanded speed, so the gains are on the command, and a minimum command keeps it
    from marching in place short of the goal. ``arrived`` once within ``pos_tol`` and ``yaw_tol`` (kept while within 1.5x of them) and the
    base has been slower than ``still_v`` for ``still_steps`` steps.
    """

    def __init__(self, target_xy, target_yaw, v_max=0.5, v_min=0.12, w_max=0.6, near=0.5, turn_first=0.9,
                 pos_tol=0.06, yaw_tol=math.radians(5.0), still_v=0.05, still_steps=50):  # fmt: skip
        self.txy = np.asarray(target_xy, dtype=np.float64)
        self.tyaw = float(target_yaw)
        self.v_max, self.v_min, self.w_max = v_max, v_min, w_max
        self.near, self.turn_first = near, turn_first
        self.pos_tol, self.yaw_tol, self.still_v, self.still_steps = pos_tol, yaw_tol, still_v, still_steps
        self.still = 0
        self.arrived = False
        self.on_spot = False
        self.dist = float("inf")
        self.yaw_err = float("inf")

    def __call__(self, xy, yaw, speed) -> np.ndarray:
        e = self.txy - np.asarray(xy, dtype=np.float64)
        self.dist = float(np.linalg.norm(e))
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = c * e[0] + s * e[1], -s * e[0] + c * e[1]  # target in the robot frame
        self.yaw_err = wrap(self.tyaw - yaw)
        cmd = np.zeros(3, dtype=np.float32)
        if self.arrived:  # latched: the caller is now easing the legs onto the handover pose, which moves the base
            return cmd
        if self.dist > self.near:
            bearing = math.atan2(ey, ex)
            cmd[2] = np.clip(1.5 * bearing, -self.w_max, self.w_max)
            if abs(bearing) < self.turn_first:
                v = np.clip(1.0 * self.dist, self.v_min, self.v_max) * math.cos(bearing)
                cmd[0] = v
        else:
            cmd[2] = np.clip(1.5 * self.yaw_err, -self.w_max, self.w_max)
            if self.dist > self.pos_tol:
                vx, vy = 1.2 * ex, 1.2 * ey
                n = math.hypot(vx, vy)
                k = np.clip(n, self.v_min, 0.3) / max(n, 1e-6)
                cmd[0], cmd[1] = vx * k, vy * k
            if abs(self.yaw_err) < self.yaw_tol:
                cmd[2] = 0.0
        # hysteresis: on the spot once inside the tolerance, and it stays so until 1.5x outside it -- the WBC
        # settles a few mm either side of where it stops and cannot creep the last few mm
        k = 1.5 if self.on_spot else 1.0
        self.on_spot = self.dist < k * self.pos_tol and abs(self.yaw_err) < k * self.yaw_tol
        if self.on_spot:
            cmd[:] = 0.0
        self.still = self.still + 1 if (self.on_spot and speed < self.still_v) else 0
        self.arrived = self.still >= self.still_steps
        return cmd


# --- path around the furniture (walk-then-climb from S09's own start) ----------------------------------------
def _seg_hits_box(p, q, box) -> bool:
    """Does the segment p->q pass through the axis-aligned box (xmin, ymin, xmax, ymax)? (Liang-Barsky)"""
    (x0, y0), (x1, y1) = p, q
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, x0 - box[0]), (dx, box[2] - x0), (-dy, y0 - box[1]), (dy, box[3] - y0)):
        if abs(pk) < 1e-12:
            if qk < 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def plan_path(start, goal, boxes, room=None, corner_pad=0.05):
    """Shortest path start -> goal around inflated axis-aligned boxes: a visibility graph on the box corners
    (pushed ``corner_pad`` outward), Dijkstra. ``room`` = (xmin, ymin, xmax, ymax) drops corners outside it.
    Returns the waypoints after the start, ending at the goal; [goal] when the straight line is clear."""
    import heapq

    nodes = [tuple(start), tuple(goal)]
    for b in boxes:
        for cx, cy in ((b[0] - corner_pad, b[1] - corner_pad), (b[2] + corner_pad, b[1] - corner_pad),
                       (b[0] - corner_pad, b[3] + corner_pad), (b[2] + corner_pad, b[3] + corner_pad)):  # fmt: skip
            if room is not None and not (room[0] < cx < room[2] and room[1] < cy < room[3]):
                continue
            if any(bb[0] < cx < bb[2] and bb[1] < cy < bb[3] for bb in boxes):
                continue
            nodes.append((cx, cy))
    n = len(nodes)
    free = lambda i, j: not any(_seg_hits_box(nodes[i], nodes[j], b) for b in boxes)  # noqa: E731
    dist = [math.inf] * n
    prev = [-1] * n
    dist[0] = 0.0
    pq = [(0.0, 0)]
    while pq:
        d, i = heapq.heappop(pq)
        if d > dist[i]:
            continue
        if i == 1:
            break
        for j in range(n):
            if j != i and free(i, j):
                nd = d + math.dist(nodes[i], nodes[j])
                if nd < dist[j]:
                    dist[j], prev[j] = nd, i
                    heapq.heappush(pq, (nd, j))
    if math.isinf(dist[1]):
        return None
    path, k = [], 1
    while k != 0:
        path.append(nodes[k])
        k = prev[k]
    return path[::-1]


class PathCommand:
    """Follow ``waypoints`` (x, y) then land on the last one with ``final_yaw``: intermediate points are passed
    through (face and walk; switch at ``pass_radius``), the last is a ``WaypointCommand`` (heading, tolerance,
    latched arrival). Exposes ``arrived``, ``dist``, ``yaw_err`` and ``leg`` (index of the current waypoint)."""

    def __init__(self, waypoints, final_yaw, pass_radius=0.30, **kw):
        self.wps = [np.asarray(w, dtype=np.float64) for w in waypoints]
        self.final = WaypointCommand(self.wps[-1], final_yaw, **kw)
        self.pass_radius = pass_radius
        self.leg = 0
        self.via = WaypointCommand(self.wps[0], 0.0, **kw)

    @property
    def arrived(self):
        return self.final.arrived

    @property
    def dist(self):
        return self.final.dist

    @property
    def yaw_err(self):
        return self.final.yaw_err

    def __call__(self, xy, yaw, speed) -> np.ndarray:
        while (
            self.leg < len(self.wps) - 1
            and float(np.linalg.norm(self.wps[self.leg] - np.asarray(xy))) < self.pass_radius
        ):
            self.leg += 1
        if self.leg == len(self.wps) - 1:
            return self.final(xy, yaw, speed)
        e = self.wps[self.leg] - np.asarray(xy, dtype=np.float64)
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = c * e[0] + s * e[1], -s * e[0] + c * e[1]
        bearing = math.atan2(ey, ex)
        self.final(xy, yaw, speed)  # keeps dist / yaw_err current for the log
        cmd = np.zeros(3, dtype=np.float32)
        cmd[2] = np.clip(1.5 * bearing, -self.final.w_max, self.final.w_max)
        if abs(bearing) < self.final.turn_first:
            cmd[0] = self.final.v_max * math.cos(bearing)
        return cmd


# --- occupancy from the physics scene itself (furniture can live only in PhysX/Fabric, not in the USD stage) -----
def physx_occupancy(
    x0,
    y0,
    x1,
    y1,
    res=0.10,
    heights=(0.25, 0.6, 0.95),
    probe_r=0.06,
    ignore=("Robot", "Bulb", "bulb", "ground", "Ground"),
):
    """Boolean grid [ny, nx] over [x0,x1]x[y0,y1] (world): True where a sphere of ``probe_r`` at any of ``heights``
    overlaps a collider whose prim path contains none of ``ignore``. Returns (grid, hits) with hits = {path: cells}."""
    import carb
    from omni.physx import get_physx_scene_query_interface

    sqi = get_physx_scene_query_interface()
    nx, ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    grid = np.zeros((ny, nx), dtype=bool)
    hits = {}
    for j in range(ny):
        for i in range(nx):
            cx, cy = x0 + (i + 0.5) * res, y0 + (j + 0.5) * res
            for z in heights:
                found = []

                def _cb(h, found=found):
                    p = str(h.rigid_body) if getattr(h, "rigid_body", None) else str(h.collision)
                    if not any(k in p for k in ignore):
                        found.append(p)
                    return True

                sqi.overlap_sphere(probe_r, carb.Float3(cx, cy, z), _cb, False)
                if found:
                    grid[j, i] = True
                    for p in found:
                        key = p.split("/")[4] if p.count("/") >= 4 else p
                        hits[key] = hits.get(key, 0) + 1
                    break
    return grid, hits


def plan_grid(grid, origin, res, start, goal, inflate=0.45, keep_free=0.35):
    """A* on the occupancy grid grown by ``inflate`` (cells within ``keep_free`` of the start/goal stay free), then
    line-of-sight smoothing. Returns world waypoints after the start, ending at the goal, or None."""
    import heapq

    ny, nx = grid.shape
    k = int(math.ceil(inflate / res))
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    disk = (xx * xx + yy * yy) * res * res <= inflate * inflate
    occ = np.zeros_like(grid)
    for j, i in zip(*np.nonzero(grid)):
        j0, j1, i0, i1 = max(0, j - k), min(ny, j + k + 1), max(0, i - k), min(nx, i + k + 1)
        occ[j0:j1, i0:i1] |= disk[(j0 - j + k) : (j1 - j + k), (i0 - i + k) : (i1 - i + k)]
    cell = lambda p: (int((p[1] - origin[1]) / res), int((p[0] - origin[0]) / res))  # noqa: E731
    world = lambda c: (origin[0] + (c[1] + 0.5) * res, origin[1] + (c[0] + 0.5) * res)  # noqa: E731
    s, g = cell(start), cell(goal)
    for c, p in ((s, start), (g, goal)):
        kk = int(keep_free / res)
        occ[max(0, c[0] - kk) : c[0] + kk + 1, max(0, c[1] - kk) : c[1] + kk + 1] = False
    if not (0 <= s[0] < ny and 0 <= s[1] < nx and 0 <= g[0] < ny and 0 <= g[1] < nx):
        return None
    dist = {s: 0.0}
    prev = {}
    pq = [(math.dist(s, g), 0.0, s)]
    nb = [(dj, di, math.hypot(dj, di)) for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di]
    while pq:
        _, d, c = heapq.heappop(pq)
        if c == g:
            break
        if d > dist.get(c, math.inf):
            continue
        for dj, di, w in nb:
            n = (c[0] + dj, c[1] + di)
            if 0 <= n[0] < ny and 0 <= n[1] < nx and not occ[n]:
                nd = d + w
                if nd < dist.get(n, math.inf):
                    dist[n], prev[n] = nd, c
                    heapq.heappush(pq, (nd + math.dist(n, g), nd, n))
    if g not in dist:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(prev[cells[-1]])
    cells = cells[::-1]

    def clear(a, b):
        n = int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) * 2 + 1
        return all(
            not occ[int(round(a[0] + (b[0] - a[0]) * t / n)), int(round(a[1] + (b[1] - a[1]) * t / n))]
            for t in range(n + 1)
        )

    out, cur = [], 0
    while cur < len(cells) - 1:
        nxt = len(cells) - 1
        while nxt > cur + 1 and not clear(cells[cur], cells[nxt]):
            nxt -= 1
        out.append(cells[nxt])
        cur = nxt
    pts = [world(c) for c in out]
    pts[-1] = tuple(goal)
    return pts
