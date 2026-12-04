# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Subscribe to NVIDIA's Pico teleop server instead of reimplementing it.

Their ``gear_sonic/scripts/pico_manager_thread_server.py`` already does everything hard about
turning a Pico into a policy reference: reading the tracker, the Unity-to-robot transform, the
per-keypoint rotation offsets, and -- the part that cannot reasonably be ported -- calibrating the
operator's wrists against the G1's own kinematics using their robot model. Their MuJoCo sim is
just a consumer of what it publishes. This makes Isaac another consumer.

That is the whole point: nothing of theirs is reimplemented here, so the calibration comes for
free and cannot drift from their version.

WIRE FORMAT, from ``gear_sonic/utils/teleop/zmq/zmq_planner_sender.py``:

    [topic bytes][1024-byte JSON header padded with NULs][concatenated little-endian fields]

The header is ``{"v":1,"endian":"le","count":1,"fields":[{"name":..,"dtype":..,"shape":[..]}]}``,
so the payload is self-describing and the decoder below does not hard-code any layout.

The ``planner`` topic carries what the policy's teleop mode needs: ``vr_position`` (9),
``vr_orientation`` (12), plus mode, movement, facing, and optionally upper-body and hand joints.

Run their server per their runbook (``pico_manager_thread_server.py --manager``), then point this
at it. The controller gestures in that runbook -- A+B+X+Y to start and calibrate, A+X for pose
mode -- drive the server's calibration state machine, not anything here.
"""

from __future__ import annotations

import json

import numpy as np

HEADER_SIZE = 1024
_DTYPES = {"f32": np.float32, "f64": np.float64, "i32": np.int32,
           "i64": np.int64, "u8": np.uint8, "u32": np.uint32}


def decode(msg: bytes, topic: str = "planner") -> dict | None:
    """Decode one message into {field name: numpy array}. Returns None if it is not ours."""
    tb = topic.encode()
    if not msg.startswith(tb):
        return None
    body = msg[len(tb):]
    if len(body) < HEADER_SIZE:
        return None
    try:
        head = json.loads(body[:HEADER_SIZE].rstrip(b"\x00").decode("utf-8"))
    except Exception:
        return None
    out, off, payload = {}, 0, body[HEADER_SIZE:]
    for f in head.get("fields", []):
        dt = _DTYPES.get(f.get("dtype"))
        if dt is None:
            return out
        n = int(np.prod(f.get("shape", [1])))
        nbytes = n * np.dtype(dt).itemsize
        if off + nbytes > len(payload):
            break
        out[f["name"]] = np.frombuffer(payload[off:off + nbytes], dtype=dt).reshape(
            f.get("shape", [n])).copy()
        off += nbytes
    return out


class PlannerSubscriber:
    """Latest planner message from their server, non-blocking.

    Always drains to the newest waiting message: the reference must be the operator's current
    pose, not a queue of stale ones.
    """

    def __init__(self, host: str = "localhost", port: int = 5555, topic: str = "planner"):
        import zmq

        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt_string(zmq.SUBSCRIBE, topic)
        self._sock.connect(f"tcp://{host}:{port}")
        self._zmq = zmq
        self.topic = topic
        self.latest: dict | None = None
        self.count = 0

    def poll(self) -> dict | None:
        while True:
            try:
                raw = self._sock.recv(self._zmq.NOBLOCK)
            except Exception:
                break
            d = decode(raw, self.topic)
            if d:
                self.latest, self.count = d, self.count + 1
        return self.latest

    def three_point(self):
        """(positions (9,), orientations (12,)) as the encoder wants them, or (None, None)."""
        d = self.latest
        if not d:
            return None, None
        p = d.get("vr_position")
        q = d.get("vr_orientation")
        if p is None or q is None:
            return None, None
        return np.asarray(p, np.float32).reshape(-1), np.asarray(q, np.float32).reshape(-1)

    def close(self):
        try:
            self._sock.close()
            self._ctx.term()
        except Exception:
            pass
