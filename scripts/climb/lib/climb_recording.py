"""Bags from the climb teachers in the same layout as the teleop takes.

A teleop take (``fiatlux_teleop.teleop_recording.TeleopTrajectoryRecorder``) and a climb/descent bag
(``record_climb.py``) are both written by the benchmark's ``TrajectoryRecorder``. Three things made
the climb bags differ from the teleop ones; ``record_climb.py --teleop_layout`` closes all three:

* ``joint_pos_target``: the complete commanded joint vector (43 joints: 29 body + 14 Dex3), which
  teleop records every step. It is the policy-agnostic action: Psi-0's SONIC token is encoded from
  the executed motion, a joint-space policy (pi-0 style action chunks, ACT, diffusion) takes these
  targets directly, and both kinds of take command the same actuators through the same PD gains
  (SONIC's torques are retargeted through the benchmark's gains, ``fiatlux_task.groot``).
* ``ego.mp4``: the head camera, 512x512 at the D435's 69.4 deg horizontal FOV, one frame per
  recorded step, next to ``run.h5``, exactly as ``subtask_teleop`` configures it and
  ``sonic_teleop.py`` captures it.
* metadata: ``layout_seed`` (the room; the parent records only the reset seed), and
  ``action_joint_order`` / ``action_terms`` read from the live action manager (the parent's are
  static Inspire-hand names), the same correction the teleop recorder makes.

The recorded ``actions`` stay what each source actually sent (teleop: 16 operator commands; climb: 43
joint targets in the action manager's order); ``meta.policy`` says which (``teleop_vr`` /
``ladderman:<checkpoint>``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fiatlux_task.recording import TrajectoryRecorder

EGO_SIDE = 512  # subtask_teleop's head-camera resolution (an exact 2x of GR00T's 256)


def add_teleop_ego_camera(cfg) -> None:
    """Give the env the head camera the teleop envs carry: the benchmark's ego camera at 512x512."""
    from fiatlux_task.tasks.manager_based.fiatlux_task.scene_cfg import add_ego_camera

    if getattr(cfg.scene, "ego_camera", None) is None:
        add_ego_camera(cfg.scene)
    cfg.scene.ego_camera.height = EGO_SIDE
    cfg.scene.ego_camera.width = EGO_SIDE


def ego_video(env, out_dir: str, camera: str = "ego_camera", name: str = "ego.mp4"):
    """``ego.mp4`` in ``out_dir``, streamed (constant memory), as the teleop driver writes it. ``camera`` / ``name``:
    another scene camera into another file (``cam_d455`` -> ``d455.mp4``, the D455 head kit's colour camera)."""
    teleop_src = Path(__file__).resolve().parents[3] / "source" / "fiatlux_teleop"
    if str(teleop_src) not in sys.path:
        sys.path.insert(0, str(teleop_src))
    from fiatlux_teleop.teleop_recording import StreamingVideoRecorder

    class _Exact(StreamingVideoRecorder):
        # imageio's ffmpeg writer RESCALES frames to a multiple of 16 by default: the D455's 640x360 came out 640x368,
        # stretched. 8 divides 360 and libx264's 4:2:0 needs only even sizes, so the frames are stored as rendered.
        def capture(self, pose=None, overlay=None):
            if self._writer is None:
                import imageio.v2 as imageio

                os.makedirs(os.path.dirname(self._out_path) or ".", exist_ok=True)
                self._writer = imageio.get_writer(
                    self._out_path, fps=self._fps, codec="libx264", quality=8, macro_block_size=8
                )
            super().capture(pose, overlay)

    return _Exact(env, env.scene[camera], os.path.join(out_dir, name), fps=50)


class ClimbTrajectoryRecorder(TrajectoryRecorder):
    """``TrajectoryRecorder`` plus the teleop take's ``joint_pos_target`` column and metadata."""

    def __init__(self, env, *, layout_seed: int | None, **kwargs):
        super().__init__(env, **kwargs)
        self._robot = env.scene["robot"]
        self._meta["layout_seed"] = layout_seed
        self._meta["source"] = "teacher_rollout"
        self.sonic_on = False  # enable_sonic(): the SONIC columns below, for a SONIC-driven run
        self.sonic: dict | None = None
        try:  # as TeleopTrajectoryRecorder: the action joints of the robot that actually ran
            am = env.action_manager
            terms: dict[str, list[str]] = {}
            for name in am.active_terms:
                term = am.get_term(name) if hasattr(am, "get_term") else am._terms[name]
                terms[name] = list(getattr(term, "_joint_names", []) or [])
            if terms:
                self._meta["action_terms"] = terms
                self._meta["action_joint_order"] = [j for names in terms.values() for j in names]
        except Exception as e:  # noqa: BLE001 - metadata must never stop a recording
            print(f"[climb_recording] WARNING: live action joints not resolved ({e})", flush=True)

    def enable_sonic(self, token_dim: int = 64) -> None:
        """Record what SONIC was fed on every row, the labels a token-output policy (Psi-0 -> SONIC) trains on:
        ``sonic_token`` (the 64-d token the decoder got for this row's action), ``sonic_phase`` (0 walk, 1 climb,
        -1 = no SONIC step this row), ``sonic_cmd`` (the steering layer's vx, vy, wz; 0 in the climb),
        ``sonic_walk_row`` (walk_db row, -1 in the climb), ``sonic_clip_step`` (climb clip index, -1 in the walk) and
        ``sonic_ladder_est`` (the 5 head-lidar ladder features the decoder got; NaN when it got none). The driver sets
        ``self.sonic`` before each ``record_step``; it is consumed by that row, so a row nobody set reads phase -1."""
        self.sonic_on, self._tok_dim = True, int(token_dim)
        self._meta["sonic_fields"] = {"token_dim": int(token_dim), "phase": {"walk": 0, "climb": 1, "none": -1}}

    def _sonic_fields(self) -> dict:
        import torch

        n, dev = self._robot.data.joint_pos.shape[0], self._robot.data.joint_pos.device
        s = self.sonic or {}
        self.sonic = None

        def col(key, default, dtype=torch.float32):
            v = s.get(key)
            if v is None:
                return default
            v = (
                torch.as_tensor(v, dtype=dtype, device=dev).reshape(1, -1)
                if dtype != torch.int64
                else torch.as_tensor(v, dtype=dtype, device=dev).reshape(1)
            )
            return v.expand(n, *v.shape[1:]).clone()

        return {
            "sonic_token": col("token", torch.zeros(n, self._tok_dim, device=dev)),
            "sonic_phase": col("phase", torch.full((n,), -1, dtype=torch.int64, device=dev), torch.int64),
            "sonic_cmd": col("cmd", torch.zeros(n, 3, device=dev)),
            "sonic_walk_row": col("walk_row", torch.full((n,), -1, dtype=torch.int64, device=dev), torch.int64),
            "sonic_clip_step": col("clip_step", torch.full((n,), -1, dtype=torch.int64, device=dev), torch.int64),
            "sonic_ladder_est": col("ladder_est", torch.full((n, 5), float("nan"), device=dev)),
        }

    def close_in_flight(self) -> int:
        """Close every episode still running (the run hit its step limit) as TRUNCATED, so it is written: a climb that
        reached the platform and timed out there was otherwise dropped from the bag ("0 episodes"). Returns how many."""
        import numpy as np

        if not self._buf.get("done"):
            return 0
        done = np.asarray(self._buf["done"][-1]).reshape(-1)
        open_ = ~done.astype(bool)
        if not open_.any():
            return 0
        for k in ("done", "truncated"):
            if k in self._buf:
                row = np.array(self._buf[k][-1], copy=True).reshape(-1)
                row[open_] = True
                self._buf[k][-1] = row.reshape(np.shape(self._buf[k][-1]))
        self._flush_completed()
        return int(open_.sum())

    def gate_fields(self) -> dict:
        # Called inside the parent's record_step, before the step is buffered: the extra column
        # lands in the same row as everything else.
        fields = super().gate_fields()
        fields["joint_pos_target"] = self._robot.data.joint_pos_target
        if self.sonic_on:
            fields.update(self._sonic_fields())
        return fields
