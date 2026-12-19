# ruff: noqa: E501  -- the feature tables read best one line per entry
"""Export fiatlux takes -- teleop or teacher rollouts alike -- into one LeRobot v2.1 dataset.

A take is a folder holding ``run.h5`` (one ``data/demo_0`` episode, the benchmark's
``TrajectoryRecorder`` layout), its ``meta.json`` and the head-camera ``ego.mp4`` (one frame per
recorded row). Teleop takes have all three; teacher rollouts have them when recorded with
``record_climb.py --teleop_layout``.

The dataset is policy-agnostic: every column is the robot's own state or command, in joint space,
with the joint names written into ``info.json``. A policy-specific format (Psi-0's SONIC token, a
pi-0 action chunk, end-effector deltas) is a transform of these columns, made by that policy's own
loader, not baked in here.

| column | shape | from the bag |
|---|---|---|
| ``observation.images.head`` | (H, W, 3) video | ``ego.mp4`` |
| ``observation.state`` | 43 | ``joint_pos`` (29 body + 14 Dex3) |
| ``observation.velocity`` | 43 | ``joint_vel`` |
| ``observation.root_pose`` | 7 | ``robot_root_pos`` + ``robot_root_quat`` (wxyz, world) |
| ``observation.root_velocity`` | 6 | ``robot_root_lin_vel`` + ``robot_root_ang_vel`` (world) |
| ``observation.eef_pose`` | 14 | ``eef_pose`` (right wrist) + ``eef_pose_left`` |
| ``action`` | 43 | ``joint_pos_target``: the commanded joint positions, same order as the state |

``action`` is what BOTH sources send to the same actuators through the same PD gains. The bag's own
``actions`` column (16 operator commands in teleop, 43 teacher targets in a rollout) is not exported:
it is source-specific. ``episodes.jsonl`` carries, per episode, the take's ``task_id``, ``source``
(``meta.policy``: ``teleop_vr``, ``ladderman:<checkpoint>``, ...), ``layout_seed``, reset seed and
whether the task's own gate fired. ``layout_seed`` is the room for every episode: teacher rollouts
record it as ``meta.layout_seed``, teleop takes as ``meta.seed`` (``layout_seed_from`` says which).

Rows: the bag's last row is the respawn pose after the episode ended (its ``step_in_episode`` wraps);
rows from the first wrap on are dropped. ``--fps`` below 50 keeps the recorded step nearest each
output frame (no interpolation: it would mix two different commands).

Runs anywhere with numpy, h5py, pyarrow, imageio (+ffmpeg); no simulator:

    uv run --no-project --with numpy --with h5py --with pyarrow --with imageio --with imageio-ffmpeg \\
        python export_lerobot.py --takes <take dir> [<take dir> ...] --out <dataset dir> \\
        [--instructions tasks.json] [--fps 50] [--size 512]

``tasks.json`` is ``{task_id: sentence}`` (``fiatlux-psi0 scripts/psi0/dump_task_instructions.py``
writes it from the benchmark's own table); a task without an entry uses its id as the sentence.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS_SRC = 50


def base_task_id(task_id: str) -> str:
    return task_id.replace("-Teleop-v0", "-v0").replace("-Training-v0", "-v0")


def load_take(take: Path) -> dict:
    with h5py.File(take / "run.h5", "r") as f:
        meta = json.loads(f.attrs["meta"])
        demos = sorted(f["data"].keys())
        if len(demos) != 1:
            raise SystemExit(f"{take}: expected one episode per take, found {demos}")
        d = f["data"][demos[0]]
        if "joint_pos_target" not in d:
            raise SystemExit(f"{take}: no joint_pos_target (a teacher rollout needs record_climb.py --teleop_layout)")
        keys = ["joint_pos", "joint_vel", "joint_pos_target", "robot_root_pos", "robot_root_quat", "robot_root_lin_vel",
                "robot_root_ang_vel", "eef_pose", "eef_pose_left", "step_in_episode", "success_term"]  # fmt: skip
        out = {k: d[k][()] for k in keys if k in d}
    return {"meta": meta, **out}


def last_live_row(step: np.ndarray) -> int:
    """Index after the last row of the episode: the first place ``step_in_episode`` goes backwards."""
    back = np.flatnonzero(np.diff(step.astype(np.int64)) < 0)
    return int(back[0]) + 1 if len(back) else len(step)


def stats_of(x: np.ndarray) -> dict:
    x = np.asarray(x, np.float64).reshape(len(x), -1)
    return {
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "count": [len(x)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes", type=Path, nargs="+", required=True, help="take folders (run.h5 + meta.json + ego.mp4)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--instructions", type=Path, default=None, help="{task_id: sentence} JSON")
    ap.add_argument("--fps", type=int, default=FPS_SRC, help="output frame rate (<= 50)")
    ap.add_argument(
        "--size", type=int, default=None, help="square image side to resize to (default: the recorded size)"
    )
    args = ap.parse_args()
    if not 0 < args.fps <= FPS_SRC:
        raise SystemExit("--fps must be in 1..50")
    sentences = json.loads(args.instructions.read_text()) if args.instructions else {}

    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "meta").mkdir(parents=True)

    names = None
    tasks: dict[str, int] = {}
    episodes, ep_stats, columns_all = [], [], {}
    cursor = 0
    hw = None
    for ep, take in enumerate(args.takes):
        t = load_take(take)
        meta = t["meta"]
        jn = list(meta["joint_names"])
        if names is None:
            names = jn
        order = [jn.index(n) for n in names]  # every take in the first take's joint order
        n_live = last_live_row(t["step_in_episode"])
        frames = imageio.mimread(str(take / "ego.mp4"), memtest=False)
        if len(frames) < n_live:
            raise SystemExit(f"{take}: {len(frames)} video frames for {n_live} recorded rows")
        src = np.unique(np.round(np.arange(0, n_live, FPS_SRC / args.fps)).astype(int).clip(0, n_live - 1))
        n = len(src)
        sentence = sentences.get(
            meta["task_id"], sentences.get(base_task_id(meta["task_id"]), base_task_id(meta["task_id"]))
        )
        ti = tasks.setdefault(sentence, len(tasks))

        cols = {
            "observation.state": t["joint_pos"][src][:, order],
            "observation.velocity": t["joint_vel"][src][:, order],
            "observation.root_pose": np.concatenate([t["robot_root_pos"][src], t["robot_root_quat"][src]], 1),
            "observation.root_velocity": np.concatenate(
                [t["robot_root_lin_vel"][src], t["robot_root_ang_vel"][src]], 1
            ),
            "observation.eef_pose": np.concatenate([t["eef_pose"][src], t["eef_pose_left"][src]], 1),
            "action": t["joint_pos_target"][src][:, order],
        }
        cols = {k: v.astype(np.float32) for k, v in cols.items()}
        table = {k: pa.array(list(v), type=pa.list_(pa.float32())) for k, v in cols.items()}
        table.update(
            {
                "timestamp": pa.array((np.arange(n) / args.fps).astype(np.float32)),
                "frame_index": pa.array(np.arange(n, dtype=np.int64)),
                "episode_index": pa.array(np.full(n, ep, np.int64)),
                "index": pa.array(cursor + np.arange(n, dtype=np.int64)),
                "task_index": pa.array(np.full(n, ti, np.int64)),
                "next.done": pa.array(np.arange(n) == n - 1),
            }
        )
        path = args.out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(table), path)

        vid = np.stack([frames[i][..., :3] for i in src])
        if args.size and vid.shape[1:3] != (args.size, args.size):
            from PIL import Image

            vid = np.stack([np.asarray(Image.fromarray(f).resize((args.size, args.size), Image.BILINEAR)) for f in vid])
        hw = vid.shape[1:3]
        vpath = args.out / "videos" / "chunk-000" / "observation.images.head" / f"episode_{ep:06d}.mp4"
        vpath.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(str(vpath), list(vid), fps=args.fps, codec="libx264", pixelformat="yuv420p", quality=8)

        # the gate fires on the episode's last step, whose row is the one the respawn overwrote: read all rows
        # One room field for every episode. A teacher rollout records it as meta.layout_seed; a teleop take records
        # only meta.seed, and that seed IS the room (the teleop driver seeds the layout with it, and the Psi-0
        # replay tool relies on the same to put a take back in its room).
        if meta.get("layout_seed") is not None:
            layout_seed, layout_from = meta["layout_seed"], "meta.layout_seed"
        elif str(meta.get("policy", "")).startswith("teleop"):
            layout_seed, layout_from = meta.get("seed"), "meta.seed (teleop: the room seed)"
        else:
            layout_seed, layout_from = None, "not recorded"
        success = bool(np.asarray(t.get("success_term", np.zeros(1))).any())
        episodes.append(
            {
                "episode_index": ep,
                "tasks": [sentence],
                "length": n,
                "task_id": meta["task_id"],
                "source": meta.get("policy"),
                "layout_seed": layout_seed,
                "layout_seed_from": layout_from,
                "seed": meta.get("seed"),
                "success": success,
                "take": take.name,
                "recorded_rows": int(n_live),
                "commit": meta.get("commit"),
            }  # fmt: skip
        )
        numeric = dict(cols, timestamp=np.arange(n) / args.fps, frame_index=np.arange(n), episode_index=np.full(n, ep),
                       index=cursor + np.arange(n), task_index=np.full(n, ti))  # fmt: skip
        ep_stats.append({"episode_index": ep, "stats": {k: stats_of(v) for k, v in numeric.items()}})
        for k, v in cols.items():
            columns_all.setdefault(k, []).append(v)
        cursor += n
        print(
            f"{take.name}: {meta['task_id']} [{meta.get('policy')}] {n_live} rows @50Hz -> {n} frames @{args.fps}Hz, success={success}"
        )

    stats = {k: stats_of(np.concatenate(v)) for k, v in columns_all.items()}
    video_info = {"video.fps": float(args.fps), "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}  # fmt: skip
    eef = [f"{side}_{c}" for side in ("right_wrist", "left_wrist") for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    info = {
        "codebase_version": "v2.1", "robot_type": "unitree_g1_dex3", "total_episodes": len(episodes), "total_frames": cursor,
        "total_tasks": len(tasks), "total_videos": len(episodes), "total_chunks": 1, "chunks_size": 1000, "fps": args.fps,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.head": {"dtype": "video", "shape": [hw[0], hw[1], 3], "names": ["height", "width", "channel"], "video_info": video_info},
            "observation.state": {"dtype": "float32", "shape": [len(names)], "names": names},
            "observation.velocity": {"dtype": "float32", "shape": [len(names)], "names": names},
            "observation.root_pose": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
            "observation.root_velocity": {"dtype": "float32", "shape": [6], "names": ["vx", "vy", "vz", "wx", "wy", "wz"]},
            "observation.eef_pose": {"dtype": "float32", "shape": [14], "names": eef},
            "action": {"dtype": "float32", "shape": [len(names)], "names": names},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        },
    }  # fmt: skip
    meta_dir = args.out / "meta"
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2))
    (meta_dir / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": s}) + "\n" for s, i in tasks.items())
    )
    (meta_dir / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (meta_dir / "episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{len(episodes)} episodes, {cursor} frames @ {args.fps} fps, {len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
