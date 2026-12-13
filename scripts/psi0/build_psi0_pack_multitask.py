# ruff: noqa: E501  -- runs in the Psi0 venv; mirrors build_psi0_pack.py's column tables
"""Write a MULTI-TASK Psi-0 SONIC LeRobot v2.1 pack: one pack, many tasks, one instruction each.

``build_psi0_pack.py`` writes a single-task pack -- one ``--task`` string, ``task_index`` 0 on
every row, ``total_tasks: 1``. That is right for the S06 fine-tune and wrong for training one
instruction-conditioned policy over several subtasks, where the instruction is the only thing
telling the model which job it is doing. This variant keeps that script untouched and reuses
its schema helpers, so the two packs differ only where they must:

* episodes are read per task from ``<encoded-root>/<TASK_ID>/*.npz`` and
  ``<takes-root>/<TASK_ID>/<take>/ego.mp4``
* each episode carries its own ``task_index`` and ``task_description``
* ``meta/tasks.jsonl`` lists every task, and ``info.json`` reports the real ``total_tasks``

The instructions come from ``--tasks-json``, a ``{task_id: instruction}`` map, rather than being
hardcoded here: ``fiatlux_task.psi0.instruction_for_task`` already owns the canonical sentence
for all twelve subtasks, and it lives in the fiatlux venv while this script runs in the Psi0
one. The prep script dumps it across the venv boundary, so there is one source of truth and the
sentence a take trains on is the sentence the policy is served at eval.

Normalization statistics are pooled over ALL episodes, exactly as the single-task builder pools
over its one task: the checkpoint's own bounds, widened only where the demos leave them.

    .venv-psi/bin/python build_psi0_pack_multitask.py \
        --encoded-root ~/psi0_ft/encoded --takes-root ~/psi0_ft/raw \
        --out ~/psi0_ft/packs/all8_teleop --tasks-json ~/psi0_ft/tasks.json \
        --ckpt-run-dir ~/tools/psi0_checkpoints/psi0/sonic-checkpoints/multi-task.psi-dream.2609092156
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_tasks(path: Path) -> dict[str, str]:
    """``{task_id: instruction}``, order-stable. Task indices follow sorted task id."""
    tasks = json.loads(Path(path).read_text())
    if not isinstance(tasks, dict) or not tasks:
        raise SystemExit(f"{path}: expected a non-empty {{task_id: instruction}} object")
    for tid, instr in tasks.items():
        if not isinstance(instr, str) or not instr.strip():
            raise SystemExit(f"{path}: task {tid!r} has no instruction string")
    return {tid: tasks[tid] for tid in sorted(tasks)}


def plan_episodes(encoded_root: Path, takes_root: Path, tasks: dict[str, str]) -> list[dict]:
    """One entry per episode, in a deterministic order: by task id, then by take name.

    Raises rather than quietly skipping. A task listed with no encoded takes, or a take whose
    ego video is missing, silently shrinks the pack -- and a multi-task pack that lost a task
    trains a policy that has never seen that instruction while still looking complete.
    """
    plan: list[dict] = []
    for task_index, (task_id, instruction) in enumerate(tasks.items()):
        enc_dir = Path(encoded_root) / task_id
        npzs = sorted(enc_dir.glob("*.npz"))
        if not npzs:
            raise SystemExit(f"no encoded takes for {task_id} under {enc_dir}")
        for npz in npzs:
            video = Path(takes_root) / task_id / npz.stem / "ego.mp4"
            if not video.is_file():
                raise SystemExit(f"{task_id}/{npz.stem}: missing {video}")
            plan.append(
                {
                    "task_id": task_id,
                    "task_index": task_index,
                    "instruction": instruction,
                    "npz": npz,
                    "video": video,
                }
            )
    return plan


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_psi0_pack as bp  # schema, column tables and ffmpeg helpers: one source of truth
    import numpy as np
    from datasets import Dataset, Features, Sequence, Value

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoded-root", type=Path, required=True, help="<root>/<TASK_ID>/*.npz")
    ap.add_argument("--takes-root", type=Path, required=True, help="<root>/<TASK_ID>/<take>/ego.mp4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt-run-dir", type=Path, required=True)
    ap.add_argument("--tasks-json", type=Path, required=True, help='{"FIATLUX-S06-...-v0": "put the ...", ...}')
    args = ap.parse_args()

    tasks = load_tasks(args.tasks_json)
    plan = plan_episodes(args.encoded_root, args.takes_root, tasks)
    print(f"{len(plan)} episodes over {len(tasks)} tasks")

    import shutil

    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "meta").mkdir(parents=True)
    features = Features(
        {
            "observation.state": Sequence(Value("float32")),
            "action": Sequence(Value("float32")),
            "action.body_token": Sequence(Value("float32")),
            "timestamp": Value("float32"),
            "frame_index": Value("int64"),
            "episode_index": Value("int64"),
            "index": Value("int64"),
            "task_index": Value("int64"),
            "task_description": Value("string"),
            "next.done": Value("bool"),
        }
    )
    all_state, all_action, all_token, episodes, ep_stats, provenance = [], [], [], [], [], []
    cursor = 0
    for ep, item in enumerate(plan):
        d = np.load(item["npz"])
        frames = bp.read_frames(item["video"])
        n_src = len(d["token"])
        assert len(frames) == n_src, f"{item['task_id']}/{item['npz'].stem}: {len(frames)} frames vs {n_src} steps"
        src = bp.source_steps(n_src)
        state = d["state"][src, : bp.STATE_DIM]
        action = np.zeros((len(src), bp.ACTION_DIM), np.float32)
        action[:, : bp.HAND_DIM] = d["hand_target"][src]
        action[:, bp.HAND_DIM : 28] = d["state"][src, 15:29]  # executed arm pose; unused by the SONIC recipe
        token = d["token"][src]
        n = len(src)
        ti, instr = item["task_index"], item["instruction"]
        rows = [
            {
                "observation.state": state[i].tolist(),
                "action": action[i].tolist(),
                "action.body_token": token[i].tolist(),
                "timestamp": i / bp.FPS,
                "frame_index": i,
                "episode_index": ep,
                "index": cursor + i,
                "task_index": ti,
                "task_description": instr,
                "next.done": i == n - 1,
            }
            for i in range(n)
        ]
        pq = args.out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        pq.parent.mkdir(parents=True, exist_ok=True)
        Dataset.from_list(rows, features=features).to_parquet(str(pq))
        bp.write_video(
            frames[src], args.out / "videos" / "chunk-000" / "observation.images.head" / f"episode_{ep:06d}.mp4"
        )
        episodes.append(
            {
                "episode_index": ep,
                "tasks": [ti],
                "length": n,
                "task_description": instr,
                "source_take": f"{item['task_id']}/{item['npz'].stem}",
            }
        )
        numeric = {
            "observation.state": state, "action": action, "action.body_token": token,
            "timestamp": np.arange(n) / bp.FPS, "frame_index": np.arange(n), "episode_index": np.full(n, ep),
            "index": cursor + np.arange(n), "task_index": np.full(n, ti),
        }  # fmt: skip
        ep_stats.append({"episode_index": ep, "stats": {k: bp.stats_of(v) for k, v in numeric.items()}})
        all_state.append(state)
        all_action.append(action)
        all_token.append(token)
        provenance.append(f"{item['task_id']}/{item['npz'].stem}: {n_src} steps @50Hz -> {n} frames @30Hz")
        cursor += n

    state, action, token = (np.concatenate(x) for x in (all_state, all_action, all_token))
    stats = {
        "observation.state": bp.stats_of(state), "action": bp.stats_of(action), "action.body_token": bp.stats_of(token),
        "timestamp": bp.stats_of(np.concatenate([np.arange(e["length"]) / bp.FPS for e in episodes])),
    }  # fmt: skip
    bounds = bp.checkpoint_bounds(args.ckpt_run_dir)
    psi0 = json.loads(json.dumps(stats))
    report = {}

    def widen(key, lo, hi, data):
        new_lo, new_hi = np.minimum(lo, data.min(0)), np.maximum(hi, data.max(0))
        report[key] = {
            "dims_widened": int(((new_lo < lo) | (new_hi > hi)).sum()),
            "frac_values_outside_ckpt_bounds": float(((data < lo) | (data > hi)).mean()),
        }
        return new_lo, new_hi

    lo, hi = widen("action.body_token", bounds["token_min"], bounds["token_max"], token)
    psi0["action.body_token"]["min"], psi0["action.body_token"]["max"] = lo.tolist(), hi.tolist()
    lo, hi = widen("action[:14]", bounds["hand_min"], bounds["hand_max"], action[:, : bp.HAND_DIM])
    psi0["action"]["min"][: bp.HAND_DIM], psi0["action"]["max"][: bp.HAND_DIM] = lo.tolist(), hi.tolist()
    lo, hi = widen("observation.state", bounds["state_min"][: bp.STATE_DIM], bounds["state_max"][: bp.STATE_DIM], state)
    psi0["observation.state"]["min"] = lo.tolist() + bounds["state_min"][bp.STATE_DIM :].tolist()
    psi0["observation.state"]["max"] = hi.tolist() + bounds["state_max"][bp.STATE_DIM :].tolist()

    meta = args.out / "meta"
    video_info = {"video.fps": float(bp.FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}  # fmt: skip
    info = {
        "codebase_version": "v2.1", "robot_type": "g1", "total_episodes": len(episodes), "total_frames": cursor,
        "total_tasks": len(tasks), "total_videos": len(episodes), "total_chunks": 1, "chunks_size": 1000, "fps": bp.FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "joint_order": "unifolm_sonic_lerobot order; neck (state 43:45, action 78:80) padded by the SONIC repack",
        "features": {
            "observation.images.head": {"dtype": "video", "shape": [bp.H, bp.W, 3], "names": ["height", "width", "channel"], "video_info": video_info},
            "observation.state": {"dtype": "float32", "shape": [bp.STATE_DIM], "names": bp.BODY + bp.HAND},
            "action": {"dtype": "float32", "shape": [bp.ACTION_DIM], "names": bp.ACTION_NAMES},
            "action.body_token": {"dtype": "float32", "shape": [bp.TOKEN_DIM], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "task_description": {"dtype": "string", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        },
    }  # fmt: skip
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": instr}) + "\n" for i, instr in enumerate(tasks.values()))
    )
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (meta / "stats.json").write_text(json.dumps(stats, indent=2))
    (meta / "stats_psi0.json").write_text(json.dumps(psi0, indent=2))
    modality = {
        "state": {"joint_positions": {"original_key": "observation.state", "start": 0, "end": bp.STATE_DIM, "absolute": True}},
        "action": {
            "hand_joints": {"original_key": "action", "start": 0, "end": 14, "absolute": True},
            "arm_joints": {"original_key": "action", "start": 14, "end": 28, "absolute": True},
            "body_token": {"original_key": "action.body_token", "start": 0, "end": 64, "absolute": True},
        },
        "video": {"head": {"original_key": "observation.images.head"}},
        "annotation": {"human_instruction": {"original_key": "task_description"}},
    }  # fmt: skip
    (meta / "modality.json").write_text(json.dumps(modality, indent=2))
    (meta / "bounds_report.json").write_text(json.dumps(report, indent=2))
    (meta / "task_counts.json").write_text(
        json.dumps({tid: sum(1 for p in plan if p["task_id"] == tid) for tid in tasks}, indent=2)
    )
    print("\n".join(provenance))
    print(f"{len(episodes)} episodes over {len(tasks)} tasks, {cursor} frames @ {bp.FPS} fps -> {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
