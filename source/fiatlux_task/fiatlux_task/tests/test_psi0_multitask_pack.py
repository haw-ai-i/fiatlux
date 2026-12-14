"""Unit tests for the multi-task Psi-0 pack planner (``scripts/psi0/build_psi0_pack_multitask.py``).

Only the planning half is covered here, and deliberately: writing a pack needs the Psi0 venv
(``datasets``/``pyarrow``) and ffmpeg, while the part that decides *which episode gets which
instruction* is pure path logic -- and it is the part that can silently produce a pack whose
tasks are mislabelled. The script keeps its heavy imports inside ``main()`` so this import is
cheap; it is loaded by path because ``scripts/`` is not a package.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULE = os.path.normpath(
    os.path.join(_HERE, "..", "..", "..", "..", "scripts", "psi0", "build_psi0_pack_multitask.py")
)


def _load():
    spec = importlib.util.spec_from_file_location("_psi0_multitask_under_test", _MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mt = _load()

T6 = "FIATLUX-S06-DisposeBulb-Teleop-v0"
T8 = "FIATLUX-S08-GrabNewBulb-Teleop-v0"


def _tasks_json(tmp_path, mapping):
    p = tmp_path / "tasks.json"
    p.write_text(json.dumps(mapping))
    return p


def _stage(tmp_path, task, takes):
    """Create <enc>/<task>/<take>.npz and <raw>/<task>/<take>/ego.mp4 for each take."""
    enc, raw = tmp_path / "encoded", tmp_path / "raw"
    (enc / task).mkdir(parents=True, exist_ok=True)
    for t in takes:
        (enc / task / f"{t}.npz").write_bytes(b"")
        (raw / task / t).mkdir(parents=True, exist_ok=True)
        (raw / task / t / "ego.mp4").write_bytes(b"")
    return enc, raw


# -- load_tasks --------------------------------------------------------------


def test_load_tasks_sorts_by_task_id_so_indices_are_stable(tmp_path):
    p = _tasks_json(tmp_path, {T8: "pick up the light bulb", T6: "put the light bulb in the crate"})
    assert list(mt.load_tasks(p)) == [T6, T8]  # S06 before S08 regardless of file order


def test_load_tasks_rejects_an_empty_map(tmp_path):
    with pytest.raises(SystemExit):
        mt.load_tasks(_tasks_json(tmp_path, {}))


def test_load_tasks_rejects_a_blank_instruction(tmp_path):
    with pytest.raises(SystemExit):
        mt.load_tasks(_tasks_json(tmp_path, {T6: "   "}))


# -- plan_episodes -----------------------------------------------------------


def test_every_episode_carries_its_own_task_index_and_instruction(tmp_path):
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T6: "dispose", T8: "grab"}))
    enc, raw = _stage(tmp_path, T6, ["a", "b"])
    _stage(tmp_path, T8, ["c"])
    plan = mt.plan_episodes(enc, raw, tasks)
    assert [(p["task_id"], p["task_index"], p["instruction"]) for p in plan] == [
        (T6, 0, "dispose"),
        (T6, 0, "dispose"),
        (T8, 1, "grab"),
    ]


def test_order_is_deterministic_task_then_take(tmp_path):
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T6: "dispose", T8: "grab"}))
    enc, raw = _stage(tmp_path, T6, ["z", "a", "m"])
    _stage(tmp_path, T8, ["b"])
    plan = mt.plan_episodes(enc, raw, tasks)
    assert [p["npz"].stem for p in plan] == ["a", "m", "z", "b"]


def test_a_task_with_no_encoded_takes_is_fatal(tmp_path):
    """A silently dropped task trains a policy blind to that instruction while looking complete."""
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T6: "dispose", T8: "grab"}))
    enc, raw = _stage(tmp_path, T6, ["a"])
    (enc / T8).mkdir(parents=True, exist_ok=True)  # present but empty
    with pytest.raises(SystemExit, match=T8):
        mt.plan_episodes(enc, raw, tasks)


def test_a_missing_task_directory_is_fatal(tmp_path):
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T6: "dispose", T8: "grab"}))
    enc, raw = _stage(tmp_path, T6, ["a"])
    with pytest.raises(SystemExit, match=T8):
        mt.plan_episodes(enc, raw, tasks)


def test_a_take_without_its_ego_video_is_fatal(tmp_path):
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T6: "dispose"}))
    enc, raw = _stage(tmp_path, T6, ["a", "b"])
    os.remove(raw / T6 / "b" / "ego.mp4")
    with pytest.raises(SystemExit, match="ego.mp4"):
        mt.plan_episodes(enc, raw, tasks)


def test_task_indices_match_the_tasks_jsonl_row_order(tmp_path):
    """info.json's tasks.jsonl is written in dict order; episode task_index must agree with it."""
    tasks = mt.load_tasks(_tasks_json(tmp_path, {T8: "grab", T6: "dispose"}))
    enc, raw = _stage(tmp_path, T6, ["a"])
    _stage(tmp_path, T8, ["b"])
    plan = mt.plan_episodes(enc, raw, tasks)
    by_index = {i: instr for i, instr in enumerate(tasks.values())}
    for p in plan:
        assert by_index[p["task_index"]] == p["instruction"]
