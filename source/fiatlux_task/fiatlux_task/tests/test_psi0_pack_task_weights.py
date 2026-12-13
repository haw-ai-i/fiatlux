"""Unit tests for ``scripts/psi0/pack_task_weights.py`` (equal-contribution task weights)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULE = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "..", "scripts", "psi0", "pack_task_weights.py"))


def _load():
    spec = importlib.util.spec_from_file_location("_pack_task_weights_under_test", _MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ptw = _load()


def _pack(tmp_path, tasks, episodes):
    """tasks: {index: instruction}; episodes: list of (task_index, length)."""
    meta = tmp_path / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in sorted(tasks.items()))
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": e, "tasks": [ti], "length": n}) + "\n" for e, (ti, n) in enumerate(episodes)
        )
    )
    return tmp_path


def test_frames_are_summed_per_task(tmp_path):
    p = _pack(tmp_path, {0: "alpha", 1: "beta"}, [(0, 100), (0, 50), (1, 30)])
    tasks, frames = ptw.read_pack(p)
    assert tasks == {0: "alpha", 1: "beta"}
    assert frames == {0: 150, 1: 30}


def test_weights_are_inverse_frequency_anchored_at_the_smallest_task(tmp_path):
    p = _pack(tmp_path, {0: "long one", 1: "short one"}, [(0, 900), (1, 100)])
    tasks, frames = ptw.read_pack(p)
    w = ptw.weights_for(tasks, frames)
    assert w[1] == pytest.approx(1.0)
    assert w[0] == pytest.approx(100 / 900)


def test_equal_weights_equalise_expected_frames(tmp_path):
    """weight x frames must be the same for every task -- that is the whole point."""
    p = _pack(tmp_path, {0: "a", 1: "b", 2: "c"}, [(0, 2000), (1, 500), (2, 125)])
    tasks, frames = ptw.read_pack(p)
    w = ptw.weights_for(tasks, frames)
    contributions = {ti: w[ti] * frames[ti] for ti in tasks}
    assert len(set(round(v, 6) for v in contributions.values())) == 1


def test_a_task_with_no_frames_is_fatal(tmp_path):
    p = _pack(tmp_path, {0: "alpha", 1: "orphan"}, [(0, 10)])
    with pytest.raises(SystemExit, match="orphan"):
        ptw.read_pack(p)


def test_one_instruction_contained_in_another_is_refused(tmp_path):
    """frame_task_weights takes the MAX over matching substrings, so this would mis-weight."""
    tasks = {0: "carry the light bulb", 1: "carry the light bulb to the ladder"}
    with pytest.raises(SystemExit, match="contained in"):
        ptw.check_unambiguous(tasks)


def test_containment_check_ignores_case(tmp_path):
    with pytest.raises(SystemExit):
        ptw.check_unambiguous({0: "Pick It Up", 1: "walk over and pick it up now"})


def test_the_real_eight_instructions_are_unambiguous():
    """The shipped sentences must stay usable as weight keys; S05/S09 share a 6-word prefix."""
    ptw.check_unambiguous(
        {
            0: "walk to the ladder, pick it up, carry it to the light fixture and stand it up under the fixture",
            1: "grasp the light bulb in the ceiling fixture and pull it out",
            2: "carry the light bulb to the yellow crate",
            3: "put the light bulb into the yellow crate and let go of it",
            4: "walk to the light bulb on the table",
            5: "pick up the light bulb from the table",
            6: "carry the light bulb to the ladder",
            7: "insert the light bulb into the ceiling fixture",
        }
    )
