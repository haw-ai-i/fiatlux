"""Emit ``--data.task_sample_weights`` entries that make every task contribute equally.

Ten takes per task is balanced by EPISODE and badly unbalanced by FRAME: the measured VR takes
run 91 s on S01-MoveLadder against 5.6 s on S06-DisposeBulb, so a pooled pack is ~57% one task
and 3.5% another, and the gradient follows the frames. Psi-0 samples training frames through a
``WeightedRandomSampler`` built from ``data.task_sample_weights`` (``<instruction substring>=
<weight>``), so the fix is to sample the long task less often rather than to throw its
demonstrations away.

Weights are read off the BUILT pack -- ``meta/tasks.jsonl`` for the instructions and
``meta/episodes.jsonl`` for each episode's real length -- not from an estimate, so they stay
correct when a take is added, re-recorded or dropped.

The matched substring is the whole instruction. A short fragment is what silently mis-weights a
pack: ``carry the light bulb to the`` is a prefix of BOTH S05 (yellow crate) and S09 (ladder),
and ``frame_task_weights`` takes the max over matching rules, so one task would quietly inherit
the other's weight. This refuses to emit anything if one instruction contains another.

    python pack_task_weights.py --pack ~/psi0_ft/packs/all8_teleop
    python pack_task_weights.py --pack ... --format args   # one shell-quoted arg per line
"""

from __future__ import annotations

import argparse
import json
import shlex
from collections import defaultdict
from pathlib import Path


def read_pack(pack: Path) -> tuple[dict[int, str], dict[int, int]]:
    """``({task_index: instruction}, {task_index: frames})`` from a built pack's meta."""
    meta = Path(pack) / "meta"
    tasks: dict[int, str] = {}
    for line in (meta / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tasks[int(row["task_index"])] = row["task"]
    if not tasks:
        raise SystemExit(f"{meta / 'tasks.jsonl'}: no tasks")
    frames: dict[int, int] = defaultdict(int)
    for line in (meta / "episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for ti in row["tasks"]:
            frames[int(ti)] += int(row["length"])
    missing = [tasks[t] for t in tasks if frames.get(t, 0) == 0]
    if missing:
        raise SystemExit(f"tasks with no frames in episodes.jsonl: {missing}")
    return tasks, dict(frames)


def check_unambiguous(tasks: dict[int, str]) -> None:
    """Refuse to emit if one instruction is a substring of another.

    ``frame_task_weights`` lowercases the task text and takes the MAX weight over every rule
    whose substring occurs in it, so a contained instruction would hand its weight to the
    containing task as well -- silently, and in the direction that un-balances the pack.
    """
    low = {ti: t.lower() for ti, t in tasks.items()}
    for a, ta in low.items():
        for b, tb in low.items():
            if a != b and ta in tb:
                raise SystemExit(
                    f"instruction {tasks[a]!r} is contained in {tasks[b]!r}; a substring rule cannot tell them "
                    "apart. Give them distinguishable instructions before weighting."
                )


def weights_for(tasks: dict[int, str], frames: dict[int, int]) -> dict[int, float]:
    """Inverse-frequency weights, normalised so the SMALLEST task is 1.0.

    Only ratios matter to the sampler; anchoring at 1.0 keeps every weight in (0, 1] and makes
    the printed table read as "how much is each task held back relative to the rarest one".
    """
    smallest = min(frames.values())
    return {ti: smallest / frames[ti] for ti in tasks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--format", choices=["table", "args"], default="table")
    args = ap.parse_args()

    tasks, frames = read_pack(args.pack)
    check_unambiguous(tasks)
    w = weights_for(tasks, frames)
    total = sum(frames.values())

    if args.format == "args":
        for ti in sorted(tasks):
            print(shlex.quote(f"{tasks[ti].lower()}={w[ti]:.6f}"))
        return

    print(f"{'frames':>9}{'share':>8}{'weight':>9}  instruction")
    for ti in sorted(tasks, key=lambda t: -frames[t]):
        print(f"{frames[ti]:>9}{100 * frames[ti] / total:>7.1f}%{w[ti]:>9.3f}  {tasks[ti]}")
    print(f"{total:>9}  over {len(tasks)} tasks")


if __name__ == "__main__":
    main()
