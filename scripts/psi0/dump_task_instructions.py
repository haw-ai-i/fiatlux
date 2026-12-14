"""Dump ``{task_id: instruction}`` for a multi-task pack, from the benchmark's own table.

The sentence a take is TRAINED on has to be the sentence the policy is SERVED at eval, or the
instruction is a silent distribution shift. ``fiatlux_task.psi0.TASK_INSTRUCTIONS`` is where
that sentence lives, so this reads it rather than keeping a second copy next to the trainer.

It reads the literal with ``ast`` instead of importing the module. ``psi0.py`` does
``from .groot import ...``, so importing it needs the whole ``fiatlux_task`` package, whose
``__init__`` pulls in Isaac Lab -- unavailable in the Psi0 training venv and on the cluster.
Parsing executes nothing and needs nothing installed.

Teleop task ids map to their base id (``-Teleop-v0`` -> ``-v0``), the same way
``instruction_for_task`` folds ``-Training-v0``: a pack built from teleop takes must carry the
sentence the *benchmark* task is evaluated with.

    python dump_task_instructions.py --repo /path/to/fiatlux \
        --tasks FIATLUX-S06-DisposeBulb-Teleop-v0 FIATLUX-S08-GrabNewBulb-Teleop-v0 \
        --out ~/psi0_ft/tasks.json
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

PSI0_REL = Path("source/fiatlux_task/fiatlux_task/psi0.py")


def base_task_id(task_id: str) -> str:
    """``FIATLUX-S06-DisposeBulb-Teleop-v0`` -> ``FIATLUX-S06-DisposeBulb-v0``."""
    return task_id.replace("-Teleop-v0", "-v0").replace("-Training-v0", "-v0")


def read_instructions(psi0_py: Path) -> dict[str, str]:
    """``TASK_INSTRUCTIONS`` as a plain dict, skipping entries that are not string literals.

    ``FIATLUX-Replace-v0`` maps to the ``DEFAULT_INSTRUCTION`` *name*, not a literal; it is
    skipped rather than guessed, and asking for it is an error the caller sees.
    """
    tree = ast.parse(Path(psi0_py).read_text())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "TASK_INSTRUCTIONS" for t in node.targets):
            continue
        out: dict[str, str] = {}
        for key, value in zip(node.value.keys, node.value.values):
            try:
                k, v = ast.literal_eval(key), ast.literal_eval(value)
            except ValueError:
                continue  # a name reference (DEFAULT_INSTRUCTION), not a sentence
            if isinstance(k, str) and isinstance(v, str):
                out[k] = v
        return out
    raise SystemExit(f"{psi0_py}: no TASK_INSTRUCTIONS assignment found")


def instructions_for(psi0_py: Path, tasks: list[str]) -> dict[str, str]:
    table = read_instructions(psi0_py)
    missing = [t for t in tasks if base_task_id(t) not in table]
    if missing:
        raise SystemExit(f"no instruction in TASK_INSTRUCTIONS for: {', '.join(missing)}")
    return {t: table[base_task_id(t)] for t in tasks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="the fiatlux checkout")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    psi0_py = args.repo / PSI0_REL
    if not psi0_py.is_file():
        raise SystemExit(f"not found: {psi0_py}")
    mapping = instructions_for(psi0_py, args.tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(mapping, indent=2) + "\n")
    for task, instruction in mapping.items():
        print(f"{task}\n    {instruction}")
    print(f"\n{len(mapping)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
