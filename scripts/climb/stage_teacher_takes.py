"""Stage teacher-rollout takes in the published teleop layout, with the same per-take files.

Published layout (``assets/hf_cards/fiatlux-teleoperation.md``):

    <root>/<task_id>/dex3/hdf5/<input>/{success,fail}/<YYYY-MM-DD>_<HHMMSS>_ep<nn>_score<x.xx>/
        run.h5  meta.json  score_report.txt  ego.mp4  ego_poster.png  video.mp4  video_poster.png

For each take this copies ``run.h5``, ``meta.json``, ``ego.mp4`` and ``ego_poster.png``, scores the bag
with the benchmark's own scorer (``scripts/score.py``, through the teleop recorder's ``_embed_score``,
which also writes the result into ``meta.json["score"]``) and writes ``score_report.txt`` with the
teleop recorder's ``_write_score_report``, so the verdict file is the one a teleop take carries. The
folder's date/time is the take's ``meta.created``; its score is the scorer's ``mean_score``; a take
whose gate fired goes under ``success/``, any other under ``fail/``. ``video.mp4`` is rendered
afterwards from the bag in the simulator.

    python stage_teacher_takes.py --root <staging root> --input teacher --takes <take dir> [...]
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source" / "fiatlux_task"))


def _teleop_functions():
    """``_embed_score`` and ``_write_score_report`` exactly as the teleop recorder defines them, taken from
    its source: importing ``fiatlux_teleop.teleop_recording`` would start Isaac Sim, which scoring a bag
    does not need. ``_embed_score`` finds ``scripts/score.py`` relative to that module's file."""
    import ast
    import os

    import numpy as np

    path = REPO / "source" / "fiatlux_teleop" / "fiatlux_teleop" / "teleop_recording.py"
    tree = ast.parse(path.read_text())
    keep = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_embed_score", "_write_score_report")
    ]
    ns = {"__file__": str(path), "json": json, "os": os, "np": np, "Path": Path}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    return ns["_embed_score"], ns["_write_score_report"]


_embed_score, _write_score_report = _teleop_functions()

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--input", default="teacher", help="the <input> level of the tree (teleop takes: vr / keyboard)")
ap.add_argument("--takes", type=Path, nargs="+", required=True)
a = ap.parse_args()

for take in a.takes:
    meta = json.loads((take / "meta.json").read_text())
    stamp = datetime.fromisoformat(meta["created"]).strftime("%Y-%m-%d_%H%M%S")
    tmp = a.root / ".staging" / take.name
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name in ("run.h5", "meta.json", "ego.mp4", "ego_poster.png"):
        shutil.copy2(take / name, tmp / name)
    result = _embed_score(tmp) or {}
    gate_s = float(meta.get("gate_sustain_seconds") or 0.0)
    _write_score_report(tmp, {"score": result}, gate_s)
    score = float(result.get("mean_score") or 0.0)
    verdict = "success" if (result.get("success_rate") or 0.0) > 0 else "fail"
    dst = a.root / meta["task_id"] / "dex3" / "hdf5" / a.input / verdict / f"{stamp}_ep00_score{score:.2f}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(dst)
    print(f"{take.name} -> {dst.relative_to(a.root)}  (score {score:.2f}, success_rate {result.get('success_rate')})")
shutil.rmtree(a.root / ".staging", ignore_errors=True)
