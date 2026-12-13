"""Chain bags -> TWO subtasks for a multi-task Psi-0 pack: each complete chain is cut into its S09 part and its S10 part,
so one model learns both, told apart by the subtask's own instruction (the benchmark serves each subtask its own sentence).

Per kept chain (``chain_to_psi0.convert``: complete chains only, the decoder's own tokens, the camera video cut frame-exact):
  S09  rows [0, s09_pass): the walk from S09's start until S09's own arrival gate has held its 0.5 s -- the row its env
       would end the episode on (``meta.walk_then_climb.s09_gate.first_pass_row``)
  S10  rows [climb_start, end): the climb, from the first row the decoder got a climb token (``phase == 1``, the hand-over)
  dropped: the squaring-up and standing between S09's pass and the climb's start. In the chain the climb started when a
       scripted rule fired (squared within 5 deg / 6 cm, still 25 steps, or a timeout) that a single frame cannot see,
       so those rows taught "stand" on the same view that later taught "start"; S10 from its own spawn starts climbing.

Written as ``scripts/psi0/build_psi0_pack_multitask.py`` (psi0 branch) reads them:
  <encoded-root>/<TASK_ID>/<stem>.npz           token, state, hand_target (+ phase, cmd, ladder_est, clip_step)
  <takes-root>/<TASK_ID>/<stem>/ego.mp4         the same rows of the G1 head camera video

    python chain_split_psi0.py --runs <chain dirs> --encoded-root <out>/encoded --takes-root <out>/takes

Packs built before 2026-12-13 put the D455 kit in ego.mp4 (observation.images.head) and the G1 head camera in cam2.mp4.
Models trained on them run with ``record_climb.py --psi0 ... --d455_kit --psi0_old_camera_order``; to build more data in
that old order, use this script as of commit 342b070.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain_to_psi0 import _frames, convert  # noqa: E402

S09, S10 = "FIATLUX-S09-CarryBulbToLadder-v0", "FIATLUX-S10-ClimbWithBulb-v0"


def _cut(src: Path, dst: Path, a: int, b: int) -> int:
    """Rows [a, b) of ``src`` -> ``dst``. ffmpeg's trim and select filters both lost the cut's LAST frame (803 of 804),
    so decode to raw frames and re-encode exactly the ones wanted, at the source's own rate."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    w, h, rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
                                 "-of", "csv=p=0", str(src)], check=True, capture_output=True, text=True).stdout.strip().split(",")  # fmt: skip
    size = int(w) * int(h) * 3
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )  # killed once b frames are read: broken-pipe noise
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", rate, "-i", "-",
                            "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)  # fmt: skip
    for i in range(b):
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        if i >= a:
            enc.stdin.write(buf)
    dec.stdout.close()
    dec.kill()
    dec.wait()
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"encoding {dst} failed")
    return _frames(dst)


def split(run: Path, enc_root: Path, takes_root: Path, camera: str, tmp: Path) -> tuple[str, str]:
    status, detail = convert(run, tmp / "enc", tmp / "takes", camera, "success")
    if status != "kept":
        return status, detail
    stem = detail.split(":")[0]
    d = dict(np.load(tmp / "enc" / f"{stem}.npz"))
    vid = tmp / "takes" / stem / "ego.mp4"
    n = len(d["token"])
    import h5py

    with h5py.File(run / "run.h5", "r") as f:  # the bag's own meta (record_climb writes walk_then_climb into it)
        meta = json.loads(f.attrs["meta"])
    s09 = ((meta.get("walk_then_climb") or {}).get("s09_gate") or {}).get("first_pass_row")
    climb = np.flatnonzero(d["phase"] == 1)
    if not s09 or not len(climb):
        return "refused", f"{stem}: no S09 pass row ({s09}) or no climb rows"
    c0 = int(climb[0])
    if not 0 < s09 <= c0 < n:
        return "refused", f"{stem}: rows out of order (S09 pass {s09}, climb start {c0}, {n} rows)"
    out = []
    for task, a, b in ((S09, 0, int(s09)), (S10, c0, n)):
        (enc_root / task).mkdir(parents=True, exist_ok=True)
        np.savez(enc_root / task / f"{stem}.npz", **{k: v[a:b] for k, v in d.items()})
        nf = _cut(vid, takes_root / task / stem / "ego.mp4", a, b)
        if nf != b - a:
            import shutil

            for t_ in (S09, S10):  # no half chains in the pack: drop whatever this chain already wrote
                (enc_root / t_ / f"{stem}.npz").unlink(missing_ok=True)
                shutil.rmtree(takes_root / t_ / stem, ignore_errors=True)
            return "refused", f"{stem} {task}: cut video has {nf} frames for {b - a} rows"
        out.append(f"{task.split('-')[1]} {b - a}")
    return "kept", f"{stem}: {', '.join(out)} rows; dropped {c0 - s09} between S09's pass and the climb"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--encoded-root", type=Path, required=True)
    ap.add_argument("--takes-root", type=Path, required=True)
    a = ap.parse_args()
    tally: dict[str, int] = {}
    a.encoded_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.encoded_root.parent) as t:  # whole-chain intermediates, beside the output
        for root in a.runs:
            for run in sorted(p for p in root.glob("L*_s*") if p.is_dir()):
                status, detail = split(run, a.encoded_root, a.takes_root, "ego", Path(t))
                tally[status] = tally.get(status, 0) + 1
                if status != "skipped":
                    print(f"[{status:7s}] {run.parent.name}/{run.name}: {detail}", flush=True)
    print(f"[DONE   ] {tally}; -> {a.encoded_root}/<task>, {a.takes_root}/<task>", flush=True)


if __name__ == "__main__":
    main()
