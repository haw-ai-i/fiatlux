"""Chain bags (S09 walk -> S10 climb, SONIC-driven, ``record_climb.py --sonic_walk --teleop_layout``) -> the inputs of
the Psi-0 pack builder (``scripts/psi0/build_psi0_pack.py`` on the psi0 branch), with NO re-encoding: the token is the
one the decoder was actually fed on that row (the bag's ``sonic_token`` column), not one encoded from the motion.

Per kept run, written as the builder expects them:
  <encoded>/<stem>.npz        token (n, 64), state (n, 43: 29 body URDF order + Dex3 thumb->middle->index),
                              hand_target (n, 14, same hand order); plus, for analysis only (the builder ignores them):
                              phase (0 walk / 1 climb), cmd (steering vx, vy, wz), ladder_est (5), clip_step
  <takes>/<stem>/ego.mp4      the G1's own head camera, cut to the same n frames (the main camera: the builder
                              reads "ego.mp4" by name and stores it as observation.images.head)
  <takes>/<stem>/cam2.mp4     the D455 kit above the head, cut the same way (default; --camera2 none skips it), for the
                              two-camera builder (build_psi0_pack_2cam.py stores it as observation.images.d455)

Rows: the last row of a run that ended on its own (success / a termination) is the env's post-reset state (the
recorder writes it after the auto-reset), so a bag is cut where step_in_episode wraps. A run with any row nobody
labelled (sonic_phase -1) is refused: it was not driven by SONIC throughout.

Selection: --keep success (default): the task's own S10 gate fired (success_term), i.e. a complete chain.

    python chain_to_psi0.py --runs <dir>/chain_DATA_KIT --encoded <out>/encoded --takes <out>/takes [--camera2 none]

Packs built before 2026-12-13 put the D455 kit in ego.mp4 (observation.images.head) and the G1 head camera in cam2.mp4.
Models trained on them run with ``record_climb.py --psi0 ... --d455_kit --psi0_old_camera_order``; to build more data in
that old order, use this script as of commit 342b070.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np

BODY = [
    *(
        f"{s}_{j}_joint"
        for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(
        f"{s}_{j}_joint"
        for s in ("left", "right")
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
    ),
]  # fmt: skip  -- build_psi0_pack.BODY
HAND = [f"{s}_hand_{j}_joint" for s in ("left", "right") for j in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")]  # fmt: skip
VIDEO = {"d455": "d455.mp4", "ego": "ego.mp4"}
MAIN_CAMERA = "ego"  # the G1's own head camera is always the main one; the D455 kit is the second (--camera2)


def _frames(mp4: Path) -> int:
    return int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                               "stream=nb_read_frames", "-of", "csv=p=0", str(mp4)], check=True, capture_output=True, text=True).stdout.strip())  # fmt: skip


def _cut(vid: Path, cut: Path, n: int) -> int:
    """Re-encode the first n frames of vid into cut (near-lossless) and return the frame count that came out."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-frames:v", str(n), "-c:v", "libx264", "-crf", "10",
                    "-preset", "fast", "-pix_fmt", "yuv420p", str(cut)], check=True)  # fmt: skip
    return _frames(cut)


def convert(
    run: Path, encoded: Path, takes: Path, camera: str, keep: str, camera2: str | None = None
) -> tuple[str, str]:
    """-> (status, detail). status: kept / skipped / refused."""
    h5 = run / "run.h5"
    if not h5.exists():
        return "skipped", "no run.h5"
    log = run.parent / f"{run.name}.log"  # a run still going (another worker) is left alone: its videos are the last
    done_line = "wrote D455 video" if camera == "d455" else "wrote head-camera video"  # thing record_climb writes
    if not log.exists() or done_line not in log.read_text(errors="ignore"):
        return "skipped", "still running (or never finished)"
    if camera2 is not None:
        done2 = "wrote D455 video" if camera2 == "d455" else "wrote head-camera video"
        if done2 not in log.read_text(errors="ignore"):
            return "skipped", f"no finished {VIDEO[camera2]} (camera2)"
    try:
        f = h5py.File(h5, "r")
    except OSError as e:  # locked by a writer
        return "skipped", f"run.h5 not readable yet ({e.__class__.__name__})"
    with f:
        meta = json.loads(f.attrs["meta"])
        g = f["data"][sorted(f["data"].keys())[0]]
        if "sonic_token" not in g:
            return "refused", "no sonic_token column (recorded before token logging)"
        step = g["step_in_episode"][()]
        succ = g["success_term"][()].astype(bool)
        if keep == "success" and not succ.any():
            return "skipped", "not a complete chain"
        wrap = np.flatnonzero(np.diff(step) < 0)
        n = int(wrap[0]) + 1 if len(wrap) else len(step)  # drop the post-reset row (and anything after it)
        phase = g["sonic_phase"][:n]
        if (phase < 0).any():
            return "refused", f"{int((phase < 0).sum())} rows with no SONIC step"
        names = list(meta["joint_names"])
        missing = [j for j in BODY + HAND if j not in names]
        if missing:
            return "refused", f"joints missing from the bag: {missing[:3]}"
        bi, hi = [names.index(j) for j in BODY], [names.index(j) for j in HAND]
        q, qt = g["joint_pos"][:n], g["joint_pos_target"][:n]
        out = {
            "token": g["sonic_token"][:n].astype(np.float32),
            "state": np.concatenate([q[:, bi], q[:, hi]], 1).astype(np.float32),
            "hand_target": qt[:, hi].astype(np.float32),
            "phase": phase.astype(np.int8),
            "cmd": g["sonic_cmd"][:n].astype(np.float32),
            "ladder_est": g["sonic_ladder_est"][:n].astype(np.float32),
            "clip_step": g["sonic_clip_step"][:n].astype(np.int32),
        }
        n_rows = len(step)
    tok = out["token"]
    if not np.allclose(tok * 16, np.round(tok * 16), atol=1e-3) or np.abs(tok).max() > 0.625 + 1e-6:
        return "refused", "tokens off SONIC's FSQ grid"
    vid = run / VIDEO[camera]
    if not vid.exists():
        return "refused", f"no {vid.name}"
    nf = _frames(vid)
    if nf != n_rows:
        return "refused", f"{vid.name} has {nf} frames for {n_rows} rows"
    if camera2 is not None:
        vid2 = run / VIDEO[camera2]
        if not vid2.exists():
            return "refused", f"no {vid2.name} (camera2)"
        if (nf2 := _frames(vid2)) != n_rows:
            return "refused", f"{vid2.name} has {nf2} frames for {n_rows} rows (camera2)"
    stem = f"{run.parent.name.removeprefix('chain_')}_{run.name}"
    (takes / stem).mkdir(parents=True, exist_ok=True)
    # cut to exactly n frames: a stream copy ("-c copy") is not frame-exact (it gave n + 1), so re-encode, near-lossless
    # (the pack builder re-encodes it once more at 480x270 anyway), and count what came out
    if (nc := _cut(vid, takes / stem / "ego.mp4", n)) != n:
        return "refused", f"cut video has {nc} frames for {n} rows"
    if camera2 is not None and (nc2 := _cut(run / VIDEO[camera2], takes / stem / "cam2.mp4", n)) != n:
        return "refused", f"cut camera2 video has {nc2} frames for {n} rows"
    encoded.mkdir(parents=True, exist_ok=True)
    np.savez(encoded / f"{stem}.npz", **out)
    climb = int((out["phase"] == 1).sum())
    return (
        "kept",
        f"{stem}: {n} rows ({n - climb} walk + {climb} climb){' (post-reset row dropped)' if n < n_rows else ''}",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="chain output dirs (holding L*_s*/ run dirs)")
    ap.add_argument("--encoded", type=Path, required=True)
    ap.add_argument("--takes", type=Path, required=True)
    ap.add_argument(
        "--camera2",
        choices=["d455", "none"],
        default="d455",
        help="the second camera, cut to <takes>/<stem>/cam2.mp4 for the two-camera pack (default d455: the D455 kit, so "
        "the runs need d455.mp4, i.e. record_climb --d455_kit); none: the G1 head camera only",
    )
    ap.add_argument(
        "--keep", choices=["success", "all"], default="success", help="all: every SONIC-driven run (tests only)"
    )
    a = ap.parse_args()
    a.camera2 = None if a.camera2 == "none" else a.camera2
    tally: dict[str, int] = {}
    for root in a.runs:
        for run in sorted(p for p in root.glob("L*_s*") if p.is_dir()):
            status, detail = convert(run, a.encoded, a.takes, MAIN_CAMERA, a.keep, a.camera2)  # None: one camera
            tally[status] = tally.get(status, 0) + 1
            if status != "skipped":
                print(f"[{status:7s}] {run.parent.name}/{run.name}: {detail}", flush=True)
    print(
        f"[DONE   ] {tally}; encoded -> {a.encoded}, videos ({MAIN_CAMERA}{' + ' + a.camera2 if a.camera2 else ''}) -> {a.takes}",
        flush=True,
    )
    if os.environ.get("CHAIN_TO_PSI0_STRICT") == "1" and tally.get("refused"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
