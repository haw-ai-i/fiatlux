"""TWO-SOURCE Psi-0 data (no chains): S09 walks from VR teleop + S10 climbs from the climb expert -> the inputs of the
Psi-0 pack builder (``scripts/psi0/build_psi0_pack.py`` / ``build_psi0_pack_2cam.py`` on the psi0 branch), in the same
layout ``chain_to_psi0.py`` writes, so the same builder and the same training recipe apply.

Sources (each kept only if it passed its own subtask gate):
  walk, VR take       ``--walk_takes`` list of run.h5 (the 2026-12-06 table takes); token = the take's own motion
                      encoded by SONIC's released encoder (``--take_tokens``/walktake_<line>.npz, line = 1-based line of
                      ``--take_tokens_list``, the list the encoding was made from)
  walk, re-run        ``--walk_reruns`` dirs of t<i>_n<noise>_L<layout>/ (walk/walk_recovery.py): the take's commands
                      re-run through the walking controller with pushes; token = the INTENDED walk, i.e. VR take i's own
                      tokens on the take's clock (s09_walkrec*) or the same walk re-encoded with the climb's arms
                      (s09_walkcup, ``--cup_tokens``/_s10arms_walktake_<i>.npz) -- exactly what the SONIC fine-tune used
                      (sonic/sonic_ft_tokens.py); i indexes ``--rerun_takes_list`` (the list the re-runs were made from)
  climb, expert       ``--climbs`` dirs of L*_s*/ or tagged run dirs (record_climb.py from the S10 spawn, optionally
                      ``--spawn_offset``); token = the climb clip's SONIC token at the clip step = row (``--clip_tokens``,
                      the npz the decoder is fed at run time)

Per kept bag, written as the builder expects them:
  <encoded>/<stem>.npz        token (n, 64), state (n, 43: 29 body URDF order + Dex3 thumb->middle->index),
                              hand_target (n, 14); for analysis only: phase (0 walk / 1 climb), clip_step (-1 on walks)
  <takes>/<stem>/ego.mp4      the G1's own head camera cut to the same n frames (the main camera: the builder reads
                              "ego.mp4" by name and stores it as observation.images.head)
  <takes>/<stem>/cam2.mp4     the D455 kit above the head (default; --camera2 none skips it), for build_psi0_pack_2cam.py
                              (observation.images.d455)
  <encoded>/../manifest.jsonl one line per bag considered: source, bag, status, rows, token rule

Walk-end filter (OPT-IN, off by default): ``--walk_end_max_lateral M`` drops a walk (VR take or re-run) whose last kept
row stands more than M metres to the side of the ladder's centre line (in the ladder's own frame, the same frame
record_climb --spawn_offset uses). The climb expert drops the bulb from starts 17 cm or more to the side (offset test,
2026-12-06), so such a walk teaches a stopping spot no climb in the data starts from.
``--walk_end_min_turn DEG`` (OPT-IN) drops a walk whose last kept row is turned more than -DEG degrees AWAY from facing the
ladder (negative = turned the way record_climb --spawn_offset's negative yaw turns). The expert climbed 2 of 2 starts
at -16 deg and failed 3 of 3 at -18..-21.5 deg (walk-matched climbs, 2026-12-07), while +30 deg climbs.

Walk-matched climbs (OPT-IN): ``--matched_climbs DIR`` holds expert climbs started from each walk's end pose, one bag per
walk, named after the walk's stem (record_climb --spawn_offset). One is kept only if its own walk is kept in this run
and its own gate fired, so the data holds no hand-over from a stopping spot the walks were filtered for.

Rows: a bag is cut where step_in_episode wraps (the recorder writes the post-reset state as a last row). Videos must
hold one frame per bag row before the cut, as record_climb / the teleop recorder / walk_recovery write them.
D455 (the default second camera): none of these bags was recorded with the D455; ``--d455_root R`` reads R/<source folder>/<run>/d455.mp4 (a
camera/rerender_d455.py output tree), else <bag>/d455.mp4 (a climb recorded with --d455_kit).

    python two_source_to_psi0.py --out <dir> --d455_root <camera/rerender_d455.py output> \\
        --walk_takes <list> --take_tokens $SONIC_FT/enc_tbl --take_tokens_list $CLIMB_DATA/s09_takes_tbl.txt \\
        --walk_reruns $CLIMB_DATA/bags/s09_walkrec_v2 $CLIMB_DATA/bags/s09_walkcup \\
        --rerun_tokens $SONIC_FT/enc --cup_tokens $SONIC_FT/enc_intent --rerun_takes_list $CLIMB_DATA/s09_takes.txt \\
        --climbs $CLIMB_DATA/bags/s10_noise_0.015_legs_ws21600 --clip_tokens $SONIC_FT/clip_tokens.npz

Packs built before 2026-12-13 put the D455 kit in ego.mp4 (observation.images.head) and the G1 head camera in cam2.mp4.
Models trained on them run with ``record_climb.py --psi0 ... --d455_kit --psi0_old_camera_order``; to build more data in
that old order, use this script as of commit 342b070.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain_to_psi0 import BODY, HAND, _cut, _frames  # noqa: E402  (same joint order and frame-exact cutter)

VIDEO = {"ego": "ego.mp4", "d455": "d455.mp4"}


def _on_grid(tok: np.ndarray) -> bool:
    return bool(np.allclose(tok * 16, np.round(tok * 16), atol=1e-3)) and float(np.abs(tok).max()) <= 0.625 + 1e-6


def _passed(bag: Path, kind: str) -> bool:
    """The bag's own subtask gate fired (read from the run's log, which every recorder writes)."""
    logs = [bag / "run.log", bag.parent / f"{bag.name}.log"]
    text = "".join(p.read_text(errors="ignore") for p in logs if p.exists())
    if kind == "rerun":
        return bool(re.search(r"^\[RESULT\] ENDED .*-> SUCCESS", text, re.M))
    if kind == "climb":
        return "SUCCESS (the task's own gate)" in text
    return True  # VR takes: chosen by the list (ep*_score1.00 only)


def _end_lateral(g, i: int) -> float:
    """Pelvis offset to the side of the ladder's centre line at row i, in the ladder's own frame (m)."""
    w, x, y, z = (float(v) for v in g["ladder_quat"][i])
    ly = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = g["robot_root_pos"][i][:2] - g["ladder_pos"][i][:2]
    return float(np.cos(ly) * d[0] + np.sin(ly) * d[1])


def _end_turn(g, i: int) -> float:
    """Pelvis heading at row i relative to facing the ladder (deg; 0 = facing it, the S10 spawn's heading)."""

    def yaw(q):
        w, x, y, z = (float(v) for v in q)
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    d = yaw(g["robot_root_quat"][i]) - yaw(g["ladder_quat"][i]) - np.pi / 2
    return float(np.degrees((d + np.pi) % (2 * np.pi) - np.pi))


def _video(bag: Path, cam: str, d455_root: Path | None) -> Path:
    if cam == "d455" and d455_root is not None:
        p = d455_root / bag.parent.name / bag.name / "d455.mp4"
        if p.exists():
            return p
    return bag / VIDEO[cam]


def convert(bag: Path, kind: str, tok_rule, a, stem: str) -> tuple[str, str, int]:
    """-> (status, detail, rows). status: kept / skipped / refused."""
    if not _passed(bag, kind):
        return "skipped", "gate not passed", 0
    with h5py.File(bag / "run.h5", "r") as f:
        meta = json.loads(f.attrs["meta"])
        g = f["data"][sorted(f["data"].keys())[0]]
        step = g["step_in_episode"][()]
        wrap = np.flatnonzero(np.diff(step) < 0)
        n = int(wrap[0]) + 1 if len(wrap) else len(step)
        n_rows = len(step)
        names = list(meta["joint_names"]) if isinstance(meta["joint_names"], list) else eval(meta["joint_names"])  # noqa: S307
        missing = [j for j in BODY + HAND if j not in names]
        if missing:
            return "refused", f"joints missing from the bag: {missing[:3]}", 0
        bi, hi = [names.index(j) for j in BODY], [names.index(j) for j in HAND]
        q, qt = g["joint_pos"][:n], g["joint_pos_target"][:n]
        lat = _end_lateral(g, n - 1)
        turn = _end_turn(g, n - 1)
    if kind != "climb" and a.walk_end_max_lateral is not None and abs(lat) > a.walk_end_max_lateral:
        return "skipped", f"walk ends {lat:+.3f} m to the side (limit {a.walk_end_max_lateral} m)", 0
    if kind != "climb" and a.walk_end_min_turn is not None and turn < a.walk_end_min_turn:
        return "skipped", f"walk ends turned {turn:+.1f} deg (limit {a.walk_end_min_turn:+.1f} deg)", 0
    tok, clip_step = tok_rule(n)
    if tok is None:
        return "refused", clip_step, 0
    if len(tok) < n:
        return "refused", f"{len(tok)} tokens for {n} rows", 0
    tok = tok[:n].astype(np.float32)
    if not _on_grid(tok):
        return "refused", "tokens off SONIC's FSQ grid", 0
    cams = ["ego"] + ([a.camera2] if a.camera2 else [])  # the G1 head camera is always the main one
    vids = [_video(bag, c, a.d455_root) for c in cams]
    for v in vids:
        if not v.exists():
            return "refused", f"no {v}", 0
        if (nf := _frames(v)) != n_rows:
            return "refused", f"{v.name} has {nf} frames for {n_rows} rows", 0
    if a.dry_run:
        return "kept", f"{n} rows (dry run: nothing written)", n
    (a.takes / stem).mkdir(parents=True, exist_ok=True)
    for v, name in zip(vids, ["ego.mp4", "cam2.mp4"]):
        if (nc := _cut(v, a.takes / stem / name, n)) != n:
            return "refused", f"cut {name} has {nc} frames for {n} rows", 0
    a.encoded.mkdir(parents=True, exist_ok=True)
    np.savez(a.encoded / f"{stem}.npz", token=tok, state=np.concatenate([q[:, bi], q[:, hi]], 1).astype(np.float32),
             hand_target=qt[:, hi].astype(np.float32), phase=np.full(n, 0 if kind != "climb" else 1, np.int8),
             clip_step=clip_step.astype(np.int32))  # fmt: skip
    return "kept", f"{n} rows{' (post-reset row dropped)' if n < n_rows else ''}", n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="writes <out>/encoded, <out>/takes, <out>/manifest.jsonl")
    ap.add_argument(
        "--camera2",
        choices=["d455", "none"],
        default="d455",
        help="the second camera -> cam2.mp4 (default d455: the D455 kit, from --d455_root or <bag>/d455.mp4); "
        "none: the G1 head camera only",
    )
    ap.add_argument(
        "--d455_root", type=Path, default=None, help="rerender_d455.py output tree: <root>/<source>/<run>/d455.mp4"
    )
    ap.add_argument("--walk_takes", type=Path, default=None, help="text file: VR take run.h5 paths, one per line")
    ap.add_argument(
        "--take_tokens", type=Path, default=None, help="dir of walktake_<line>.npz (SONIC encoding of the takes)"
    )
    ap.add_argument(
        "--take_tokens_list", type=Path, default=None, help="the take list those walktake_<line> numbers index"
    )
    ap.add_argument("--walk_reruns", type=Path, nargs="*", default=[])
    ap.add_argument(
        "--rerun_tokens", type=Path, default=None, help="dir of walktake_<i>.npz for the re-runs' source takes"
    )
    ap.add_argument("--cup_tokens", type=Path, default=None, help="dir of _s10arms_walktake_<i>.npz (walkcup re-runs)")
    ap.add_argument("--rerun_takes_list", type=Path, default=None, help="the take list the re-runs' t<i> index")
    ap.add_argument("--climbs", type=Path, nargs="*", default=[])
    ap.add_argument("--clip_tokens", type=Path, default=None)
    ap.add_argument(
        "--walk_end_max_lateral",
        type=float,
        default=None,
        help="OPT-IN: drop walks ending more than this many metres to the side of the ladder (off by default)",
    )
    ap.add_argument(
        "--walk_end_min_turn",
        type=float,
        default=None,
        help="OPT-IN: drop walks ending turned further than this (negative deg) away from facing the ladder",
    )
    ap.add_argument(
        "--matched_climbs",
        type=Path,
        default=None,
        help="OPT-IN: dir of walk-matched expert climbs named after walk stems; kept only with their walk",
    )
    ap.add_argument("--dry_run", action="store_true", help="check everything, write only the manifest")
    a = ap.parse_args()
    a.camera2 = None if a.camera2 == "none" else a.camera2
    a.encoded, a.takes = a.out / "encoded", a.out / "takes"
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []  # (bag, kind, token rule, stem, source)

    if a.walk_takes:
        tl = [x.strip() for x in a.take_tokens_list.read_text().splitlines() if x.strip()]
        for t in (x.strip() for x in a.walk_takes.read_text().splitlines() if x.strip()):
            if t not in tl:
                raise SystemExit(f"{t} is not in {a.take_tokens_list}: no token file for it")
            i = tl.index(t) + 1
            ref = np.load(a.take_tokens / f"walktake_{i}.npz")["token"]
            rule = lambda n, ref=ref: (ref, np.full(n, -1))  # noqa: E731  (own motion: one token per row)
            parts = Path(t).parts
            stem = f"vrtake_{parts[-4]}_{parts[-3]}_{parts[-2].split('_')[0]}"  # <date>_<session>_<epNN>
            jobs.append((Path(t).parent, "take", rule, stem, "vr_take"))
    if a.walk_reruns:
        rl = [x.strip() for x in a.rerun_takes_list.read_text().splitlines() if x.strip()]
        for root in a.walk_reruns:
            for bag in sorted(p for p in root.glob("t*_n*_L*") if (p / "run.h5").exists()):
                i = int(re.match(r"t(\d+)_", bag.name).group(1))
                if not 1 <= i <= len(rl):
                    raise SystemExit(f"{bag}: take index {i} outside {a.rerun_takes_list}")
                cup = "walkcup" in root.name
                src = (a.cup_tokens / f"_s10arms_walktake_{i}.npz") if cup else (a.rerun_tokens / f"walktake_{i}.npz")
                ref = np.load(src)["token"]
                # the re-run replays the take on the take's clock; after the take ends it holds the last token
                rule = lambda n, ref=ref: (ref[np.minimum(np.arange(n), len(ref) - 1)], np.full(n, -1))  # noqa: E731
                jobs.append((bag, "rerun", rule, f"{root.name.removeprefix('s09_')}_{bag.name}", root.name))
    if a.climbs:
        clip = np.load(a.clip_tokens)["token"]
        for root in a.climbs:
            for bag in sorted(p for p in root.iterdir() if (p / "run.h5").exists()):
                with h5py.File(bag / "run.h5", "r") as f:
                    m = json.loads(f.attrs["meta"])
                if (m.get("walk_then_climb") or {}).get("handed_over"):
                    rule = lambda n: (None, "a walk-then-climb bag: not a climb from the S10 spawn")  # noqa: E731
                else:
                    rule = lambda n: (
                        clip[np.minimum(np.arange(n), len(clip) - 1)],
                        np.minimum(np.arange(n), len(clip) - 1),
                    )  # noqa: E731
                jobs.append((bag, "climb", rule, f"{root.name.removeprefix('s10_')}_{bag.name}", root.name))
    if a.matched_climbs:
        clip = np.load(a.clip_tokens)["token"]
        for bag in sorted(p for p in a.matched_climbs.iterdir() if (p / "run.h5").exists()):
            rule = lambda n: (clip[np.minimum(np.arange(n), len(clip) - 1)], np.minimum(np.arange(n), len(clip) - 1))  # noqa: E731
            jobs.append((bag, "climb", rule, f"matched_{bag.name}", "matched:" + bag.name))

    tally, rows, kept_walks = {}, {}, set()
    with open(a.out / "manifest.jsonl", "w") as man:
        for bag, kind, rule, stem, src in jobs:
            if src.startswith("matched:"):
                src = a.matched_climbs.name
                if bag.name not in kept_walks:
                    status, detail, n = "skipped", "its walk is not kept in this run", 0
                else:
                    status, detail, n = convert(bag, kind, rule, a, stem)
            else:
                status, detail, n = convert(bag, kind, rule, a, stem)
            if kind != "climb" and status == "kept":
                kept_walks.add(stem)
            tally[(kind, status)] = tally.get((kind, status), 0) + 1
            rows[kind] = rows.get(kind, 0) + (n if status == "kept" else 0)
            man.write(json.dumps({"stem": stem, "source": src, "kind": kind, "bag": str(bag), "status": status,
                                  "detail": detail, "rows": n}) + "\n")  # fmt: skip
            if status != "skipped":
                print(f"[{status:7s}] {src}/{bag.name}: {detail}", flush=True)
    print(
        f"[DONE   ] {dict(sorted((f'{k}:{s}', v) for (k, s), v in tally.items()))}; kept rows {rows}; "
        f"camera ego{' + ' + a.camera2 if a.camera2 else ''} -> {a.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
