"""Offline report for a Psi-0 chain eval (S09 carry -> S10 climb): did the robot reach a spot it can climb from?

Reads each ``<eval dir>/L<n>_s<seed>.log`` (the ``[PSI0  ] RESULT`` line) and ``L<n>_s<seed>/run.h5``. Nothing is re-run.

Per run it reports:
  S09      the S09 gate's step, or "-" (the gate is lenient: it passes stances 0.6 m off the centre line, turned 60 deg)
  stance   where the robot stood at the ladder: the median ladder-frame pose over the rows after the S09 gate while the
           pelvis is below --climb_z (sampled every 10 rows). lateral = to the side of the ladder's centre line,
           toward = closer to the ladder than the S10 spawn (0.85 m standoff), turn = heading off facing the ladder.
           Same frame as record_climb --spawn_offset and two_source_to_psi0.py's walk-end filters.
  in range the stance lies inside the envelope the S10 climb expert climbs from (defaults below)
  climbed  the pelvis rose above --climb_z (the robot left the ground onto the ladder)
  result   the task's own verdict

Default envelope = what the ws21600 expert was measured to climb from (offset test 2026-12-06, 91 walk-matched climbs
2026-12-07, bound tests on L0+L3 2026-12-07): lateral -0.15..+0.25 m (+ = the robot's right; left 17 cm and beyond
fails; right +0.15/+0.20/+0.25 all climbed on both layouts, nothing further right was tried), turn -17..+30 deg (-18
and beyond fails 3/3), toward -0.10..+0.25 m (+0.30/+0.35/+0.40/+0.45 all failed on both layouts without leaving the
floor; +0.45 ends within 41 steps on both, i.e. the spawn touches the ladder).

    python chain_eval_report.py $SONIC_FT/chain_PSI0_C10CAM2_C12K [more dirs] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import h5py
import numpy as np


def _yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ladder_pose(g, i: int) -> tuple[float, float, float]:
    """(lateral m, toward m, turn deg) of the pelvis at row i, in the ladder's frame."""
    ly = _yaw(g["ladder_quat"][i])
    d = g["robot_root_pos"][i][:2] - g["ladder_pos"][i][:2]
    lat = math.cos(ly) * d[0] + math.sin(ly) * d[1]
    along = -math.sin(ly) * d[0] + math.cos(ly) * d[1]
    turn = math.degrees((_yaw(g["robot_root_quat"][i]) - ly - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi)
    return lat, along + 0.85, turn


def report_run(log: Path, a) -> dict | None:
    lines = [ln for ln in log.read_text(errors="ignore").splitlines() if ln.startswith("[PSI0  ] RESULT")]
    if not lines:
        return None  # not scored yet
    res = lines[-1].split("RESULT", 1)[1].strip()
    m = re.search(r"S09 gate passed at step (\d+)", res)
    r = {
        "run": log.stem,
        "result": res.split(";")[0],
        "success": res.startswith("SUCCESS"),
        "s09_step": int(m.group(1)) if m else None,
    }
    h5 = log.with_suffix("") / "run.h5"
    if not h5.exists():
        r["error"] = "no run.h5"
        return r
    with h5py.File(h5, "r") as f:
        g = f["data"][sorted(f["data"].keys())[0]]
        st = g["step_in_episode"][()]
        wrap = np.flatnonzero(np.diff(st) < 0)
        n = int(wrap[0]) + 1 if len(wrap) else len(st)  # the last row is the post-reset state
        z = g["robot_root_pos"][:n, 2]
        r["max_pelvis_m"] = round(float(z.max()), 3)
        r["climbed"] = bool(z.max() > a.climb_z)
        if r["s09_step"] is None:
            return r
        s9 = min(r["s09_step"], n - 1)
        onset = next((k for k in range(s9, n) if z[k] > a.climb_z), n)
        rows = list(range(s9, onset, 10)) or [s9]
        lat, tow, turn = np.median(np.array([ladder_pose(g, k) for k in rows]), 0)
    r["stance"] = {
        "lateral_m": round(float(lat), 3),
        "toward_m": round(float(tow), 3),
        "turn_deg": round(float(turn), 1),
    }
    r["in_range"] = bool(
        a.min_lateral <= lat <= a.max_lateral
        and a.min_turn <= turn <= a.max_turn
        and a.min_toward <= tow <= a.max_toward
    )
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "dirs", type=Path, nargs="+", help="chain eval output dirs (holding L<n>_s<seed>.log + L<n>_s<seed>/run.h5)"
    )
    ap.add_argument("--min_lateral", type=float, default=-0.15)
    ap.add_argument("--max_lateral", type=float, default=0.25)
    ap.add_argument("--min_turn", type=float, default=-17.0)
    ap.add_argument("--max_turn", type=float, default=30.0)
    ap.add_argument("--min_toward", type=float, default=-0.10)
    ap.add_argument("--max_toward", type=float, default=0.25)
    ap.add_argument(
        "--climb_z", type=float, default=0.85, help="pelvis height (m) that counts as having left the ground"
    )
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    rng = (f"lateral {a.min_lateral:+g}..{a.max_lateral:+g} m, turn {a.min_turn:+g}..{a.max_turn:+g} deg, "
           f"toward {a.min_toward:+g}..{a.max_toward:+g} m")  # fmt: skip
    out = {"envelope": rng, "evals": {}}
    for d in a.dirs:

        def key(p: Path):
            mm = re.match(r"L(\d+)_s(\d+)", p.stem)
            return (int(mm.group(1)), int(mm.group(2))) if mm else (999, 0)

        runs = [r for log in sorted(d.glob("L*_s*.log"), key=key) if (r := report_run(log, a))]
        print(f"\n== {d.name}  (climbable range: {rng})")
        print(
            f"{'run':10s} {'S09':>5s}  {'lateral':>8s} {'toward':>7s} {'turn':>6s}  {'range':5s} {'climbed':7s} {'pelvis':>6s}  result"
        )
        for r in runs:
            s = r.get("stance")
            pose = (
                f"{s['lateral_m']:+8.2f} {s['toward_m']:+7.2f} {s['turn_deg']:+6.0f}"
                if s
                else f"{'-':>8s} {'-':>7s} {'-':>6s}"
            )
            rg = ("yes" if r["in_range"] else "no") if s else "-"
            print(f"{r['run']:10s} {r['s09_step'] or '-':>5}  {pose}  {rg:5s} {'yes' if r.get('climbed') else 'no':7s} "
                  f"{r.get('max_pelvis_m', float('nan')):6.2f}  {r['result'][:60]}")  # fmt: skip
        s09 = [r for r in runs if r["s09_step"] is not None]
        inr = [r for r in s09 if r.get("in_range")]
        summ = {
            "runs": len(runs),
            "s09_passed": len(s09),
            "in_range": len(inr),
            "climbed": sum(bool(r.get("climbed")) for r in runs),
            "climbed_from_in_range": sum(bool(r.get("climbed")) for r in inr),
            "climbed_from_out_of_range": sum(bool(r.get("climbed")) for r in s09 if not r.get("in_range")),
            "success": sum(r["success"] for r in runs),
        }
        print(f"SUMMARY {d.name}: {summ['runs']} runs | S09 passed {summ['s09_passed']} | stance in climbable range "
              f"{summ['in_range']}/{summ['s09_passed']} | climbed {summ['climbed']} (from in-range "
              f"{summ['climbed_from_in_range']}, out-of-range {summ['climbed_from_out_of_range']}) | success {summ['success']}")  # fmt: skip
        out["evals"][d.name] = {"summary": summ, "runs": runs}
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
