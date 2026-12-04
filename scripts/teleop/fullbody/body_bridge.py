"""Body-tracker bridge: DeviceIO body skeleton -> UDP for the fullbody teleop driver.

Runs in the ``vr_teleop`` conda env (isaacteleop lives there; the sim env has no
DeviceIO). Opens a headless OpenXR session against the CloudXR runtime with
``XR_BD_body_tracking`` -- this COEXISTS with Isaac Sim's own immersive session
(verified live 2026-08-22) -- and streams one small UDP datagram per poll tick to
the driver on localhost:

    "t l_y r_y l_qx l_qy l_qz l_qw r_qx r_qy r_qz r_qw l_valid r_valid"

``--skeleton`` additionally emits a v3 datagram carrying ALL 24 Pico body joints, which is
what whole-body control needs: the Pico joint set IS the SMPL 24-joint skeleton, same joints in
the same order, so GEAR-SONIC's encoder mode 2 can be fed from it without a retarget.

    "v3 <t> <x y z qx qy qz qw valid> x24"      (Pico/OpenXR frame, Y-up)

v2 keeps going out unchanged so the existing legs-mirror driver is unaffected.

Body data only flows while the operator is CONNECTED IN AN IMMERSIVE session
(the sim rendering); before that the runtime serves a placeholder skeleton, which
we detect (all joints identical) and report as inactive rather than forwarding.

Launched by restart_fullbody_teleop.sh; standalone:
    conda activate vr_teleop && python body_bridge.py [--port 47901]
"""

import argparse
import os

import socket
import time

from isaacteleop.deviceio import DeviceIOSession
from isaacteleop.deviceio_trackers import ControllerTracker, FullBodyTrackerPico
from isaacteleop.oxr import OpenXRSession
from isaacteleop.retargeting_engine.tensor_types.indices import BodyJointPicoIndex

try:                                   # same layout the teleop retargeter uses
    from isaaclab.devices import DeviceBase
    _ROW = DeviceBase.MotionControllerDataRowIndex.INPUTS.value
    _B0 = DeviceBase.MotionControllerInputIndex.BUTTON_0.value
    _B1 = DeviceBase.MotionControllerInputIndex.BUTTON_1.value
except Exception:                      # the bridge runs in vr_teleop, which may lack isaaclab
    _ROW, _B0, _B1 = 0, 2, 3

L, R, HEAD, PELVIS = (int(BodyJointPicoIndex.LEFT_ANKLE), int(BodyJointPicoIndex.RIGHT_ANKLE),
                      int(BodyJointPicoIndex.HEAD), int(BodyJointPicoIndex.PELVIS))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47901)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--skeleton", action="store_true",
                    help="also emit v3 with all 24 joints (whole-body / encoder mode 2)")
    args = ap.parse_args()

    os.environ.setdefault("XR_RUNTIME_JSON", os.path.expanduser("~/.cloudxr/openxr_cloudxr.json"))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = ("127.0.0.1", args.port)

    tracker = FullBodyTrackerPico()
    # A controller button to sync. The operator works alone: they press it, then put the
    # controllers down to body-track, so the trigger has to be available BEFORE the hands are
    # free -- a pose gesture alone is not enough.
    ctrl = ControllerTracker()
    exts = DeviceIOSession.get_required_extensions([tracker, ctrl])
    oxr = None
    while oxr is None:
        try:
            oxr = OpenXRSession("fiatlux-body-bridge", exts)
        except RuntimeError as e:
            if "-35" in str(e):   # no headset connected yet
                print("[bridge] waiting for the headset...", flush=True)
                time.sleep(3.0)
            else:
                raise
    period = 1.0 / args.hz
    print(f"[bridge] streaming {'full skeleton (v2+v3)' if args.skeleton else 'ankles (v2)'} "
          f"-> udp://127.0.0.1:{args.port} at {args.hz:.0f} Hz", flush=True)
    live_logged = False
    _sync_prev, _dumped, _warned = [False], [False, False, False], [False]
    _grip = [0.0, 0.0]          # left, right analog grip, streamed every tick
    with DeviceIOSession.run([tracker, ctrl], oxr.get_handles()) as session:
        while True:
            t0 = time.monotonic()
            session.update()
            # any face button on either controller fires one sync
            try:
                pressed = False
                for _get in (ctrl.get_left_controller, ctrl.get_right_controller):
                    c = _get(session)
                    if c is None:
                        continue
                    if not _dumped[0]:
                        _dumped[0] = True
                        print(f"[bridge] controller fields: "
                              f"{[n for n in dir(c) if not n.startswith('_')][:14]}", flush=True)
                    # The tracker exposes a single `data` array, laid out the way the teleop
                    # retargeter reads it: an INPUTS row whose entries include the face buttons.
                    d = getattr(c, "data", None)
                    if d is None:
                        continue
                    if not _dumped[1]:   # ControllerSnapshot carries poses; list everything
                        _dumped[1] = True
                        fields = [n for n in dir(d) if not n.startswith("_")]
                        print(f"[bridge] ControllerSnapshot fields: {fields}", flush=True)
                        for n in fields:
                            try:
                                print(f"[bridge]    {n} = {repr(getattr(d, n))[:120]}", flush=True)
                            except Exception:
                                pass
                    # ControllerSnapshot is a STRUCT, not an array: its fields are
                    # aim_pose / grip_pose / inputs, and inputs is a ControllerInputState with
                    # NAMED entries (primary, secondary, menu, thumbstick, squeeze, trigger).
                    # Treating it as an array -- list(d), np.asarray(d) -- silently yields
                    # nothing, which is why the trigger never reached the driver.
                    _in = getattr(d, "inputs", None)
                    vals = None
                    if _in is not None:
                        _trig = float(getattr(_in, "trigger", 0.0) or 0.0)
                        _sq = float(getattr(_in, "squeeze", 0.0) or 0.0)
                        _grip_val = max(_trig, _sq)      # either finger closes the hand
                        if _get is ctrl.get_left_controller:
                            _grip[0] = _grip_val
                        else:
                            _grip[1] = _grip_val
                        # face buttons, for the sync gesture
                        vals = [1.0 if getattr(_in, n, False) else 0.0
                                for n in ("primary", "secondary", "menu")]
                        if not _dumped[2] and (_grip_val > 0.05 or any(v > 0.5 for v in vals)):
                            _dumped[2] = True
                            print(f"[bridge] controller LIVE: trigger {_trig:.2f} squeeze "
                                  f"{_sq:.2f} buttons {vals}", flush=True)
                    if vals is None:
                        continue
                    if not _dumped[2] and any(v > 0.5 for v in vals):
                        _dumped[2] = True
                        print(f"[bridge] ACTIVE controller values ({len(vals)}): "
                              f"{[(i, round(v, 2)) for i, v in enumerate(vals) if abs(v) > 0.1]}",
                              flush=True)
                    # any face button: treat every entry that behaves like a 0/1 button
                    # Until the layout is confirmed, treat ANY entry that reads like a pressed
                    # button as a sync. Thumbsticks are excluded by requiring a near-1.0 value.
                    for _v in vals:
                        if 0.9 <= _v <= 1.1:
                            pressed = True
                sock.sendto(f"grip {_grip[0]:.3f} {_grip[1]:.3f}".encode(), dest)
                if pressed and not _sync_prev[0]:
                    sock.sendto(b"sync", dest)
                    print("[bridge] SYNC sent (controller button)", flush=True)
                _sync_prev[0] = pressed
            except Exception as exc:
                if not _warned[0]:
                    _warned[0] = True
                    print(f"[bridge] controller read unavailable: {exc}", flush=True)
            pose = tracker.get_body_pose(session)
            if pose is not None and pose.data is not None:
                la = pose.data.joints.joints(L)
                ra = pose.data.joints.joints(R)
                hd = pose.data.joints.joints(HEAD)
                pv = pose.data.joints.joints(PELVIS)
                lp, rp = la.pose.position, ra.pose.position
                lo, ro = la.pose.orientation, ra.pose.orientation
                # placeholder skeleton (pre-immersive): every joint carries one identical pose
                placeholder = (lp.x == rp.x and lp.y == rp.y and lp.z == rp.z
                               and lp.x == hd.pose.position.x and lp.y == hd.pose.position.y)
                if not placeholder:
                    if not live_logged:
                        print("[bridge] LIVE body data flowing", flush=True)
                        live_logged = True
                    pp, po = pv.pose.position, pv.pose.orientation
                    # v2: full ankle positions (xyz each) -- the legs-mirror mode needs them
                    msg = (f"v2 {time.monotonic():.4f} "
                           f"{lp.x:.4f} {lp.y:.4f} {lp.z:.4f} {rp.x:.4f} {rp.y:.4f} {rp.z:.4f} "
                           f"{lo.x:.4f} {lo.y:.4f} {lo.z:.4f} {lo.w:.4f} "
                           f"{ro.x:.4f} {ro.y:.4f} {ro.z:.4f} {ro.w:.4f} "
                           f"{int(la.is_valid)} {int(ra.is_valid)} "
                           f"{pp.x:.4f} {pp.z:.4f} "
                           f"{po.x:.4f} {po.y:.4f} {po.z:.4f} {po.w:.4f} {int(pv.is_valid)}")
                    sock.sendto(msg.encode(), dest)
                    if args.skeleton:
                        parts = [f"v3 {time.monotonic():.4f}"]
                        for j in range(24):
                            jt = pose.data.joints.joints(j)
                            jp, jo = jt.pose.position, jt.pose.orientation
                            parts.append(f"{jp.x:.4f} {jp.y:.4f} {jp.z:.4f} "
                                         f"{jo.x:.4f} {jo.y:.4f} {jo.z:.4f} {jo.w:.4f} "
                                         f"{int(jt.is_valid)}")
                        sock.sendto(" ".join(parts).encode(), dest)
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[bridge] bye")
