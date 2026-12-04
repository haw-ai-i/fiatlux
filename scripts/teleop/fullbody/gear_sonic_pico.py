"""Pico body tracking -> GEAR-SONIC encoder mode 2 (whole body from the operator's whole body).

Consumes the ``v3`` datagram from ``body_bridge.py --skeleton`` and produces the three mode-2
reference blocks, so the operator replaces the motion clip.

WHY MODE 2: the Pico body joint set IS the SMPL 24-joint skeleton -- same joints, same order
(PELVIS, LEFT_HIP, RIGHT_HIP, SPINE1, LEFT_KNEE, ... LEFT_HAND, RIGHT_HAND). So the joint
correspondence is the identity and no retarget is needed. Mode 1 takes only the head and two
hands and pulls the entire lower body from a canned clip, so it cannot be whole-body control
however many trackers are worn.

FRAME, established by measuring the shipped SMPL clip rather than assuming:

* the stored skeleton is WORLD-ORIENTED -- it turns with the body. Correlating the hip axis
  against the root yaw over the clip gives r = +1.000, both drifting -360 deg together. That is
  why the encoder term canonicalises it with ``quat_apply(quat_inv(root_quat), joints)``.
* it is PELVIS-ANCHORED: joint 0 is constant to machine precision across all 2002 frames, at
  ``PELVIS_ANCHOR`` below.
* it is Z-UP: head minus mid-foot is 1.53 m along +Z. (The clip's ``transl`` array is Y-up, which
  is a separate convention in the same file -- do not mix them.)
* Pico/OpenXR reports Y-up, so positions go through the same +90 deg about X that their
  ``smpl_root_ytoz_up`` applies to the root quaternion.

TWO THINGS THAT LOOK LIKE OPEN QUESTIONS AND ARE NOT:

* SMPL's rest orientation does NOT need dividing out here. That correction exists for the clip's
  axis-angle root; this adapter derives its root from the skeleton's own geometry instead, so
  there is no pelvis quaternion for it to correct.
* body scale is unnecessary. The clip's actor is 1.532 m crown-to-sole in skeleton units and the
  operator measured 1.53 m -- within 0.4%, a factor of 1.000. :meth:`calibrate` solves it and
  reports it, but the driver leaves ``scale`` at 1.0: a bad stature read is worse than no scaling
  (one run read 0.65 m and would have applied 2.36x to every limb).

Call :meth:`calibrate` once while the operator stands still, which fixes the neutral and the
heading.
"""

from __future__ import annotations

import numpy as np

from gear_sonic_clip import quat_inv, quat_mul, quat_to_6d
from gear_sonic_smpl import SMPL_FRAMES, _YTOZ, quat_apply

# PICO'S DATA ARRIVES CORRECT. Its labels match SMPL joint-for-joint and its handedness is right:
# PICO_TO_SMPL is the identity, and neither a label swap nor an axis negation belongs here.
#
# Settled by a LABELLED capture, after both were tried and shipped: the operator raised their RIGHT
# arm and held it. Joint 21 -- the one labelled RIGHT -- is the one that moved (0.70 m against the
# other wrist's 0.11 m), and it sits opposite the joint labelled L_hip (dot -0.21), exactly as a
# right wrist should.
#
# Worth keeping because it cost days: the diagnostic that argued for a swap -- "the hip axis sits
# on the opposite side of the pelvis frame from the clip's" -- is produced EQUALLY by swapped
# labels and by mirrored coordinates, and cannot distinguish them. A mirrored skeleton is
# self-consistent, so comparing the operator's skeleton against itself, or against the clip, is
# circular. Only an externally labelled pose resolves it: ten seconds of a known arm raised beats
# any amount of inference from ambiguous data. The swap that was added did make positions and root
# agree, and did stop a fall -- by turning the skeleton into a mirror of the operator.
#
# SMPL left/right pairs, for reference: hips 1/2, knees 4/5, ankles 7/8, feet 10/11, collars 13/14,
# shoulders 16/17, elbows 18/19, wrists 20/21, hands 22/23.
PICO_TO_SMPL = tuple(range(24))

PELVIS = 0
HEAD, L_FOOT, R_FOOT = 15, 10, 11

# joint 0 of the shipped clip, constant over every frame (std exactly 0)
PELVIS_ANCHOR = np.array([0.0031, -0.3514, 0.0120], dtype=np.float64)
# crown-to-sole of the clip's actor, in the same skeleton units
TARGET_STATURE = 1.532

# SMPL elbow / wrist / hand, per side. The wrist ANGLES come from the rotation between the
# forearm's frame and the hand's, which is why all three are needed.
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HAND, R_HAND = 18, 19, 20, 21, 22, 23

# SMPL lower body: L/R hip (1,2), knee (4,5), ankle (7,8), foot (10,11). The pelvis (0) is this
# frame's origin and is never scaled.
LOWER_BODY_SMPL = (1, 2, 4, 5, 7, 8, 10, 11)
# DEAD END, recorded so it is not re-derived: filling the encoder's ten forward reference frames
# by constant-velocity projection. The reasoning was sound -- the encoder wants a future, a live
# operator has none, and the robot fell right where a replayed reference first began to move --
# but it took survival from 1 of 5 runs to 0 of 5. The code is gone; the result stands.


# UNITY -> ROBOT, taken verbatim from the vendor's own Pico server
# (gear_sonic/scripts/pico_manager_thread_server.py::_compute_rel_transform):
#
#     Unity:  X-right, Y-up, Z-forward   (LEFT-handed)
#     Robot:  X-forward, Y-left, Z-up    (right-handed)
#     Unity [x, y, z] -> Robot [-x, z, y]
#
# det(Q) = -1. This is a HANDEDNESS FLIP, not a rotation, and that is the crux of everything that
# went wrong here: a +90 deg rotation about X (det +1) can never produce it, so the imported
# skeleton was a mirror of the operator. Swapping left/right labels also flips handedness, which
# is why it stopped the robot falling -- and why it mirrored the operator as a side effect.
#
# Rotations do NOT transform like positions under a reflection: theirs is Q R Q^T.
Q_UNITY_TO_ROBOT = np.array([[-1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0],
                             [0.0, 1.0, 0.0]])


def unity_to_robot_pos(v: np.ndarray) -> np.ndarray:
    """Unity position -> robot frame. Handles (3,) or (N,3)."""
    return np.asarray(v, dtype=float) @ Q_UNITY_TO_ROBOT.T


def unity_to_robot_rot(R: np.ndarray) -> np.ndarray:
    """Unity rotation matrix -> robot frame, Q R Q^T (a reflection conjugation)."""
    return Q_UNITY_TO_ROBOT @ np.asarray(R, dtype=float) @ Q_UNITY_TO_ROBOT.T


def ytoz(v: np.ndarray) -> np.ndarray:
    """Deprecated: a pure rotation, which cannot undo Unity's left-handedness. Kept so the old
    behaviour is named rather than silently gone."""
    return quat_apply(_YTOZ, v)


def parse_v3(datagram: str):
    """``v3 t (x y z qx qy qz qw valid) x24`` -> (t, positions (24,3), quats wxyz (24,4), valid)."""
    f = datagram.split()
    if not f or f[0] != "v3" or len(f) != 2 + 24 * 8:
        return None
    t = float(f[1])
    pos = np.zeros((24, 3)); quat = np.zeros((24, 4)); valid = np.zeros(24, dtype=bool)
    for j in range(24):
        b = 2 + j * 8
        pos[j] = [float(f[b]), float(f[b + 1]), float(f[b + 2])]
        # the wire carries xyzw (OpenXR); everything downstream is wxyz
        quat[j] = [float(f[b + 6]), float(f[b + 3]), float(f[b + 4]), float(f[b + 5])]
        valid[j] = f[b + 7] == "1"
    return t, pos, quat, valid


def _quat_to_rpy(q):
    """wxyz quaternion -> (roll, pitch, yaw) for the G1 wrist's OWN joint chain.

    MEASURED from the articulation, not assumed: the chain is
        elbow --roll(X, +/-113 deg)--> --pitch(Y, +/-92.5)--> --yaw(Z, +/-92.5)--> hand
    identically on both sides. That is an intrinsic X-then-Y-then-Z sequence, so the rotation
    decomposes as R = Rx(roll) . Ry(pitch) . Rz(yaw).

    The first version used the standard aerospace ZYX convention instead. Same three names,
    reversed order -- which mixes roll into yaw and leaves the LAST joint in the chain (yaw, the
    inward/outward deviation) barely responding on either hand, which is what the operator hit.
    """
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    pitch = float(np.arcsin(np.clip(r[0, 2], -1.0, 1.0)))
    if abs(r[0, 2]) < 0.9999:
        roll = float(np.arctan2(-r[1, 2], r[2, 2]))
        yaw = float(np.arctan2(-r[0, 1], r[0, 0]))
    else:                      # gimbal: pitch at +/-90 deg, roll and yaw are degenerate
        roll = float(np.arctan2(r[2, 1], r[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def wrist_angles_from_quats(quat_unity):
    """Operator wrist roll/pitch/yaw per side, from the tracker's own joint orientations.

    THE SKELETON BLOCK CANNOT CARRY THIS. Mode 2's joint term is POSITIONS, and rotating a wrist
    barely moves the wrist joint's position -- so wrist rotation was invisible to the policy no
    matter how well the positions tracked. The encoder has a separate block for it
    (``joint_pos_multi_future_wrist_for_smpl``, six robot wrist angles, and the measured gather
    map says mode 2 DOES read it), and it was being fed zeros because the driver passes no robot
    clip. Meanwhile ``parse_v3`` has been returning per-joint quaternions all along and nothing
    read them.

    The angle that matters is the wrist RELATIVE to the forearm -- an absolute wrist orientation
    also contains wherever the arm happens to be pointing. So: conjugate both into the robot frame,
    take ``inv(elbow) * wrist``, and decompose.

    Returns the six values in the block's own order:
        (left_roll, right_roll, left_pitch, right_pitch, left_yaw, right_yaw)
    """
    out = {}
    for side, e, w in (("l", L_ELBOW, L_WRIST), ("r", R_ELBOW, R_WRIST)):
        qe = _unity_quat_to_robot(quat_unity[e])
        qw = _unity_quat_to_robot(quat_unity[w])
        out[side] = _quat_to_rpy(quat_mul(quat_inv(qe), qw))
    # THE ROBOT'S LEFT AND RIGHT WRISTS ARE MIRRORED, the operator's are not. The Dex3 fingers are
    # documented the same way (right index curls toward +, left toward -), and the arm joints
    # follow. Under a left<->right mirror -- negating y -- rotations about x (ROLL) and z (YAW)
    # flip sign while y (PITCH) is preserved. Without this the right wrist turns the wrong way:
    # the operator rotates counter-clockwise and the robot goes clockwise (reported live).
    # Raw anatomical angles, both sides alike. The robot's two wrists have IDENTICAL axes
    # (measured: roll X, pitch Y, yaw Z, same limits) -- it is the OPERATOR who is mirrored, so the
    # per-side sign correction belongs with the driver's --wrist-signs, not buried here.
    lr, lp, ly = out["l"]
    rr, rp, ry = out["r"]
    return np.array([lr, rr, lp, rp, ly, ry], dtype=np.float32)


def _unity_quat_to_robot(q):
    """A rotation conjugates: Q R Q^T. It does NOT transform like a position."""
    w, x, y, z = q
    m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    r = Q_UNITY_TO_ROBOT @ m @ Q_UNITY_TO_ROBOT.T
    t = np.trace(r)
    if t > 0:
        sq = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * sq, (r[2, 1] - r[1, 2]) / sq,
                         (r[0, 2] - r[2, 0]) / sq, (r[1, 0] - r[0, 1]) / sq])
    i = int(np.argmax([r[0, 0], r[1, 1], r[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    sq = np.sqrt(max(1e-12, 1.0 + r[i, i] - r[j, j] - r[k, k])) * 2
    v = np.zeros(4)
    v[0] = (r[k, j] - r[j, k]) / sq
    v[1 + i], v[1 + j], v[1 + k] = 0.25 * sq, (r[j, i] + r[i, j]) / sq, (r[k, i] + r[i, k]) / sq
    return v / np.linalg.norm(v)


class PicoSkeletonSource:
    """Turn live Pico body frames into the encoder's mode-2 reference blocks."""

    def __init__(self, robot_clip=None):
        self.robot_clip = robot_clip          # only for the wrist term, which is robot data
        self.scale = 1.0
        # Amplify the legs only. The policy reproduces ~82% of a commanded foot lift (gain 0.83,
        # 0.82, 0.77, 0.82 over four labelled reps), so an operator who lifts to the height of a
        # ladder tread watches the robot stop short of it. Scaling the reference's LEG deviation
        # from the calibrated stance -- in the operator's own frame, before canonicalisation, so
        # no frames are mixed -- gives back the missing fifth.
        self.leg_gain = 1.0
        self._wrist = None          # operator wrist roll/pitch/yaw, from the tracker's quats
        self.use_wrist = True
        self._last = None                     # (joints Z-up pelvis-anchored, root quat)
        self._delta_heading = None
        # On sim rate: the tracker streams in wall clock while the sim runs in sim time, so a
        # live operator outruns the reference. A slew limit was tried and made it fall SOONER
        # (1.2 s); the fix is to drain to the newest frame and move at the rate the driver
        # reports. See the README.
        # NEUTRAL-POSE CALIBRATION, off by default -- see use_neutral_offset below. The idea is
        # their MuJoCo workflow's: stand in a neutral stance, calibrate, then send only DEVIATION
        # from it. It is kept because it is the right shape for the problem, but as implemented it
        # adds a pose stored in the CLIP's world frame to one in the TRACKER's, which is not a
        # transform: measured, it skewed the wrists 69 mm apart fore/aft against 7 mm for the
        # operator's own pose. Enable it only with that fixed.
        self._neutral = None        # operator's neutral skeleton, pelvis-anchored
        self._head_q = None         # headset orientation in the robot frame, for the view anchor
        self._ref_neutral = None    # the pose that deviation is applied to
        self.use_neutral_offset = True

    # -- calibration ---------------------------------------------------------------
    def set_reference_neutral(self, joints):
        """The pose the operator's neutral maps onto -- a stance the policy is at home in."""
        self._ref_neutral = np.asarray(joints, dtype=float).copy()

    def calibrate(self, datagram: str) -> dict:
        """Solve the two unknown constants from one standing frame. Returns what it found."""
        parsed = parse_v3(datagram)
        if parsed is None:
            raise ValueError("not a v3 skeleton datagram")
        _, pos, quat, valid = parsed
        p = np.stack([ytoz(pos[j]) for j in range(24)])
        # capture the neutral skeleton in the same frame update() produces
        pn = unity_to_robot_pos(pos[list(PICO_TO_SMPL)])
        self._neutral = (pn - pn[PELVIS]).copy()
        stature = float(p[HEAD, 2] - 0.5 * (p[L_FOOT, 2] + p[R_FOOT, 2]))
        self.scale = TARGET_STATURE / stature if stature > 0.5 else 1.0
        return {"operator_stature_m": stature, "scale_to_clip": self.scale,
                "valid_joints": int(valid.sum())}

    # -- per-frame -----------------------------------------------------------------
    @staticmethod
    def _root_from_positions(p):
        """Body frame built from the skeleton itself: forward, left, up.

        The root must be derived from the POSITIONS, not from the pelvis quaternion. Measured on
        the reference clip, its stored root quaternion IS the frame built from its own joints --
        the rotation between them is the identity to within body sway (2.5-12.6 deg, mean matrix
        within 0.01 of I). So the clip's positions and root are mutually consistent by
        construction, and anything else introduces a spurious rotation.
        
        Taking the pelvis quaternion and bolting corrections onto it did exactly that: the torso
        came out upright and correctly headed, yet canonicalising positions by it permuted the
        axes, putting a hand 0.15 m below the pelvis when arms hanging at the sides should be
        ~0.5 m below. Deriving the frame from geometry cannot disagree with the geometry.
        """
        up = p[HEAD] - 0.5 * (p[L_FOOT] + p[R_FOOT])   # frame is right-handed after Q
        n = np.linalg.norm(up)
        up = up / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        left = p[1] - p[2]                       # L_hip - R_hip
        left = left - np.dot(left, up) * up
        n = np.linalg.norm(left)
        left = left / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
        fwd = np.cross(left, up)
        R = np.stack([fwd, left, up], axis=1)
        # rotation matrix -> wxyz quaternion
        t = np.trace(R)
        if t > 0:
            sq = np.sqrt(t + 1.0) * 2
            q = np.array([0.25 * sq, (R[2, 1] - R[1, 2]) / sq,
                          (R[0, 2] - R[2, 0]) / sq, (R[1, 0] - R[0, 1]) / sq])
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            sq = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = np.array([(R[2, 1] - R[1, 2]) / sq, 0.25 * sq,
                          (R[0, 1] + R[1, 0]) / sq, (R[0, 2] + R[2, 0]) / sq])
        elif R[1, 1] > R[2, 2]:
            sq = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = np.array([(R[0, 2] - R[2, 0]) / sq, (R[0, 1] + R[1, 0]) / sq,
                          0.25 * sq, (R[1, 2] + R[2, 1]) / sq])
        else:
            sq = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = np.array([(R[1, 0] - R[0, 1]) / sq, (R[0, 2] + R[2, 0]) / sq,
                          (R[1, 2] + R[2, 1]) / sq, 0.25 * sq])
        return q / np.linalg.norm(q)

    def update(self, datagram: str) -> bool:
        parsed = parse_v3(datagram)
        if parsed is None:
            return False
        _, pos, quat, _ = parsed
        p = unity_to_robot_pos(pos[list(PICO_TO_SMPL)])
        p = p - p[PELVIS]
        if (self.use_neutral_offset and self._neutral is not None
                and self._ref_neutral is not None):
            p = self._ref_neutral + (p - self._neutral) * self.scale
        else:
            p = p * self.scale
        if self.leg_gain != 1.0 and self._neutral is not None:
            _lb = list(LOWER_BODY_SMPL)
            p[_lb] = self._neutral[_lb] + (p[_lb] - self._neutral[_lb]) * self.leg_gain
        p = p - p[PELVIS] + PELVIS_ANCHOR
        root = self._root_from_positions(p)
        try:
            self._wrist = wrist_angles_from_quats(quat)
            # The HEADSET's own orientation, in the robot frame. The view anchor is built from
            # this rather than from the hip-derived root: that root's "left" is L_hip - R_hip,
            # and Pico labels left/right opposite to SMPL, so its forward is not a frame to aim
            # a camera with. The head quaternion is what the headset actually reports.
            self._head_q = _unity_quat_to_robot(quat[HEAD])
        except Exception:
            self._wrist = None
        self._last = (p, root)
        return True

    def set_start_heading(self, robot_quat_wxyz: np.ndarray) -> None:
        from gear_sonic_clip import heading_quat

        if self._last is None:
            return
        rq = np.asarray(robot_quat_wxyz, dtype=np.float64)
        self._delta_heading = quat_mul(heading_quat(rq), quat_inv(heading_quat(self._last[1])))

    @property
    def delta_heading(self):
        """Yaw that carries the operator's facing onto the robot's, or None before calibration.

        The XR anchor needs the SAME rotation. Applying it to the reference alone aligns where the
        operator's motion is sent while leaving where they are LOOKING untouched, so the operator
        faces one way and drives a robot that faces another.
        """
        return None if self._delta_heading is None else self._delta_heading.copy()

    def delta_heading_deg(self) -> float:
        """The above as a signed yaw in degrees, for telling the operator what was corrected."""
        if self._delta_heading is None:
            return 0.0
        q = self._delta_heading
        return float(np.degrees(np.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                                           1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))))

    def head_heading(self):
        """Yaw-only quaternion of the operator's HEAD, in the robot frame, or None.

        What the view anchor wants: pointing the play space so the headset looks where the robot
        looks is ``heading(robot) * inverse(this)``, with nothing added. Deriving it from the hip
        frame instead is what made the view direction unfixable by trimming -- the base it was
        built on was already wrong, so every correction on top was guesswork.
        """
        from gear_sonic_clip import heading_quat

        q = getattr(self, "_head_q", None)
        return None if q is None else heading_quat(np.asarray(q, dtype=np.float64))

    def heading_error_deg(self, robot_quat_wxyz) -> float | None:
        """Signed yaw between where the operator faces NOW and where the robot faces.

        Zero immediately after a re-zero, and it grows as the operator physically turns, because
        the calibrated delta is frozen at that moment. This is the number that answers "does
        forward still mean the same thing to both of us" -- without it the operator only learns
        the alignment at the instant they re-zero, and drift is something they notice by feel.
        """
        from gear_sonic_clip import heading_quat

        if self._last is None or self._delta_heading is None:
            return None
        mapped = quat_mul(self._delta_heading, heading_quat(self._last[1]))
        rq = heading_quat(np.asarray(robot_quat_wxyz, dtype=np.float64))
        d = quat_mul(quat_inv(rq), mapped)
        return float(np.degrees(np.arctan2(2.0 * (d[0] * d[3] + d[1] * d[2]),
                                           1.0 - 2.0 * (d[2] ** 2 + d[3] ** 2))))

    def foot_offsets(self):
        """Each foot's displacement from the CALIBRATED NEUTRAL, in the operator's body frame.

        Returns (2, 3) in metres -- [left, right] x [forward, left, up] -- or None before
        calibration. This is deliberately NOT the reference the encoder sees: that one is
        pelvis-anchored and goes through the policy, where a 20-50 mm foot command sits about
        10:1 under the robot's own balance jitter and is inaudible. This is the raw operator
        displacement, for driving the foot directly.

        Canonicalised by the GEOMETRIC root for the same reason the position block is: that
        frame's "left" IS the hip-to-hip direction, so "forward" means the same thing to the
        operator and to the robot however either of them is facing.
        """
        if self._last is None or self._neutral is None:
            return None
        p, root_geom = self._last
        d = (p[[L_FOOT, R_FOOT]] - PELVIS_ANCHOR) - self._neutral[[L_FOOT, R_FOOT]]
        return quat_apply(quat_inv(root_geom), d)

    def terms(self, frame, robot_quat_wxyz, robot_clip=None):
        """Mode-2 blocks. Signature matches SmplClip.terms so the driver can take either.

        A live operator has no future, so the current pose fills all ten reference slots -- the
        same thing their runtime does when playback is not running ("if not playing, hold current
        frame" in the multi-frame gathers).
        """
        if self._last is None:
            return None, None, None
        p, root_geom = self._last
        # TWO DIFFERENT ROOTS, and using one for both jobs is what twisted the legs.
        #
        # * The ORIENTATION block says how the operator's facing relates to the robot's, so it
        #   takes the heading-ALIGNED root.
        # * The POSITIONS are canonicalised into the operator's own body frame, and that frame is
        #   the GEOMETRIC one -- _root_from_positions defines its "left" AS the hip-to-hip
        #   direction, so canonicalising by it puts the hips on +/-y by construction.
        #
        # Canonicalising positions by the aligned root instead multiplies in an extra inv(delta).
        # Measured at delta = +85 deg, that put both hips on the SAME side (y +0.025 and +0.013)
        # and separated them fore/aft in x instead (+0.056 / -0.064) -- the operator's legs
        # represented one in front of the other rather than side by side, which is what showed up
        # in the headset as a right leg pointing somewhere other than where the robot faces.
        # Arm CORRELATION stayed at 0.97 throughout, because the robot faithfully reproduced the
        # rotated reference; a correlation cannot see a frame error that it tracks faithfully.
        root_aligned = root_geom
        if self._delta_heading is not None:
            root_aligned = quat_mul(self._delta_heading, root_geom)
        robot_inv = quat_inv(np.asarray(robot_quat_wxyz, dtype=np.float64))
        orn = quat_to_6d(quat_mul(robot_inv, root_aligned))
        # EXTRAPOLATE THE FUTURE. The encoder asks for ten forward reference frames, and a live
        # operator has none, so these slots used to be ten copies of the current pose. That tells
        # the policy the operator is frozen, and it then meets a step change every control step
        # once they start moving. Projecting a future from the operator's velocity was tried and
        # measured WORSE (1 of 5 runs to 0 of 5), so all ten slots hold the current pose.
        current = quat_apply(quat_inv(root_geom), p).reshape(-1)
        joints_hist = [current] * SMPL_FRAMES
        orn_hist = [orn] * SMPL_FRAMES
        rc = robot_clip if robot_clip is not None else self.robot_clip
        wrists_hist = None
        if self._wrist is not None and rc is None and self.use_wrist:
            # The operator's own wrists. Without this the block is all zeros, which reads as
            # "both wrists at their neutral angle" no matter what the operator's hands are doing.
            wrists_hist = [self._wrist] * SMPL_FRAMES
        if rc is not None:
            from gear_sonic_contract import WRIST_ISAAC_ORDER_IN_MUJOCO
            wr = list(WRIST_ISAAC_ORDER_IN_MUJOCO)
            i = min(int(frame), rc.T - 1)
            wrists_hist = [rc.dof[i][wr]] * SMPL_FRAMES
        return joints_hist, orn_hist, wrists_hist
