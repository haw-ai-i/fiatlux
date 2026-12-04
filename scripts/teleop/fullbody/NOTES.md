# Whole-body control: what was measured, and what it cost to find out

The README covers how the pipeline works and how to run it. This file is the record behind it --
why the code is shaped the way it is, which hypotheses were wrong, and the numbers that settled
them. Read it before "fixing" anything that looks odd: most of what looks odd here is load-bearing.

## Findings, in the order they were established

### The contract had two real faults

Both were confirmed against NVIDIA's deploy source, not inferred.

**Joint order.** Every vector crossing the ONNX boundary is in Isaac Lab's breadth-first order,
while the per-joint constants and the motion clips are in URDF limb-sequential order. Their deploy
loop converts on both sides and we did not, so knee commands were landing on waist joints.

**Root quaternion.** The clips store `root_rot` as xyzw, not wxyz. Read as wxyz the torso's up-axis
averages +0.01 against world Z over a 0.77 m-high walking clip; read as xyzw it averages +0.998.

With both fixed a free-base rollout went from falling at 0.24 s to walking for 12 to 40 s.

A note on method: the permutation was shipped inverted first, and the round-trip test passed anyway
-- a permutation and its inverse round-trip identically. The check is now directional, asserting
that permuting the URDF-ordered joint names reproduces the order the live articulation reports.

### Mode 2 is the whole-body path, and Pico maps onto it exactly

Pico's body joint enum *is* the SMPL 24-joint skeleton, same joints in the same order, so the
correspondence is the identity and there is no retarget. Mode 1 takes only the head and two hands
and pulls the whole lower body from a canned clip, so it cannot be whole-body control however many
trackers are worn.

Frame conventions were measured rather than assumed. The stored skeleton turns with the body
(correlating the hip axis against root yaw gives r = +1.000, both drifting a full turn together),
is anchored at the pelvis (joint 0 constant to machine precision over all 2002 frames) and is
Z-up (head minus mid-foot is 1.53 m along +Z). The clip's `transl` array is Y-up in the same file;
do not mix them.

Blanking every robot-clip block so only the skeleton drives still completed a full 40 s clip at
0.51 rad, which is what shows the skeleton path carries the signal on its own.

### Losing the lookahead is survivable

The encoder wants ten forward reference frames and a live operator has no future, so the current
pose fills all ten. Two of three seeds still completed the clip that way.

### Pico conventions: two faults, both found by capture-and-measure

Neither was findable by reading names or docs; both came from recording 600 frames of a real
operator (`wbc_stage.py --capture`) and measuring. Debug live tracker conventions this way rather
than on a person in a headset -- it took twenty minutes against most of a day of guessing.

**Pico labels LEFT and RIGHT as the opposite sides to SMPL.** Every limb target went to the wrong
side, so the robot was asked to stand with its legs crossed and went down the moment driving began.

Positions alone CANNOT distinguish this from a mirrored coordinate frame -- on a bilaterally
symmetric skeleton the two are identical. The orientations can: a quaternion is a proper rotation
and cannot encode a reflection. The operator's and the clip's pelvis frames agree to within a
couple of degrees while their hip axes point opposite ways, which only happens if the labels are
wrong. That distinction decides the fix: negating an axis would make the positions look right
while silently leaving every joint's orientation inconsistent with them.

**The root frame must come from the skeleton's geometry, not the pelvis quaternion.** The
reference clip's stored root IS the frame built from its own joints -- the rotation between them is
the identity to within body sway (2.5-12.6 deg). Deriving Pico's root any other way adds a spurious
rotation: taking the pelvis quaternion and applying SMPL's rest correction gave an upright,
correctly-headed torso that nonetheless permuted the axes, so reaching an arm forward moved it
backward and the legs faced sideways.

Two things that are NOT problems, contrary to earlier guesses in this file: the operator's stature
(1.53 m) and total bone length are within 0.4% of the reference actor, so scaling is unnecessary
and is off by default; and the rest correction is genuinely needed for the CLIP, whose root is an
SMPL axis-angle parameter.

The clip itself is self-consistent and needs no swap: its SMPL skeleton agrees with its own
retargeted robot clip at corr +0.99 on the legs, checked against joint NAMES rather than against
the other skeleton. `synth_v3_from_clip` therefore pre-swaps, so the synthetic path is a faithful
emulation of Pico rather than correct data fed through a swap it never needed.

### How well does it actually track?

"It stands" is not "it tracks", and conflating them cost an evening. Measured limb by limb, in
lockstep (one reference frame per control step) and with both sides expressed in the same frame:

| Limb | Correlation |
| --- | --- |
| Wrists | 0.88 / 0.94 |
| Elbows | 0.60 / 0.83 |
| Left knee, ankle | 0.48, 0.45 |
| Right knee, ankle | 0.06, 0.13 |

Ranges match within ~10%, so the robot is neither over- nor under-reaching. **Arms track well;
legs only partially, and asymmetrically.** That is the open question for whole-body mirroring.

Two measurement traps, both of which produced confident nonsense before being caught:

* comparing a CANONICALISED reference against WORLD-frame robot links measures the robot's heading,
  not its tracking, and flips sign as it turns (readings of -0.6, "mirrored").
* correlating while the reference advances faster than one frame per control step measures
  progressive phase drift; the giveaway is that the best lag sits at the search boundary.

### The scene is the cost, so motion mirroring runs on a bare stage

This is the finding that unblocks moving the robot in your own motion. Timing a bare G1 on a
ground plane against the full task scene, at the benchmark's own 8 solver iterations:

| Setup | Physics substep |
| --- | --- |
| Full task scene | 31.4 ms |
| Bare robot on a ground plane | 6.2 ms |

The scene is 5x the cost. Not the robot, and not the solver -- on a bare stage the iteration count
barely registers (6.2 ms at 8 iterations, 5.1 ms at 1), which is the opposite of the task scene
where halving iterations halved the step. The task scene's collision geometry is generating the
contact work that the solver then pays for per iteration.

The bare-stage driver drops the scene and keeps the control path identical. Measured end to end with the
policy in the loop and a synthetic tracker feed:

| Driver | Real time | Outcome |
| --- | --- | --- |
| `wbc_teleop.py`, task scene | 11% | falls in ~4 s |
| bare stage | 67% | upright for a full 40 s run, still tracking |

At 67% the operator moves at about two-thirds of natural speed. Physics fidelity on the SOLVER is
untouched: no iterations were traded for this.

Where the control step actually goes, profiled end to end. An earlier claim in this file that ~18 ms
was Python overhead was WRONG -- poll, terms, encode, write and bookkeeping together come to ~1 ms:

| Part | Cost | Share |
| --- | --- | --- |
| Physics | 21.7 ms | 73% |
| Policy (two ONNX models) | 7.2 ms | 24% |
| Everything else | 1.0 ms | 3% |

Two levers got it from 40% to 67%, both now defaults:

* **10 ms physics timestep instead of 5 ms**, halving substeps per control step: 36% -> 55%. This
  is the one real trade, 100 Hz integration instead of 200 Hz, and it is why it is a flag.
* **Reusing the encoder token every second step**: 55% -> 67%. The encoder summarises the
  REFERENCE, which from a live body barely changes in 20 ms, while the decoder still runs every
  step against fresh proprioception -- so this costs reference latency, not control rate.

Note physics costs ~10 ms per substep with the robot moving and in contact, roughly double the
6.2 ms measured on a static robot; contact work is the difference.

### The blocker on task scenes: sim rate

The sim runs at about 11 to 15% of real time while the tracker streams in wall-clock, so a live
body delivers roughly **six frames of human motion per simulated control step** (measured: 1478
body frames over 250 steps). That is a six-times-speed walk and the robot falls in about four
seconds. Feeding the same data at a rate matched to the sim keeps it upright at 0.77 m, which pins
the cause on the rate rather than the adapter or the conventions.

Where the time goes, per control step:

| Component | Cost |
| --- | --- |
| Simulator step | 127.5 ms |
| Policy, two ONNX models | 6.9 ms |
| Building the reference | 0.17 ms |
| Reading state back | 0.10 ms |

The driver is not the problem. Physics is 87 to 96% of the step, at roughly 31 ms per substep with
four substeps per control step.

Levers tested:

| Configuration | Control step | Real time |
| --- | --- | --- |
| Baseline, 8 position iterations | 130.5 ms | 15% |
| Cameras off | 139.6 ms | 14% |
| 4 position iterations | 64.7 ms | 31% |
| 2 position iterations | 67.3 ms | 30% |

Turning the camera pipeline off does nothing; solver position iterations are the whole story.
Halving them doubles throughput and there is no further gain below four. That is 2x against a 6x
problem, and it may trade contact fidelity, so it is behind `--pos-iters` rather than on by
default. Three seeds at four iterations fell at 19.2, 15.2 and 24.8 s against a baseline of 13.2,
21.5 and 40.0 s: indistinguishable at that sample size given the variance, so **fidelity is
untested, not confirmed**.

Two dead ends worth not repeating:

* A slew limit on the reference makes it worse, not better. Capping the per-step jump at 60 mm
  (the clip's 95th percentile is 53.5 mm) made it fall at 1.2 s, sooner than uncapped: the
  reference stays about 2.6x too fast and freezes mid-stride, and a held single-support pose
  topples. Off by default.
* Moving the single `command_z` term to the slot the training tokenizer lists it in took the
  rollout from 12 to 23 s down to 0.6 to 0.7 s on all three seeds. Both root-height terms belong
  together, right after the command block.

### Climbing: how far it got, and the exact wall it hit

Driving the climb directly, with no policy and no operator. That driver is archived outside the
repo; what follows is what it established.

**The tread heights this was built on were wrong, and were re-measured on 2026-09-12** from the
asset itself -- every up-facing triangle in the ladder's collision mesh, clustered by height:

| surface | height | rise | depth |
|---|---|---|---|
| step 1 | 0.236 m | 236 mm | -- |
| step 2 | 0.470 m | 234 mm | 64 mm |
| step 3 | 0.705 m | 235 mm | 64 mm |
| step 4 | 0.940 m | 235 mm | 64 mm |
| top platform | 1.150 m | 210 mm | 374 mm |

The old constant began at 0.474 -- the SECOND step -- so the climb put its first foot 474 mm up
while a 236 mm step sat unused beneath it, and its third entry was 18 mm out (0.687 for 0.705),
which made the rises look irregular when they are uniform at 235 mm. The y values reproduced the
old ones to within 10 mm, which is what confirms this is the same frame convention and that the
differences are corrections rather than a different measurement.

This matters because the measured step ceiling under whole-body teleop is ~280 mm (see the step
sweep below), so EVERY rise on this ladder is within range -- including the first, which was the
one being skipped. Height was never the blocker. Tread DEPTH is: 64 mm against 63 mm of measured
foot-placement scatter.

**The policy cannot climb, and this is not a tuning question.** GEAR-SONIC's leg tracking error is
0.36 rad median and 0.72 rad at the 90th percentile. Through ~0.35 m leg segments that is roughly
250 mm of foot placement error, against treads under 100 mm deep. No reference motion, however well
authored, survives being executed by something that misses by 250 mm. That is why this is joint
control rather than motion tracking.

**Measured ladder geometry** (probe cubes dropped on the collision mesh; the asset's own notes are
wrong about which way the steps face). Ladder base_link frame:

| Surface | Height | Tread |
| --- | --- | --- |
| Step 1 | 0.474 m | y = -0.30 |
| Step 2 | 0.687 m | y = -0.20 |
| Step 3 | 0.944 m | y = -0.125 |
| Platform | 1.152 m | y = -0.05 .. +0.25 |

Rises of 0.21-0.26 m onto treads under 0.10 m deep: steep stairs rather than a vertical ladder.
All four surfaces ARE solid -- an earlier reading that the platform had no collider was an artifact
of the dynamic ladder being shoved by the probes themselves.

**ONE FOOT ON THE LADDER.** `--stage step1` puts the left foot on step 1 and the robot stays up.
Before the press-up work it was 4 of 4 seeds (113 / 59 / 68 / 111 mm from the tread centre). After
the ankle and CoM changes it is **2 of 3 and marginal** -- seeds 1 and 3 land on the step at 103
and 80 mm, seed 2 ends 15 mm BELOW the tread surface, i.e. hanging off the edge. The foot arrives
at the lip rather than the middle, so small changes flip it. Treat this as "usually works" and fix
the landing accuracy before building on it. Three ingredients were all necessary:

* **the hands take load on step 2** (`--stage hands`). Legs alone stall ~300 mm short with the
  swing knee, both swing ankles and the support hip roll at their limits.
* **the waist leans forward** ~0.45 rad. Standing bolt upright, neither the hands nor the swing
  foot ever come over the ladder.
* **the swing target is world-referenced**, re-evaluated against the live pelvis every step. A
  delta fixed at keyframe time cannot span a standoff the pelvis keeps changing.

**Where it stops: the press-up.** Transferring weight onto the raised foot and standing up on it
does not work. Best so far raises the pelvis ~0.07 m of the ~0.25 m needed. Three formulations
were tried:

| Press-up formulation | Pelvis rise | What went wrong |
| --- | --- | --- |
| Drive the planted foot further below the pelvis | 0.04 m | lead foot slid off the step (0.52 -> 0.38 m); a sub-100 mm tread will not tolerate the foot being pushed around on it |
| Pin the lead foot, push off the trailing leg | ~0.00 m | trailing-leg target ran away to 800 mm outside its reach, because an open-loop delta keeps receding when the body does not respond |
| Ramp a commanded pelvis height in WORLD coordinates | 0.00 m | the height cancelled algebraically: `P_desired + (F - P_desired)` is just `F`, so it commanded no rise at all. The lead knee sat fully flexed at 2.5 rad while the CoM never left 0.62 m |
| Same, but as a PELVIS-FRAME offset | 0.025 m | finally a real command, but the ankles saturated (below) and the CoM drifted 122 -> 153 mm AWAY from the support foot |
| Ankles removed from the position solve | 0.025 m | the position solver had been spending the ankle's range on placement and pinning it, while the knee sat free at 16 Nm of a 139 Nm limit. Real fix, necessary but not sufficient |
| Proportional CoM feedback on the commanded pelvis | ~0.00 m | CoM centring works beautifully: 119 mm -> 7 mm over the support foot. But the lead foot ends up hanging off the tread's front edge, 40 mm below the surface |

Three things in that list are genuine fixes worth keeping: the pelvis-frame formulation (a world
point loses the height intent), the ankles being commanded to level the sole rather than being
handed to the position solver, and CoM feedback. The clamp also belongs on the PELVIS, not the foot
target -- shortening the foot target when the leg over-extends drags it straight off the tread.

**What is still missing.** The lead foot will not stay on a sub-100 mm tread through the weight
shift. Every formulation that moves the body also moves the foot, because a position-controlled
leg has no notion of "this contact is load-bearing and must not slide". That needs contact-aware
control -- hold the stance foot by its contact constraint while the body moves against it -- which
is a different controller, not another keyframe.

**What it would take.** Contact-aware stance control, so the planted foot is held by its contact
rather than by a position target that any body motion drags around. CoM tracking is now solved
(7 mm) and the ankle fault is fixed, so that contact constraint is the one remaining piece.
Quasi-static keyframes get the foot placed but cannot perform a 0.25 m single-leg press.

Four bugs were found and fixed along the way, each worth not repeating:

* IK that iterates to convergence must not write hypothetical poses into the articulation to get
  forward kinematics. It teleports the robot mid-control-step: the pelvis froze at a constant
  height and feet climbed to 1.07 m, and because the writes also left body poses stale the error
  never updated and the loop drove one direction into the joint limits. One resolved-rate step per
  control step from the true state, with the keyframes moving slowly, needs no writes at all.
* Foot targets belong in a heading-aligned frame, not the pelvis body frame. In the body frame a
  pelvis tilt swings the feet through the world, so merely standing still drifted them (214 mm of
  error, feet climbing to 0.19 m).
* For a FLOATING base the Jacobian row is the body index; only a fixed base drops the root and
  needs index-1. Using the fixed-base convention read a different body's Jacobian and drove the
  legs backwards -- the knee was commanded from 0.55 to 1.50 rad, shortening the leg when it needed
  to extend, and the robot squatted to the floor while tracking its wrong command perfectly at
  2.5 Nm.
* Read the stance AFTER the robot settles. Reading it straight after writing a pose gives body
  positions from the pose that was there before, so the captured target asked for 68 mm more leg
  than the robot has and the IK pulled against its own limit for the whole run.

Note the standing position must be derived from the tread-facing side of the ladder: subtracting
the standoff instead of adding it put the robot behind the ladder facing away, and every forward
reach went into empty air.

### The ladder gets knocked over

Aiming the walk at the ladder (`--at-ladder`) and letting the robot reach it, the ladder moved
1037 mm, 128 mm and 646 mm across three seeds. The robot walks into it and shoves it rather than
climbing. The ladder is free-standing, so before climbing can be attempted at all it has to be
stabilised -- see the `FIATLUX_COUPLE_LADDER` toggle on the S01 config, and the note that a
PhysX weld was previously blocked.

## Run-to-run variance

Outcomes on identical settings ranged from 0.8 s to a full 40 s clip. Three seeds cannot separate
two configurations here; roughly eight per arm would be needed. Several apparent effects in this
work dissolved once that was accounted for, so treat any three-seed comparison as a smoke test
rather than a result.

## The measuring instrument, and what it was getting wrong

Several conclusions in the section above were drawn through a harness that was quietly broken.
Both defects are fixed; the corrections they force are listed at the end of this section.

**The replay path went through a UDP socket that dropped almost everything.** The feeder ran at
120 Hz while the driver consumed one frame per control step at 50 Hz, and slower still in wall
clock. The kernel's receive buffer holds roughly 140 of these 1.5 KB datagrams, so it filled
during the clip's still prologue and every later frame was discarded. The driver then replayed
that prologue and stalled -- which reads exactly like a motionless operator and a robot standing
politely still. That is the "0 mm operator range" that appeared on every limb while an offline
check showed the reference travelling 1244 mm at the wrist.

**`--port` defaulted to 47901, the port a live VR session binds.** Any measurement run started
while a session was up contended with it for the operator stream.

Both are gone: `--replay-file` reads frames straight from a capture, exactly one per control step,
and binds no socket at all. Measurement must not share a transport with the thing it measures.

**A measurement is uninterpretable without its baseline.** An SMPL joint and a G1 link origin are
different physical points, so the reference and the robot never coincide even under perfect
tracking. `--clip-reference` drives the identical path from the SMPL clip -- a reference the policy
demonstrably tracks -- and scores **124 mm** mean limb error. Against that, the operator's 162 mm
is close to the floor, not a failure. Per limb:

| limb | clip (baseline) | operator |
|---|---|---|
| arms | 121-159 mm | 111-199 mm -- at baseline |
| ankles | 164-168 mm | 168-191 mm -- at baseline |
| knees | 49-56 mm | 134-188 mm -- **3x baseline** |

So the arms track and the knees do not. The knee gap is not a bad reference: pinning the reference
legs to the clip actor's own standing stance moved it by 4 mm (134->138, 188->191). The reference
legs were already nearly static; the robot's knees swing 175-182 mm while the operator stands
still, which is the policy balancing on its own, and matches "the leg doesnt match its walking on
its own" from VR.

**Corrections this forces to claims made earlier in this document:**

* The arm-raise capture does **not** topple the robot. Replayed cleanly it stands for the full
  10 s at 0.75-0.76 m, and tracks the raised arm at **+0.97** correlation with 96% of the
  commanded travel (745 mm robot against 717 mm reference). The earlier "falls 2/2" was the
  broken transport.
* The mode-2 encoder ignores the anchor-rotation and reference-height blocks entirely (see below),
  so the stability those were credited with cannot have come from them.

## Scope: whole-body only

This work is NVIDIA's WHOLE-BODY VR interface -- headset plus ankle motion trackers, all 24 SMPL
joints, encoder mode 2 -- and nothing else. Their other interface, 3-point (head and both wrists,
no ankle trackers, encoder mode 1), is ported in `gear_sonic_pico3pt.py` and `gear_sonic_zmq.py` but
not wired into either driver: in that mode a kinematic planner
generates the lower body, so the operator cannot drive the legs at all, which is the one thing
this work exists to do. The mode-1 columns in the block table below are kept because they are
measurements of the shipped network, not because that path is used here.

## Which encoder blocks each mode actually reads

Measured against the shipped ONNX by perturbing one block at a time and watching the 64-dim token
move -- not read off their source. `ENCODER_BLOCKS_BY_MODE` in the contract records it and
`probe_encoder_blocks()` reproduces it; a test asserts the map still describes the network.

| block | g1 | teleop | smpl |
|---|---|---|---|
| `command_multi_future_nonflat` | 0.875 | -- | -- |
| `command_z_multi_future_nonflat` | -- | -- | -- |
| `command_z` | -- | -- | -- |
| `motion_anchor_ori_b_mf_nonflat` | 0.562 | 0.625 | -- |
| `command_multi_future_lower_body` | 0.062 | 0.438 | -- |
| `vr_3point_local_target` | -- | 1.250 | -- |
| `vr_3point_local_orn_target` | -- | 1.938 | -- |
| `motion_anchor_ori_b` | -- | 0.375 | -- |
| `smpl_joints_multi_future_local_nonflat` | -- | -- | 0.938 |
| `smpl_root_ori_b_multi_future` | -- | -- | 0.250 |
| `joint_pos_multi_future_wrist_for_smpl` | -- | -- | 0.125 |

The encoder gathers by mode, so a block that matters in one mode is dead weight in another and
writing a better value into a dead block does nothing whatsoever. Two consequences:

* **Both `command_z` blocks are ignored in every mode.** The reference root height does not reach
  the policy here at all. The regression once blamed on moving `command_z` was really the one-slot
  shift it inflicted on the blocks after it.
* **Mode 2 is driven by three blocks and nothing else**: the skeleton, its root orientation, and
  the wrist joint positions. If the operator's pose is not in those, the policy cannot see it.
  Wiring a standing lower-body command into mode 2 produced bit-identical output, as it must.

## The 6D rotation layout: two vendor sources disagree

`quat_to_6d` packs the first two columns of the rotation matrix, flattened **row-wise**:
`[R00,R01, R10,R11, R20,R21]`. This cannot be settled by reading their code, because their two
sources say different things:

* `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref.cpp` builds `motion_anchor_ori_b` as
  `{m[0][0], m[0][1], m[1][0], m[1][1], m[2][0], m[2][1]}`, commented "flatten ROW-WISE".
* `gear_sonic/utils/data_collection/transforms.py::quat_to_rot6d` does
  `rot_mat[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)` -- column after column.

The deploy reference is authoritative for the shipped ONNX, and the sim settles it decisively:
switching to the transforms.py layout drops the pelvis from 0.75 m to **0.17 m** within five
seconds and takes wrist tracking from **+0.97 to -0.21**. The two layouts share only element 0,
so the failure mode is not a slightly wrong rotation but a degenerate one -- near the identity the
"columns" come out nearly parallel, the same axis twice.

This was nearly locked in backwards. `transforms.py` looks authoritative, the change looked
principled, and a regression test pinning it was written and passing before the sim rejected it.
The test now pins the deploy convention and a second test asserts the two layouts still differ,
so that if they are ever reconciled upstream this note is flagged as stale.

## The VR session: four faults found by driving it, not by reading it

Each of these was invisible to the offline harness and obvious within seconds in the headset.
They are listed in the order an operator hits them.

**Reset did nothing useful, and quietly made things worse.** Three separate faults in one handler:
the Reset button in the headset's teleop menu publishes `reset` on the XR message bus as a
`teleop_command` event, and Isaac Lab's `OpenXRDevice` is what normally listens -- but this driver
runs its own body-tracking pipeline and never creates one, so the button published into a void.
The handler also only re-ran calibration: it never stood the robot up, which is the entire reason
an operator reaches for reset. And it called `calibrate()` at the instant the trigger fired, so
the hands-overhead gesture captured an ARMS-UP pose as the operator's neutral -- the documented
failure from clip frame 0, where every later arm raise stacks on a raised reference. Reset is now
two phases (stand up immediately, then wait for arms down before taking the neutral), clears the
policy's history so a fall's velocities are not re-fed, and is reachable from the menu, the
gesture, or the file. The menu path is deliberately checked outside the body-data block: after a
bad fall the tracker often reports nothing, and that is exactly when the button is the only way
back.

**The operator faced one way and drove a robot facing another.** `set_start_heading` mapped the
operator's MOTION onto the robot's heading, but the XR anchor was created with identity
orientation and only ever had its POSITION updated, so the operator's physical forward always
mapped to world +X. The anchor now takes the same heading delta the reference does. Two rotations
that must be equal were being computed in only one place.

A second, fixed term sits on top: the XR stage's forward and the body tracker's root forward are
ANTIPARALLEL. Aligning yaw alone put the operator on the far side of the robot looking at its
front -- "I face the robot and the robot faces me" -- so `--anchor-yaw` defaults to 180. That was
established in the headset; the geometry only confirms it afterwards (at anchor yaw A the operator
stands at `robot - 0.8*(cos A, sin A)` facing A, so A = 180 is nose to nose and A = 0 is behind).

**The legs were canonicalised in the wrong frame.** `terms()` built one root and used it for two
different jobs:

```python
root = quat_mul(self._delta_heading, root)          # heading-aligned
orn  = quat_to_6d(quat_mul(robot_inv, root))        # correct -- facing belongs here
joints_hist.append(quat_apply(quat_inv(root), pk))  # WRONG -- spurious inv(delta) on positions
```

`_root_from_positions` defines its "left" AS the hip-to-hip direction, so canonicalising positions
by the geometric root puts the hips on +/-y by construction. Canonicalising by the ALIGNED root
multiplies in an extra inv(delta) -- measured at +85 deg, which put both hips on the same side
(y +0.025 and +0.013) and separated them fore/aft instead (x +0.056 / -0.064). The operator's legs
were represented one in front of the other rather than side by side. After the fix the hips sit
+0.121 m apart in y and 0.000 in x, and in sim the right foot went from 38 deg off the torso to
14 deg, with ankle_pitch asymmetry falling from 0.449 rad to 0.028.

This one hid behind a good number: arm correlation stayed at **0.97** throughout, because the
robot faithfully reproduced a rotated reference. A correlation cannot see a frame error that it
tracks faithfully -- which is the likeliest reason leg tracking has read 0.06-0.48 all along.

**The neutral offset mixed two frames.** It mapped the operator's rest pose onto the clip actor's
standing pose, but the clip neutral is stored in the CLIP's own world frame with the actor's
facing baked in, while the operator's pose is in the TRACKER's frame. Adding them is not a
transform. The frame it used also comes from a WALKING clip, so even its quietest frame has the
actor's arms mid-swing. Measured cost: wrists 69 mm apart fore/aft and 86 mm apart in drop,
against 7 mm and 35 mm for the operator's own pose straight through.

Mirror-averaging the neutral was tried first and rejected by measurement: it collapsed the arms
inward (lateral +0.050 / -0.019 against +0.350 / -0.376), because mirroring in y is meaningless
for a pose whose left-right axis is not y. That is what identified the frame mix. The offset is
now opt-in (`--neutral-offset`, default off) and the operator's own pose drives the reference.

Limb symmetry on the standing capture afterwards, everything under 0.08 rad but one:

```
hip_yaw_joint        L -0.007  R -0.185   |L|-|R| 0.178 rad  <-- the one left
shoulder_roll_joint  L +0.384  R -0.354   |L|-|R| 0.030 rad
shoulder_yaw_joint   L -0.264  R +0.311   |L|-|R| 0.048 rad
elbow_joint          L +1.239  R +1.316     L-R   0.077 rad
foot heading vs pelvis:  L -1 deg   R -10 deg
```

A note on the instrument itself: roll and yaw joints are MIRRORED -- a symmetric pose gives them
opposite signs -- so the first version of this report compared L-R on them and flagged every
correct pose as asymmetric. It compares magnitudes for those now. A diagnostic that lies is worse
than no diagnostic, and this is the third time in this work that the measuring tool, not the
robot, was the thing at fault.

## How high a step can it actually make

The step sweep, driven by a real operator capture rather than a synthesised one. Heights are the
SOLE, with the box spawned in front of the robot:

| box | robot at end | sole peak | sole at end | on the box? |
|---|---|---|---|---|
| 200 mm | 0.69 m | 342 mm | 226 mm | yes |
| 250 mm | 0.69 m | 337 mm | 237 mm | yes |
| 280 mm | 0.71 m | 333 mm | 232 mm | yes |
| 320 mm | 0.67 m | 331 mm | 243 mm | no |

**The ceiling is ~280-300 mm**, and the robot stays upright at every height tested.

The operator's reference is what decides this, and it took two attempts to get one that meant
anything. A knee RAISE and a synthesised step both put the ceiling at ~190 mm; a real step -- one
with the pelvis shifting over the support foot and the torso leaning -- put it at 342 mm. The
difference is the weight transfer, and it is exactly what a scripted operator cannot invent: the
synthesised version translated only the swing leg's joints and left the pelvis and stance leg
fixed, which is not a step but a leg detaching forward, and the robot fell on it with no box in
the scene at all. That control -- same motion, no obstacle -- is what exposed the harness rather
than the robot, for the third time in this work.

Two caveats on the number. The operator's pelvis still did not rise during the step-ups (-29 to
-46 mm), so even this capture does not contain a full weight commitment and the true ceiling may
be higher. And all six left-foot reps reached 50-71 mm against the right's 311-317 mm: that is NOT
a tracking fault (the left leg's motion independent of the pelvis is 117-125 mm against the
right's 85-100 mm, both 100%% valid) but a real asymmetry in how the operator steps. A climb
alternates feet, so it matters.

## Open questions

1. Sim rate on TASK scenes. Motion mirroring is solved by using a bare stage (40% of real time),
   but anything involving the ladder or the bulbs still runs at ~11%, where a live operator must
   move at about a sixth of natural speed. The ~18 ms/step of Python overhead in the mirror loop
   is the cheapest remaining win and has not been touched.
2. Whether four solver iterations preserve contact fidelity, which needs a direct physical test
   (resting-object drift, penetration depth), not rollout survival.
3. Climbing. The policy is ruled out on precision grounds (250 mm error, sub-100 mm treads). The
   scripted controller now plants one foot on step 1 reproducibly, using the hands on step 2 and a
   waist lean. The remaining blocker is the press-up: ~0.07 m of pelvis rise against ~0.25 m
   needed. Build on the pelvis-height formulation, not on foot deltas.
4. Body scale and the pelvis rest orientation for the live adapter. Both are fixed constants and
   both need one standing frame with the headset on; `PicoSkeletonSource.calibrate` solves them.

---

# Overnight session, 2026-09-13

Work done while the operator slept, from the todo list agreed beforehand. Every item is verified by
a run, and where the claim is "this fixes X" there is a CONTROL run with the fix disabled.

## 1. Bulb-in-hand hold (`wbc_teleop.py`) -- DONE, verified with a control

Six subtasks spawn with the bulb already in the right hand (the env re-seats it on the live palm
through its `settle_bulb` event). Whole-body teleop dropped it on all of them.

The cause was not the grasp code -- `wbc_teleop.py` had NO grip handling at all. Its hand action
terms are not silenced, so they read the action vector every physics substep, and that vector was
all zeros. Zero is an open palm, so the payload was lost during the settle, before the operator has
any control (#102).

Fixed by giving the driver a REST action rather than a zero action: on tasks detected as
bulb-in-hand, the right hand's grip entry rests CLOSED (-1) and the trigger RELEASES (-1 -> +1)
instead of grasping. Detection is by the presence of the env's `settle_bulb` event, the way
sonic_teleop does it, NOT a task-name list -- the subtask set has been renumbered before and a list
would rot. The term's position in the action vector is found from the manager's own term order,
since the layout differs between dex3 and inspire and between subtasks.

Verified on S04-DescendWithBulb, 200 steps, measuring wrist-to-bulb distance out of the recorded
bag:

| run | hand-to-bulb start | end | bulb z at end |
| --- | --- | --- | --- |
| hold ON (fixed) | 219 mm | 221 mm | 0.282 -- carried |
| hold OFF (`--no-bulb-hold`, previous behaviour) | 219 mm | 357 mm | 0.100 -- on the floor |

A constant wrist-to-bulb distance is what "still held" looks like; the 219 mm offset is wrist link
to bulb, not a gap. `--no-bulb-hold` is kept as the control.

STILL OPEN from this item: reset's state writes (`write_root_pose_to_sim` +
`write_joint_state_to_sim`) teleport the hand out from under a payload held by finger contact --
measured at 0.13 m in one step in sonic_teleop, which wraps such writes in `_carry_payload()`.
Whole-body's reset does not yet, so a reset still costs the bulb.

---

## Overnight session, 2026-09-13 (continued): the todo list, then the lift-leg question

Everything below was run headless against the same recorded operator capture
(a `wbc_stage.py --capture` file from 2026-09-12, kept outside the repo) replayed over UDP, one frame per
control step, so the runs are comparable. The operator's live VR session was left untouched.

### 1. Reset now keeps what the hands are holding -- verified with a control

The open item at the end of the previous section is closed. The reset was losing the payload for
TWO reasons, and fixing only the first is not enough.

A test hook (`--reset-at STEP`, on both drivers) fires one reset at a known control step. The
operator triggers cannot be timed from a script, and the file trigger (`/tmp/wbc_recalibrate`) is
shared with any live session, so it is not safe to use for testing while someone is in a headset.

Measured on S04-DescendWithBulb, reset fired at step 30, hand-to-bulb distance out of the bag:

| reset variant | s29 | s30 | s31 | s50 | s89 | grip force after | bulb at end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain reset (control) | 244 | **413** | 401 | 1037 | 2078 | 0.0 N | floor, z 0.009 |
| carry payload only | 245 | 250 | 257 | 311 | 1271 | 13.0 N | lost at step 78 |
| carry + keep fingers | 243 | 247 | 258 | 272 | **265** | 23.0 N | still held, z 1.703 |

* **Cause one**: the state write teleports the hand and leaves the payload behind -- the 244 -> 413
  mm jump in a single step. Fixed by `_carry_payload()`, which records the payload's pose in the
  end-effector frame, performs the write, and puts the payload back at the same relative pose.
* **Cause two, which the first fix hid**: `write_joint_state_to_sim(default_joint_pos)` resets
  EVERY joint, and the default pose is an OPEN HAND. The grip force collapsed 29 N -> 4 N across
  the reset and the bulb was gone 48 steps later. Now only the 29 joints the policy drives go back
  to default; the fingers stay where they are.

Also fixed here: the bag recorded `zero_action` instead of the action actually stepped, so the
`actions` column was all zeros in every whole-body take and could not tell a closed hand from an
open one.

### 2. Recording options -- parity with sonic_teleop, including the B button

`wbc_teleop.py` gained `--record-start auto|toggle`, `--record-format hdf5|npz`, `--record-images`
+ `--images-stride`, `--no-record-video` and `--stop-on-success`; `wbc_stage.py` gained
`--record-start` and `--no-record-video`.

**B (upper face button) arms and seals a take**, which is what was asked for. A is now re-zero
only; before, A and B both meant re-zero. The button LEVEL is read every control step, so the
toggle is edge-detected -- a held button would otherwise fire fifty times a second. The controller
is polled at the TOP of the loop on both drivers, outside the body-data block: after a fall the
tracker often reports nothing, and that is exactly when the operator reaches for a button.

Verified headless: `--record-format npz` wrote `run.npz` (56 keys, actions (60,16));
`--record-images` wrote `images/ego_camera/f000000.jpg` at stride 5 (12 frames over 60 steps);
`--no-record-video` wrote no MP4; `--record-start toggle` opened no take and printed ARMED. The
edge detection itself needs a live controller and is copied from sonic's proven pattern.

`--record-settle` was NOT added: whole-body has no settle loop to record. The calibration phase
does not step physics at all, so there are no operator-free steps between the reset and the first
driven step.

### 3. Take cameras: robot-frame follow cam, and ego.mp4

The follow cam used a WORLD-fixed offset, so which way the robot faced decided whether you saw
anything. Frame 20 of a take, old versus new, same capture:

* old (`rp - (2.6, 2.2)` fixed): a uniform grey frame -- the camera is looking at a wall.
* new (offset rotated by the robot's yaw, first-order filtered at gain 0.04): the robot on the
  ladder with the wall socket in shot.

It also aims at the robot's own pelvis rather than a fixed 0.8 m world height, because on the
ladder the pelvis reaches 1.9 m.

`ego.mp4` is now written alongside `video.mp4` on task scenes -- they DO carry an `ego_camera`,
which the image-capture run confirmed. The bare stage does not and is left alone: it is the debug
surface, not the demo surface.

One shared-library fix fell out of this: `StreamingVideoRecorder` pinned the poster to frame 0
when a take was shorter than 100 frames, and frame 0 is the view from wherever the camera started
because the render lags one step behind `set_pose` -- so every short take had a blank poster. It
now keeps the poster on the newest frame until 100, then freezes.

### 4. Portable setup

* `gear_sonic_policy.py` no longer hardcodes the ONNX path: `GEAR_SONIC_RELEASE_DIR`, then
  `GR00T_WBC_DIR/gear_sonic_deploy/policy/release`, then the usual checkout location. A missing
  pair now raises a message naming the env var instead of an onnxruntime stack trace.
* `setup_sim_teleop.sh` checks the whole-body pair (`model_encoder.onnx`, `model_decoder.onnx`)
  in both `install` and `verify`. It only ever checked the Walk/Balance pair, so a green setup
  report was compatible with whole-body being unrunnable.
* `wbc_vr.sh` and `wbc_stage_vr.sh` derive the repo from their own location and honour
  `FIATLUX_WBC_REPO`, `ISAACLAB_PY`, `VR_TELEOP_ENV`, `CONDA_SH` and `OUT`. No absolute
  home-directory paths left in either.

### 5. THE LIFT-LEG QUESTION: direct foot control

The ask was: small foot motions -- up, down, forward, back -- applied directly, so a foot can be
placed on a tread without the balance controller fighting it. The same treatment that made the
wrists work.

**It works, and the limit is LOAD, not the control path.** That is the whole finding.

The route is a damped-least-squares solve of the six leg joints for a commanded Cartesian foot
offset, added to what the policy commands rather than replacing it. Three measurements built it:

1. **Is the Jacobian usable?** `root_physx_view.get_jacobians()` predicts the foot's motion to
   4-12% for the hip and knee joints. The ankle joints show a large relative error on a sub-0.5 mm
   displacement, which is expected -- the foot body IS the ankle roll link. A first check appeared
   to show 100% error; it was comparing a WORLD-frame Jacobian against a PELVIS-frame measurement,
   and stepping physics between samples so it measured the robot settling. The Jacobian is in the
   world frame; the command has to be rotated into it.
2. **What damping?** One damped step delivers 96% of a horizontal command and only 24% of a
   vertical one at lam 0.05 -- a standing leg sits near its extension singularity, so the vertical
   column of the Jacobian is small and the damping eats it. At lam 0.02 one step gives 96%
   horizontal and 77-99% vertical. Lowering it further overshoots (lam 0.005 turned a 50 mm
   command into 81 mm). Iterating four times gives 96-100% of everything but needs the kinematics
   advanced between steps, which on a live articulation means teleporting joints under a physics
   step -- rejected as too invasive. Shipped: one step, lam 0.02, dq clamped to 0.6 rad.
   Cost of a lift, measured: 30 mm costs 0.57 rad of leg travel, 50 mm costs 0.94.
3. **Loaded versus unloaded.** A 40 mm sinusoid on the left foot, 600 steps, projected onto the
   commanded direction:

   | condition | commanded | delivered | gain | corr |
   | --- | --- | --- | --- | --- |
   | feet on the ground | 80 mm p2p | 3 mm | 0.03 | +0.12 |
   | pelvis pinned, feet hanging (`--hold-base 1.5`) | 80 mm p2p | 98 mm | **1.23** | **+0.84** |

   Forward: 0.93 gain and +0.44 correlation unloaded; on the ground the measurement is drowned --
   the foot travels 1126 mm from the policy's own motion, and the correlation is -0.06.

So a free foot follows the command closely and a foot carrying the robot does not move at all.
This is physics, not tuning: a stance foot is held by the floor, and shifting its joint targets
loads the leg instead of moving the foot. The policy decides when a foot unloads, and mode 2 has
no way to ask it to.

**What shipped.** `--foot-ik` on both drivers, off by default. The offset is bounded
(`--foot-limit`, default 60 mm), has a deadband so standing still commands nothing, and is applied
ONLY to a foot that is not taking weight -- measured from a contact sensor at a 40 N threshold, not
inferred from foot height, because on a ladder both feet are on treads at different heights and
"the higher one is swinging" is wrong exactly where it matters. `--no-foot-swing-only` is the
control. The sensor is attached by the DRIVER when the flag is passed, never by the benchmark's
scene config.

Balance cost, 600 steps each on the ground: baseline, gated and ungated all stood, final pelvis z
0.67 / 0.67 / 0.66. On this capture the offset neither helped nor destabilised -- it simply had no
loaded foot to move.

One bug fell out: a contact sensor with no `filter_prim_paths_expr` has `force_matrix_w` of None,
and `object_contact_forces` returned it straight into `.sum()`. Any unfiltered sensor crashed the
recorder with "NoneType object has no attribute 'sum'". It now falls back to `net_forces_w`.

**What this means for climbing.** Placing a free foot is now possible and measured. The remaining
blocker is unchanged and is upstream of this: getting SONIC to unload the foot the operator wants
to move. Worth trying next, in the order that risks least: the offset while a hand is gripping the
ladder (the arms take load, so the policy may unload a foot on its own), and a larger
`--foot-limit` once there is a genuine swing phase to apply it in.

### Still open

* Ladder TREADS have no collision -- every foot-placement figure taken against the ladder itself
  is measuring empty space. `--step-box` is a real cuboid and is the only trustworthy surface.
* Wrist yaw (joints 21/28) does not respond; the operator said to leave it.
* Left/right foot travel asymmetry (50-71 mm against 311-317 mm) is unexplained.

### 5b. Lifting to STEP HEIGHT -- the one-shot solve superseded

Operator asked the obvious follow-up: the first tread's height is known, can the lift be set to it?
The ladder's rises are 235-240 mm (steps at z 0.47 / 0.71 / 0.94, platform 1.18 in the ladder's
base_link frame). The one-shot solve in section 5 could not get near that -- it saturated its
0.6 rad clamp at a 50 mm lift -- so raising `--foot-limit` alone does nothing.

It needed the solve to ITERATE, and the 50 Hz control loop is where the iteration goes. Three
formulations were measured, and the first two are recorded because both look right:

1. **policy target + one solve.** A proportional term against a controller that keeps commanding
   the leg back to a standing pose. A 240 mm lift stalled at 137 mm -- wherever the two balanced.
2. **policy target + accumulated solve, closed on the MEASURED foot.** Integrates, and winds up:
   the leg lags its command by 0.33 rad mean under the policy's gains, so the error never closes,
   the per-step solve stays pinned at its clamp, and every command from 60 to 240 mm ran away to
   340-480 mm.
3. **absolute leg command, iterated in COMMANDED space.** The error is measured against where the
   COMMAND puts the foot (first-order, from the same Jacobian), not where the foot actually is, so
   the loop converges and stops asking. Per-step |dq| fell from a pinned 0.080 to 0.030 mean and
   the leg's tracking error from 0.325 to 0.088 rad.

Delivered against commanded, foot free, step waveform:

| commanded | delivered | time to 90% |
| --- | --- | --- |
| 40 mm | 38 mm (96%) | 0.16 s |
| 120 mm | 161 mm (134%) | 0.64 s |
| 180 mm | 189 mm (105%) | 0.44 s |
| **240 mm** | **269 mm (112%)** | **1.04 s** |
| 280 mm | 290 mm (104%) | 0.76 s |

So a tread rise is cleared with margin, in about a second. Small motion did not regress -- the
40 mm sinusoid reads gain 0.86 / corr +0.79, against the one-shot's 1.23 / +0.84, i.e. closer to
unity with the same correlation.

On the ground, standing on both feet with the swing gate active, a 240 mm command still lifted the
foot 155 mm (64%) in the windows where it unloaded, and the robot stayed up.

`--foot-limit` now defaults to 0.25 m (one tread) instead of 0.06, and `--foot-step-clamp`
(0.08 rad) bounds how fast the leg walks to the target. While a command is held the leg is driven
ABSOLUTELY and the policy does not have it -- which is why the swing-leg gate is not optional.

### 6. Tread colliders -- and the finding they overturned

Asked for explicit colliders on the ladder's step treads, on the basis that the treads do not
collide. Built them, then found the premise was wrong.

**The treads DO collide in the shipped asset.** The "no collision" result came from a 0.10 m cube
dropped on a tread and found on the floor. The treads are only **8.5 cm deep**, so a 10 cm cube
overhangs both edges: it lands, balances, and walks off. Logging the trajectory instead of only the
final height shows exactly that -- the cube sits at the right height for over a hundred steps, then
drifts off the front. With a probe that FITS (0.06 m), all four treads hold, on the shipped asset:

| tread | top (m) | settles at | expected |
| --- | --- | --- | --- |
| 0 | 0.236 | 0.270 | 0.266 |
| 1 | 0.472 | 0.504 | 0.502 |
| 2 | 0.707 | 0.739 | 0.737 |
| 3 | 0.941 | 0.974 | 0.971 |

No tunnelling either: a 3 cm-thick foot-sized probe driven down at 0 / 2 / 4 / 8 m/s stops on the
tread every time.

**Three separate wrong answers in this investigation came from probe geometry, not the asset:**

* a 0.10 m cube on an 8.5 cm tread -- lands, then walks off (the original finding).
* a probe released with its CENTRE 2 cm above the surface, i.e. its BOTTOM 3 cm inside it --
  penetration recovery throws it clear, which reads as a violent rejection.
* six probes spawned at one point to test six speeds -- they interpenetrate and eject each other,
  which reads as tunnelling at every speed including zero.

Size a drop probe smaller than the surface, clear of it, spread multiple probes apart, and watch
the trajectory.

**There are FOUR steps, not three.** `assets.py` listed z 0.47 / 0.71 / 0.94 and omitted the bottom
one at **0.236**. Measured: tops 0.2356 / 0.4716 / 0.7065 / 0.9414 in asset cm (23.56 / 47.16 /
70.65 / 94.14), rises of 23.5, each 49.5 cm wide by 8.5 cm deep; platform top 1.152. The comment is
corrected.

**What the operator felt.** "I feel when I teleop it went through it" is not missing collision.
8.5 cm of tread against a ~22 cm G1 foot means a foot cannot rest flat on one -- it overhangs by
more than it contacts. That is the real obstacle, and it is geometric.

**What shipped anyway.** A NEW asset, never an edit of the shipped one:
`AluminumStepLadder_D01_PR_NVD_01_treads_collision.usd` plus its `_rigid` wrapper, selected by
`FIATLUX_LADDER_TREADS=1`, carrying one box collider per tread. The shipped
`..._collision.usd` was restored byte-identical from backup after the first (overwriting) attempt.
`omniverse_ladder_platform.py` gained `--name` so it can author more than the one platform box, and
its docstring carries the four measured commands. The variant is NOT needed; its only measured
advantage is at speed, where at 8 m/s the shipped colliders let a probe settle 20 mm into the tread
and the boxes hold it exactly on top. Off by default.
