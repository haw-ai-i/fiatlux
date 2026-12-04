# Whole-body VR teleoperation

An operator wearing a Pico headset and ankle motion trackers drives the G1's whole body -- torso,
arms and legs together -- through NVIDIA's released GEAR-SONIC policy.

The policy is theirs, unmodified: we load `model_encoder.onnx` and `model_decoder.onnx` from
`GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/` and never import their Python. What is
implemented here is the observation contract and the Isaac Lab integration, their published
runtime being MuJoCo.

`scripts/teleop/sonic_teleop.py` is untouched and still works. It drives the arms by wrist IK with
SONIC handling only the legs -- a different control path, whose rail-hand and grasp behaviour does
not carry over.

## How it works

```
  operator (headset + ankle trackers)
      |   OpenXR XR_BD_body_tracking
  body_bridge.py                      [vr_teleop env]
      |   UDP: "v3 <t> (x y z qx qy qz qw valid) x24"  +  "grip <L> <R>"
  wbc_teleop.py :: BodyStream         [sim env]
      |   newest frame each control step
  gear_sonic_pico.py
      |   Unity->robot axes, pelvis-relative, canonicalised by the skeleton's own root
      |   smpl_joints 720 (10x24x3) | smpl_root_ori 60 (10x6D) | wrists 60
  gear_sonic_policy.py
      |   encoder 1762 -> token 64 -> decoder 994 -> 29 actions
  the G1
```

Encoder **mode 2** ("smpl"): all 24 of the operator's joints, legs included. NVIDIA's other
interface, 3-point (mode 1), generates the lower body from a kinematic planner and cannot drive the
legs at all, so it is not used here.

The files, in the order data flows through them:

| File | What it does |
| --- | --- |
| `body_bridge.py` | headset and ankle trackers to UDP: all 24 joints plus both triggers |
| `gear_sonic_pico.py` | that skeleton into the mode-2 reference blocks |
| `gear_sonic_policy.py` | runs the two ONNX models; owns the robot-state history |
| `gear_sonic_contract.py` | the I/O contract: block layout, both joint orders, blocks read per mode. Run it directly (`python gear_sonic_contract.py`) to assert the layout against the shipped ONNX |
| `gear_sonic_clip.py` | quaternion and 6D helpers shared by `pico` and `smpl` |
| `gear_sonic_smpl.py` | the same reference from a stored clip |
| `wbc_teleop.py` | the live driver on a FIATLUX task scene |
| `wbc_stage.py` | the same control path on a bare stage (ground, robot, optionally the ladder): the fast surface for tracker and policy tests, with capture, replay and measurement hooks |
| `wbc_vr.sh`, `wbc_stage_vr.sh` | launchers for the two drivers: CloudXR runtime, body bridge, then the sim |
| `gear_sonic_pico3pt.py`, `gear_sonic_zmq.py` | NVIDIA's other interface, 3-point (encoder mode 1): a port of their head-and-wrists extraction, and a subscriber for their own Pico server's ZMQ feed. Neither is wired into a driver -- in mode 1 a planner generates the legs |
| `test_gear_sonic_contract.py` | pins the conventions that fail silently (joint order, 6D rotation layout, blocks read per mode); run it with `pytest` before changing the contract, clip or policy files |

Two Python envs are involved: `isaacteleop` lives in the `vr_teleop` conda env, the simulator in
the repo's own env (`.venv`, built by `scripts/teleop/setup_sim_teleop.sh`; `SIM_PYTHON` points at
another one). The launcher starts both.

## What you need first

* **The policy.** A checkout of NVIDIA's `GR00T-WholeBodyControl` holding the GEAR-SONIC release
  (`nvidia/GEAR-SONIC` on Hugging Face; that checkout's `download_from_hf.py` fetches it into
  `gear_sonic_deploy/policy/release/`). It is looked for beside this repo; `GR00T_WBC_DIR` points
  somewhere else, and `GEAR_SONIC_RELEASE_DIR` names the folder with the two ONNX files directly.
  `python scripts/teleop/fullbody/gear_sonic_contract.py` asserts the layout against them.
* **Body tracking switched on in the CloudXR web client.** It ships off, and with it off the
  runtime serves a placeholder skeleton -- every joint identical, 0 of 24 usable. The launchers
  flip the switch in `~/.cloudxr/static-client/bundle.js` (`CXR_CLIENT_JS` overrides the path) and
  say so on start.
* **An immersive session.** Body data flows only once the headset is connected and the sim is
  rendering to it; before that the bridge reports the skeleton as inactive.

## Running it

```
scripts/teleop/fullbody/wbc_vr.sh [S01..S12] [seed]
```

It starts a fresh CloudXR runtime, starts `body_bridge.py --skeleton`, and runs the driver. It
prints a URL: connect the Pico to it, then **stand still facing the direction you want the robot to
face** while it calibrates.

All twelve subtasks have teleop twins and all twelve run:

| | subtask | | subtask |
| --- | --- | --- | --- |
| `S01` | MoveLadder | `S07` | ApproachNewBulb |
| `S02` | ClimbLadder | `S08` | GrabNewBulb |
| `S03` | RemoveOldBulb | `S09` | CarryBulbToLadder |
| `S04` | DescendWithBulb | `S10` | ClimbWithBulb |
| `S05` | CarryBulbToDisposal | `S11` | ScrewInBulb |
| `S06` | DisposeBulb | `S12` | ClimbDown |

A full task id works too, so anything registered runs without editing the launcher:

```
scripts/teleop/fullbody/wbc_vr.sh FIATLUX-S05-CarryBulbToDisposal-Teleop-v0 3
```

Or directly, which is what the launcher does after starting the runtime and the bridge:

```
python scripts/teleop/fullbody/wbc_teleop.py --task FIATLUX-S02-ClimbLadder-Teleop-v0 --seed 1
```

### In the headset

* **Both triggers** drive the Dex3 hands, blended open to grasp. They move only the fingers, so
  grasping cannot disturb balance. On the legs that start with the bulb already in hand the
  trigger *releases* instead, so one control always means "do what the task needs".
* **B** (the upper face button) starts a take and presses again to seal it.
* **A** re-zeros to your current pose, the same as the overhead-hands gesture.
* **Reset**: the Reset button in the teleop menu, or hold **both hands overhead** for about half a
  second. It stands the robot up, clears the policy's history, then waits for your arms to come
  down before taking the new neutral -- calibrating with your hands up captures an arms-up pose as
  your neutral, which topples the robot on every later arm raise. A reset keeps whatever the hands
  are holding: the payload rides with the hand and the fingers are left where they were.

### Recording a take

`--record` writes one folder per take -- `epNN_score0.87/` -- holding the scored bag (`run.h5`),
`meta.json` with the task's score and the commit that produced it, `video.mp4` from a follow cam
that stays over the robot's shoulder however it turns, `ego.mp4` from the robot's own head camera,
the operator's skeleton for that take, and a trace. A take seals the moment it stops, so a good one
is shareable immediately and a bad one is deleted on its own.

| | |
| --- | --- |
| `--record-start toggle` | start with recording OFF and arm it with **B**, so the take holds no calibration or walk-in |
| `--stop-on-success` | seal the take when the success gate fires (on by default; running past it appends a failed second episode and halves the score) |
| `--record-images` / `--images-stride N` | the scene's own cameras as JPEGs, indexed to line up 1:1 with bag rows |
| `--record-format npz` | a flat numpy archive instead of HDF5 |
| `--no-record-video` | data only; rendering costs sim speed |
| `--record-fps N` | video rate (default 25; the control loop is 50 Hz) |


### Direct foot control (`wbc_stage.py --foot-ik`, off by default)

This is on the bare-stage driver only; `wbc_teleop.py` does not have the flag.

The encoder is the intended route for the operator's legs, and for SMALL foot motions it does not
work: a foot jitters 31-83 mm keeping balance, so a 20-50 mm foot command sits about 10:1 under
the robot's own noise. `--foot-ik` solves the six leg joints for the operator's foot displacement
and drives that leg to it -- the same treatment that made the wrists work.

The target is HELD and re-solved every control step, so the 50 Hz loop iterates the IK. That is
what makes a large lift possible: one solve linearises about a nearly straight standing leg, where
lifting is expensive (30 mm costs 0.57 rad of leg travel), but each degree of knee bend makes the
next millimetre cheaper.

**It clears a ladder tread.** The ladder's rises are 235-240 mm. Commanded lift against what the
foot delivered, foot free:

| commanded | delivered | time to 90% |
| --- | --- | --- |
| 40 mm | 38 mm (96%) | 0.1 s |
| 120 mm | 161 mm | 0.6 s |
| 180 mm | 189 mm (105%) | 0.4 s |
| **240 mm** | **269 mm (112%)** | **1.0 s** |
| 280 mm | 290 mm (104%) | 0.8 s |

Whether the foot is loaded decides everything else:

| 40 mm vertical probe | commanded | delivered | gain | correlation |
| --- | --- | --- | --- | --- |
| foot on the ground | 80 mm p2p | 3 mm | 0.03 | +0.12 |
| foot hanging free | 80 mm p2p | 69 mm | 0.86 | +0.79 |

A free foot follows; a foot carrying the robot does not move at all. That is the floor holding it,
not a tuning problem, so the offset goes only to a foot not taking weight (contact sensor, 40 N).
`--foot-limit` (default 250 mm, one tread) bounds it and a deadband means standing still commands
nothing. While a command is held the leg is driven absolutely and the policy does not have it --
which is why the swing-leg gate is not optional.

Standing on both feet on the ground, a step-height command still got the foot up 155 mm (64%) in
the windows where it unloaded, and the robot stayed up.

### Expect it to be slow

A task scene costs about 5x a bare one -- a physics substep is 31.4 ms against 6.2 ms -- so it runs
at roughly **11% of real time**. The tracker streams in wall clock while the simulation runs in sim
time, so at 11% a live body delivers about six frames of motion per control step: a six-times-speed
operator, and the robot goes down in about four seconds however well it is calibrated. Move at
about a sixth of natural speed.

## More

`NOTES.md` beside this file is the engineering record: what was measured, which hypotheses were
wrong, and the numbers that settled them. `docs/gear_sonic_mujoco_teleop_setup.md` is the runbook
for NVIDIA's own MuJoCo teleop loop, where the policy was first validated; `mujoco/` holds the two
relaunch helpers it names.

## One caveat worth knowing

Driving encoder mode 2 from a Pico is **not a vendor-validated configuration**. NVIDIA's own Pico
server feeds mode 1 (3-point, planner legs); mode 2 is documented for SMPL from a camera-based
estimator. Mode 2 is used here because it is the only one of the two that puts the operator's legs
in the loop at all.
