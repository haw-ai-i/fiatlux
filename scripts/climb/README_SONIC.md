# Walk + climb with one fine-tuned WBC (GEAR-SONIC)

One whole-body controller, NVIDIA's GEAR-SONIC decoder, fine-tuned on two data sources: the S09 VR teleop takes
(walk to the ladder with the bulb) and the LadderMan climb expert (S10, climb with the bulb). SONIC is BLIND: its
inputs are the motion token, the IMU, the joint encoders and its own past actions -- nothing privileged at evaluation.

| folder | what |
|---|---|
| `sonic/` | the fine-tune: `sonic_torch.py` (released ONNX decoder -> PyTorch, exact), `encode_bag_tokens.py` + `sonic_ft_tokens.py` (tokens of the INTENDED motion), `encode_clip_tokens.py` (a clip's tokens), `sonic_release.py` (where the released ONNX files are), `sonic_ft_data.py` (labels = recorded targets inverted through SONIC's torque retarget; action history = what was EXECUTED), `sonic_ft_train.py`, `sonic_bridge.py` (live encoder; walk -> climb bridge), `sonic_walk_eval.py`, `dump_robot_gains.py` |
| `dagger/` | DAgger: `sonic_ft_round.sh` (rebuild + retrain on every bag; `BAG_DIRS` for your own bags, any climb task), `dagger_loop.sh` (DAgger rounds for one shared SONIC over S02/S04/S10/S12), the S10-only `sonic_dagger_local.sh` + `sonic_local_chain.sh`, `s10eval_local.sh`, `expert_push_demos.sh` (expert climbs with pushes), `expert_eval.sh` (a teacher alone from the S10 spawn), `handover_practice.sh` (climbs from where the walk hands over) |
| (Koa) | the Koa cluster jobs (DAgger rounds, S10 evaluation, checkpoint probes, LadderMan teacher training, Psi-0 data prep) were archived out of the repository on 2026-12-12 |
| `walk/` | `wbc_walk.py` (the teleop's GR00T-WBC walk), `walk_recovery.py` (VR takes re-run with pushes; `--carry take|climb`), `walk_recovery_batch.sh`, `sonic_walk_test.sh` |
| `steering/` | stand-in for the high-level policy (Psi-0 later): `build_walk_db.py` (motion matching over the VR takes), `ladder_lidar.py` + `ladder_lidar_model.npz` (ladder pose from the head lidar; `ladder_lidar_model_mid360real.npz` is the same model for the real Mid-360's -7..+52 deg view, unused until the lidar is settled), `sonic_chain_test.sh` (S09 -> S10) |
| `lib/` | shared modules the other scripts import (`g1_arm_fk.py` offline FK + its Dex3 chain table, `climb_recording.py`, `ladderman_contract/obs/runtime/policy.py` + the LadderMan asset meta). A script reaches them with `sys.path.insert(0, .../lib)` |
| (clips) | the reference clips the teachers train on (`edge88` S02, `bulb36rf` S10, `descbulb05` S04, `desc01` S12) are data, not code: each sits next to its expert, with its SONIC tokens, in the climb-experts Hugging Face repo, which `climb_env.sh` and `collect_demos.sh` fetch from. The scripts that built and checked them were archived out of the repository on 2026-12-12 (they fit only this ladder) |
| `ladderman_port/` | files that run inside the LadderMan fork's env, not fiatlux's (its asset and ladder configs, teacher measurement and video, `train.py`, the upstream patch) |
| `camera/` | the D455 head kit (`d455_kit.py`), its mass and collision checks, re-rendering a take at another tilt, and the lidar occlusion / replay tools |
| `psi0/` | S09 -> S10 chain data for Psi-0 and its evaluation |
| (docs) | the rebuild log (what was tried, in order), the S02 recipe and the LadderMan sim-gap write-up were archived out of the repository on 2026-12-12 |

Your own data, any climb task (S02, S04, S10, S12; per-task expert, clip and flags in `climb_env.sh` `climb_task`):
- teacher: `collect_demos.sh <task> <out name> <target passes>` -- the task's expert from the benchmark spawn, clean or with
  pushes (`NOISE=<sigma>`);
- DAgger: `collect_dagger.sh <task> <tag> <student .pt | released> <room:seed:beta[:switch] ...>` -- a SONIC student
  drives, the expert labels every row; `EVAL=1` scores the student alone;
- loop: `dagger_loop.sh <first> <last>` with `BAG_DIRS` = the teacher bags -- rollouts on every task, one shared decoder
  retrained on everything after each round.
Experts, clips and tokens come from Hugging Face; set `TASK_EXPERT` / `TASK_CLIP` / `TASK_TOKENS` to use your own.

`record_climb.py` (top level, with `export_lerobot.py` and `stage_teacher_takes.py`) is the entry point for every simulator run (`--sonic_student`, `--dagger_beta`, `--dagger_switch`,
`--sonic_walk`, `--walk_s09`, ...). Shell drivers read `climb_env.sh`; set `CLIMB_DATA`.

Stated assumptions: the steering stand-in follows a route planned on the room's floor plan (a known-map assumption);
the ladder's position comes from the head lidar. Training labels come from the privileged climb expert (teacher ->
student); the student never sees the teacher's inputs.
