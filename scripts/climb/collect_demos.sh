#!/bin/bash
# collect_demos.sh <S02|S04|S10|S12> <out name> <target passes> [room:seed ...]: demonstration bags for one climb subtask,
# recorded by that task's LadderMan climb expert from the benchmark's own spawn, bulb rules ON, in the teleop layout
# (run.h5 + ego.mp4 + joint_pos_target). A run is kept only if the task's own success gate passed (S04 also needs the
# bulb to have stayed in the hand); failures go under fail/. Stops at <target passes>. Re-running skips finished rooms.
#   -> $CLIMB_DATA/bags/<out name>/L<room>_s<seed>/   (for the SONIC retrain: BAG_DIRS kind climbclean, or climbpush
#   with NOISE; see dagger/sonic_ft_round.sh)
#
# Expert and clip: fetched from the haw-ai-i/fiatlux-ladderman-climb-experts Hugging Face repo (private: needs an HF
# token with access) into $FIATLUX_MODELS_DIR. Use your own copies with TASK_EXPERT=<.pt> and TASK_CLIP=<clip folder>.
# The per-task expert, clip and flags live in climb_env.sh (climb_task).
#   NOISE=<sigma rad>  recovery demos (DART-style): smooth noise on the executed leg + waist targets until NOISE_STOP,
#                      the bag keeps the expert's clean action as the label. Default 0 (clean demos). Only S10's
#                      pushes have been used for training (sigma 0.015); on S02/S04/S12 they are untested.
#   NOISE_STOP         step the noise stops at, so the final stance settles (default: ~390 steps before the clip ends)
#   ROOMS              default room:seed list when none is given on the command line
source "$(dirname "$0")/climb_env.sh"
TASK=${1:?task: S02, S04, S10 or S12}; NAME=${2:?out name}; TARGET=${3:?target passes}; shift 3
climb_task "$TASK" || exit 2
task_inputs || exit 1
export FIATLUX_DEX3_FINGER_EFFORT=$TASK_EFFORT  # per task (climb_env.sh climb_task)
NOISE_ARGS=()
[ "${NOISE:-0}" != 0 ] && NOISE_ARGS=(--action_noise "$NOISE" --noise_joints ".*(hip|knee|ankle|waist).*" --noise_stop "${NOISE_STOP:-$TASK_NOISE_STOP}")
[ $# -eq 0 ] && set -- ${ROOMS:-0:0 1:0 3:0 4:0 7:0 9:0 12:0 13:0 0:1 1:1 3:1 4:1 7:1 9:1}
B=$CLIMB_DATA/bags/$NAME; mkdir -p $B/fail; cd "$CLIMB_REPO"
ok=$(ls -d $B/L*_s*/ 2>/dev/null | wc -l); n=0
echo "$TASK: $(basename $TASK_EXPERT) on $(basename $TASK_CLIP), noise ${NOISE:-0}, finger effort $TASK_EFFORT -> $B ($ok passes already)"
for spec in "$@"; do LAY=${spec%%:*}; SD=${spec##*:}; [ $ok -ge $TARGET ] && break
  [ -d $B/L${LAY}_s$SD ] || [ -d $B/fail/L${LAY}_s$SD ] && continue; out=$B/L${LAY}_s$SD; mkdir -p $out; n=$((n+1))
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${TASK_ARGS[@]}" \
    --checkpoint "$TASK_EXPERT" --motion "$TASK_CLIP" "${NOISE_ARGS[@]}" --layout_seed $LAY --seed $SD --max_steps $TASK_MAX \
    --teleop_layout --out $out --headless
  cp $out.log $out/run.log 2>/dev/null
  pass=0; grep -aqF "SUCCESS (the task's own gate)" $out/run.log 2>/dev/null && pass=1
  [ $TASK = S04 ] && ! grep -aq "stayed in the hand" $out/run.log && pass=0
  if [ $pass = 1 ]; then ok=$((ok+1)); r=PASS; else r=fail; mv $out $B/fail/; out=$B/fail/L${LAY}_s$SD; fi
  echo "$TASK L$LAY s$SD: $r | $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out/run.log | head -1 | cut -c1-110) | passes $ok"
  grep -a Traceback -A3 $out/run.log | tail -1 | cut -c1-200
done
echo "$TASK: $ok passes ($n new attempts) in $B"
