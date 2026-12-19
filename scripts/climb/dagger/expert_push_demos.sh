#!/bin/bash
# expert_push_demos.sh <sigma rad> <target passes> <room:seed ...>: S10 climb-EXPERT recovery bags (DART-style). The expert
# climbs from the benchmark spawn while smooth OU noise of <sigma> rad is added to the executed leg + waist targets
# (stopping at step 1900 so the final stance settles); it corrects, and the bag keeps its CLEAN action as the label.
# Bulb rules ON, teleop layout. Passing bags -> $CLIMB_DATA/bags/s10_noise_<sigma>_legs/, failures under fail/.
source "$(dirname "$0")/../climb_env.sh"
SIG=$1; TARGET=$2; shift 2; B=$CLIMB_DATA/bags/s10_noise_${SIG}_legs${PUSH_TAG:-}; mkdir -p $B/fail; cd "$CLIMB_REPO"  # PUSH_TAG: a separate folder per expert
ok=$(ls -d $B/L*_s*/ 2>/dev/null | wc -l)
for spec in "$@"; do LAY=${spec%%:*}; SD=${spec##*:}; [ $ok -ge $TARGET ] && break
  [ -d $B/L${LAY}_s$SD ] || [ -d $B/fail/L${LAY}_s$SD ] && continue; out=$B/L${LAY}_s$SD; mkdir -p $out
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $LAY --seed $SD \
    --max_steps 2800 --action_noise $SIG --noise_joints ".*(hip|knee|ankle|waist).*" --noise_stop 1900 --teleop_layout --out $out --headless
  cp $out.log $out/run.log 2>/dev/null
  if grep -aq "SUCCESS (the task's own gate)" $out/run.log; then ok=$((ok+1)); r=PASS; else r=fail; mv $out $B/fail/; fi
  echo "sigma $SIG L$LAY s$SD: $r | passes $ok"
done
