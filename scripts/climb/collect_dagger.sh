#!/bin/bash
# collect_dagger.sh <S02|S04|S10|S12> <tag> <student .pt | released> <room:seed:beta[:switch] ...>: DAgger rollouts for one
# climb subtask from the benchmark's own spawn. The SONIC student drives on that task's clip tokens; beta is the
# expert's share of the executed action (0 = the student alone), and before <switch> climb steps the expert drives alone
# (rollouts that hand the student a state it usually fails from). Every row keeps the task expert's action as its label.
# Bulb rules OFF, so a dropped bulb does not end a run before the climb has been labelled.
#   -> $SONIC_FT/dagger_<task>_<tag>/L<room>_s<seed>_b<beta>[_k<switch>]/   (dagger/sonic_ft_round.sh trains on every
#      $SONIC_FT/dagger_* folder). Re-running skips finished runs.
#
# EVAL=1: an EVALUATION instead -- the student alone (beta and switch ignored), bulb rules ON, the task's own gate
#   decides; -> $SONIC_FT/eval_<task>_<tag>/ (not training data), with a pass count at the end.
# student 'released': SONIC's released decoder, unchanged (a round-0 student for a task no fine-tune has seen yet).
# Expert, clip and tokens: the task's own from the climb-experts Hugging Face repo (climb_env.sh climb_task / task_inputs);
#   TASK_EXPERT, TASK_CLIP, TASK_TOKENS use your own copies.
source "$(dirname "$0")/climb_env.sh"
TASK=${1:?task: S02, S04, S10 or S12}; TAG=${2:?tag}; PT=${3:?student .pt or released}; shift 3
[ $# -gt 0 ] || { echo "collect_dagger: give at least one room:seed:beta[:switch]" >&2; exit 2; }
climb_task "$TASK" || exit 2
task_inputs || exit 1
export FIATLUX_DEX3_FINGER_EFFORT=$TASK_EFFORT  # per task (climb_env.sh climb_task)
if [ "$PT" = released ]; then  # the released decoder as a student checkpoint (the format sonic_ft_train.py saves)
  PT=$SONIC_FT/released_sonic/sonic_decoder_ft.pt
  [ -f "$PT" ] || { mkdir -p "$(dirname "$PT")"; (cd "$CLIMB/sonic" && "$FIATLUX_PY" -c 'import sys, torch
from sonic_torch import from_onnx
torch.save({"state_dict": from_onnx().state_dict(), "extra": 0}, sys.argv[1])' "$PT") || exit 1; }
fi
[ -f "$PT" ] || { echo "collect_dagger: no student checkpoint $PT" >&2; exit 1; }
if [ "${EVAL:-0}" = 1 ]; then O=$SONIC_FT/eval_${TASK}_$TAG; else O=$SONIC_FT/dagger_${TASK}_$TAG; fi
mkdir -p $O; cd "$CLIMB_REPO"
echo "$TASK $([ "${EVAL:-0}" = 1 ] && echo EVAL || echo DAgger): student $PT, expert $(basename $TASK_EXPERT), tokens $TASK_TOKENS, finger effort $TASK_EFFORT -> $O"
for spec in "$@"; do IFS=: read -r LAY SD B K <<< "$spec"; B=${B:-0.0}; K=${K:-0}
  if [ "${EVAL:-0}" = 1 ]; then out=$O/L${LAY}_s$SD; B=0.0; K=0; RULES=(); else
    out=$O/L${LAY}_s${SD}_b$B$([ "$K" != 0 ] && echo _k$K); RULES=(--ignore_bulb); fi
  [ -f $out/run.log ] && continue; mkdir -p $out
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${TASK_ARGS[@]}" \
    --checkpoint "$TASK_EXPERT" --motion "$TASK_CLIP" --layout_seed $LAY --seed $SD --max_steps $TASK_MAX "${RULES[@]}" \
    --sonic_student "$PT" --sonic_tokens "$TASK_TOKENS" --dagger_beta $B --dagger_switch $K --teleop_layout --out $out --headless
  cp $out.log $out/run.log 2>/dev/null
  echo "$TASK $(basename $out): $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out/run.log | head -1 | cut -c1-110)"
  grep -a Traceback -A3 $out/run.log | tail -1 | cut -c1-200
done
[ "${EVAL:-0}" = 1 ] && echo "$TASK eval $TAG: $(grep -laF "SUCCESS (the task's own gate)" $O/*/run.log 2>/dev/null | wc -l) / $(ls $O/*/run.log 2>/dev/null | wc -l) passed"
exit 0
