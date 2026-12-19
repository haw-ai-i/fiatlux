#!/bin/bash
# expert_eval.sh <tag> <room:seed ...>: the climb EXPERT alone (EXPERT_CKPT) from the benchmark's S10 spawn, bulb rules ON,
# the benchmark's own S10 gate decides -- the same runs record_climb makes as demos, without keeping them as training
# data. -> $SONIC_FT/experteval_<tag>/. Used to compare teachers before their actions become training labels.
source "$(dirname "$0")/../climb_env.sh"
TAG=$1; shift; O=$SONIC_FT/experteval_$TAG; mkdir -p $O; cd "$CLIMB_REPO"
for spec in "$@"; do LAY=${spec%%:*}; SD=${spec##*:}; out=$O/L${LAY}_s$SD
  [ -f $out.log ] && grep -aq "wrote head-camera" $out.log && continue; mkdir -p $out
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $LAY --seed $SD \
    --max_steps 2800 --video $out/fixed.mp4 --teleop_layout --out $out --headless
  echo "$TAG L$LAY s$SD: $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out.log | head -1 | cut -c1-110)"
done
echo "$TAG: $(grep -l 'SUCCESS (the task' $O/*.log 2>/dev/null | wc -l) / $(ls $O/*.log 2>/dev/null | wc -l) passed ($(basename $EXPERT_CKPT))"
