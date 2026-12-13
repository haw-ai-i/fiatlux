#!/bin/bash
# sonic_dagger_local.sh <tag> <decoder .pt> <room:seed:beta[:switch] ...>: DAgger rollouts on the LOCAL simulator. The
# fine-tuned SONIC drives the S10 climb (beta = the expert's share of the executed action; before <switch> the expert
# drives alone), every row keeps the expert's action as its label. Bulb rules off. -> $SONIC_FT/dagger_<tag>/
source "$(dirname "$0")/../climb_env.sh"
TAG=$1; PT=$2; shift 2; O=$SONIC_FT/dagger_$TAG; mkdir -p $O; cd "$CLIMB_REPO"
for spec in "$@"; do IFS=: read -r LAY SD B K <<< "$spec"; K=${K:-0}; out=$O/L${LAY}_s${SD}_b$B$([ "$K" != 0 ] && echo _k$K)
  [ -f $out/run.log ] && continue; mkdir -p $out
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $LAY --seed $SD \
    --max_steps 2600 --ignore_bulb --sonic_student $PT --sonic_tokens $SONIC_FT/clip_tokens.npz --dagger_beta $B --dagger_switch $K \
    --teleop_layout --out $out --headless
  cp $out.log $out/run.log 2>/dev/null
  echo "$TAG $(basename $out): $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out/run.log | head -1 | cut -c1-110)"
done
