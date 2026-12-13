#!/bin/bash
# handover_practice.sh <tag> <decoder .pt> <room:seed:beta ...>: DAgger rollouts that start the climb WHERE THE WALK
# HANDS OVER, not at the benchmark's S10 spawn. Per run: the fine-tuned SONIC walks S09 (steering stand-in + head-lidar
# ladder estimate), hands over once squared up, then climbs with `beta` of the expert's action mixed in; every climb
# row keeps the expert's action as its label (sonic_ft_data.py trains on the rows after the hand-over only). Bulb rules
# off so a dropped bulb does not end the run before the climb has been labelled. -> $SONIC_FT/dagger_<tag>/
source "$(dirname "$0")/../climb_env.sh"
TAG=$1; PT=$2; shift 2; O=$SONIC_FT/dagger_$TAG; mkdir -p $O; cd "$CLIMB_REPO"
for spec in "$@"; do IFS=: read -r LAY SD B <<< "$spec"; B=${B:-0.0}; out=$O/L${LAY}_s${SD}_b$B
  [ -f $out/run.log ] && continue; mkdir -p $out
  sim_run $out.log "wrote head-camera\|REFUSED" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $LAY --seed $SD \
    --max_steps 2600 --walk_max_steps 2500 --walk_s09 --sonic_walk --walk_db ${WALK_DB:-$SONIC_FT/walk_db_s10arms.npz} --sonic_student $PT \
    --sonic_tokens $SONIC_FT/clip_tokens.npz --dagger_beta $B --ignore_bulb --teleop_layout --out $out --headless
  cp $out.log $out/run.log 2>/dev/null
  echo "$TAG $(basename $out): $(grep -aE '^\[WALK  \] (HANDOVER|NO HANDOVER|REFUSED|the episode ENDED)' $out.log | head -1 | cut -c10-90) | $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out.log | head -1 | cut -c1-90)"
done
