#!/bin/bash
# s10eval_local.sh <name> <round ...>: the S10 evaluation (bulb rules on) on the LOCAL simulator (one run at a time):
# each round's blind SONIC ALONE, bulb rules ON, from the S10 spawn; seed-major so a partial run still covers every model.
#   SEEDS (default "101 102"), ROOMS (default "0 1 3 4 7 9 12 13"), PREFIX (default B: model $SONIC_FT/<PREFIX><round>ft)
# A ladder-aware model gets its ladder pose from the HEAD LIDAR only (record_climb --ladder_source lidar, the default).
source "$(dirname "$0")/../climb_env.sh"
NAME=$1; shift; O=$SONIC_FT/s10eval_$NAME; mkdir -p $O; cd "$CLIMB_REPO"
for sd in ${SEEDS:-101 102}; do for r in "$@"; do for l in ${ROOMS:-0 1 3 4 7 9 12 13}; do
  P=${PREFIX:-B}; out=$O/${P}${r}_L${l}_s$sd; [ -f $out.log ] && grep -aq "wrote head-camera" $out.log && continue; mkdir -p $out
  sim_run $out.log "wrote head-camera" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $l --seed $sd \
    --max_steps 2800 --sonic_student $SONIC_FT/${P}${r}ft/sonic_decoder_ft.pt --ladder_source lidar --sonic_tokens $SONIC_FT/clip_tokens.npz --dagger_beta 0.0 \
    --video $out/fixed.mp4 --teleop_layout --out $out --headless ${S10_EXTRA:-}
  echo "${P}$r L$l s$sd: $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out.log | head -1 | cut -c1-100)"
done; done; done
P=${PREFIX:-B}; for r in "$@"; do echo "$P$r: $(grep -l 'SUCCESS (the task' $O/${P}${r}_L*.log 2>/dev/null | wc -l) / $(ls $O/${P}${r}_L*.log 2>/dev/null | wc -l) passed"; done
