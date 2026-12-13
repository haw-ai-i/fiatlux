#!/bin/bash
# sonic_ft_round.sh <run name>: rebuild the SONIC fine-tune set from EVERY finished bag and fine-tune from the released
# weights -> $SONIC_FT/<run name>/sonic_decoder_ft.pt. Sources (folders under $CLIMB_DATA/bags):
#   S09 walk, teleop:  the VR takes ($TAKES_LIST); walk-recovery re-runs (s09_walkrec, s09_walkrec_v2); re-runs in the
#                      climb's carry (s09_walkcup)
#   S10 climb, expert: clean climbs from the spawn; climbs with pushes; climb halves of walk-then-climb runs; every
#                      DAgger round ($SONIC_FT/dagger_*)
# JUNCTION_W weights the first 300 climb steps after a walk's hand-over in training (default 1).
# Only bags that hold an episode are used. LADDER=1 adds the 5 ladder-pose inputs (the simulator pose + noise: a TRAINING
# input only; rollouts and evaluation feed the head-lidar estimate, record_climb --ladder_source lidar).
set -e
source "$(dirname "$0")/../climb_env.sh"
RUN=$1; B=$CLIMB_DATA/bags; S=$SONIC_FT
# SOURCES=new: ONE climb teacher -- stage (in $S/takes_new) only the S09 walk sources, the push demos in
# s10_noise_0.015_legs$PUSH_TAG (PUSH_TAG default _ws21600) and the DAgger folders matching DAGGER_GLOB (default dagger_E*); none of the older
# expert's climbs. Default (SOURCES unset): everything, in $S/takes, as before.
T=$S/takes; [ "${SOURCES:-all}" = new ] && T=$S/takes_new
mkdir -p $T $S/enc $S/enc_intent; cd $T
hasep(){ grep -aq "wrote bag .*(1 episodes)" $1/run.log 2>/dev/null; }
for d in */; do [ -f "$d/run.h5" ] && ! { [[ $d == walktake* ]] || hasep "$(dirname "$(readlink -f "$d/run.h5")")"; } && rm -rf "$d"; done 2>/dev/null || true
for d in */; do [ -L "$d/run.h5" ] && [ ! -e "$d/run.h5" ] && rm -rf "$d"; done 2>/dev/null || true  # bags moved away (e.g. excluded rounds)
i=0; while read -r t; do i=$((i+1)); mkdir -p walktake_$i; ln -sfn "$t" walktake_$i/run.h5; done < "$TAKES_LIST"
link(){ tag=$1; shift; for r in "$@"; do dd=$(dirname "$r"); [ -f "$dd/run.log" ] || continue; hasep "$dd" || continue; d=${tag}__$(basename "$dd"); mkdir -p "$d"; ln -sfn "$r" "$d/run.h5"; done; }
link walkrec $B/s09_walkrec/t*_n*/run.h5
link walkrec2 $B/s09_walkrec_v2/t*_n*/run.h5
link walkcup $B/s09_walkcup/t*_n*/run.h5
if [ "${SOURCES:-all}" = new ]; then
  link climbpush $B/s10_noise_0.015_legs${PUSH_TAG:-_ws21600}/L*_s*/run.h5
  for dr in $S/${DAGGER_GLOB:-dagger_E*}/; do [ -d "$dr" ] && link "$(basename "$dr")" "$dr"/L*_s*/run.h5; done
else
link climbclean $B/s10_bulb36rf_20700_rf_spawn/L*_s*/run.h5
link climbclean2 $B/s10_bulb36h4_20400_rf_spawn/L*_s*/run.h5
link climbclean3 $B/s10_bulb36h4_20400_spawn/L*_s*/run.h5
link climbpush $B/s10_noise_0.015_legs/L*_s*/run.h5
link handover $B/s09s10_bulb36rf_20700/L*_s*/run.h5
for dr in $S/dagger_*/; do link "$(basename "$dr")" "$dr"/L*_s*/run.h5; done
fi
echo "[ROUND] staged: $(ls | sed 's/__.*//;s/_[0-9]*$//' | sort | uniq -c | tr '\n' ' ')"
"$FIATLUX_PY" "$CLIMB/sonic/encode_bag_tokens.py" --takes $T --out $S/enc > $S/encode.log 2>&1
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_tokens.py" --takes $T --own $S/enc --out $S/enc_intent --clip "$CLIP" --takes_list "$TAKES_LIST" 2>&1 | grep TOKENS
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_data.py" --takes $T --enc $S/enc_intent --gains $S/robot_gains.json --out $S/data_$RUN.npz ${LADDER:+--ladder} 2>&1 | tail -1
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_train.py" --data $S/data_$RUN.npz --out $S/$RUN --steps ${STEPS:-15000} ${JUNCTION_W:+--junction_weight $JUNCTION_W} ${HOLD:+--hold $HOLD} 2>&1 | grep SONIC-FT
