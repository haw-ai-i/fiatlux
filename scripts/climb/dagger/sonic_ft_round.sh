#!/bin/bash
# sonic_ft_round.sh <run name>: rebuild the SONIC fine-tune set from EVERY finished bag and fine-tune from the released
# weights -> $SONIC_FT/<run name>/sonic_decoder_ft.pt. Sources (folders under $CLIMB_DATA/bags):
#   S09 walk, teleop:  the VR takes ($TAKES_LIST); walk-recovery re-runs (s09_walkrec, s09_walkrec_v2); re-runs in the
#                      climb's carry (s09_walkcup)
#   S10 climb, expert: clean climbs from the spawn; climbs with pushes; climb halves of walk-then-climb runs; every
#                      DAgger round ($SONIC_FT/dagger_*)
# JUNCTION_W weights the first 300 climb steps after a walk's hand-over in training (default 1).
# BAG_DIRS="kind=folder ...": train on YOUR bag folders instead of the fixed ones above (every <folder>/*/run.h5), plus
#   the DAgger rounds $SONIC_FT/${DAGGER_GLOB:-dagger_*}. The kind says how a bag is trained on (sonic_ft_data.py):
#     climbclean  expert climbs, clean (collect_demos.sh)      climbpush  expert climbs with pushes (collect_demos.sh NOISE=)
#     handover    walk-then-climb runs: the climb half only    dagger     DAgger rollouts kept outside $SONIC_FT
#     walkrec     S09 walk-recovery re-runs (t<i>_ names index TAKES_LIST)   walkcup  S09 re-runs in the climb's carry
#   Any climb task (S02/S04/S10/S12) can be mixed: each climb bag gets its own task's clip tokens.
# TAKES_LIST=none: no S09 VR takes (then no walkrec/walkcup either). robot_gains.json is written on first use.
#   With BAG_DIRS set HOLD to the staged names of the bags to hold out (e.g. "climbclean1__L0_s0"): the default names
#   (walktake_10, climbclean__L9_s0) only exist in the fixed sources.
# Only bags that hold an episode are used. LADDER=1 adds the 5 ladder-pose inputs (the simulator pose + noise: a TRAINING
# input only; rollouts and evaluation feed the head-lidar estimate, record_climb --ladder_source lidar).
set -e
source "$(dirname "$0")/../climb_env.sh"
RUN=$1; B=$CLIMB_DATA/bags; S=$SONIC_FT
# SOURCES=new: ONE climb teacher -- stage (in $S/takes_new) only the S09 walk sources, the push demos in
# s10_noise_0.015_legs$PUSH_TAG (PUSH_TAG default _ws21600) and the DAgger folders matching DAGGER_GLOB (default dagger_E*); none of the older
# expert's climbs. Default (SOURCES unset): everything, in $S/takes, as before.
T=$S/takes; [ "${SOURCES:-all}" = new ] && T=$S/takes_new; [ -n "${BAG_DIRS:-}" ] && T=$S/takes_custom
if [ "${TAKES_LIST:-none}" != none ] && [ ! -f "$TAKES_LIST" ]; then
  echo "[ROUND] no takes list $TAKES_LIST: point TAKES_LIST at a file with one S09 VR take run.h5 per line, or TAKES_LIST=none" >&2; exit 1
fi
mkdir -p $T $S/enc $S/enc_intent; cd $T
hasep(){ local l; for l in "$1/run.log" "$1.log" "$(readlink -f "$1").log"; do grep -aq "wrote bag .*(1 episodes)" "$l" 2>/dev/null && return 0; done; return 1; }  # the log inside the bag, or beside it
for d in */; do [ -f "$d/run.h5" ] && ! { [[ $d == walktake* ]] || hasep "$(dirname "$(readlink -f "$d/run.h5")")"; } && rm -rf "$d"; done 2>/dev/null || true
for d in */; do [ -L "$d/run.h5" ] && [ ! -e "$d/run.h5" ] && rm -rf "$d"; done 2>/dev/null || true  # bags moved away (e.g. excluded rounds)
[ "$TAKES_LIST" != none ] && { i=0; while read -r t; do [ -n "$t" ] || continue; i=$((i+1)); mkdir -p walktake_$i; ln -sfn "$t" walktake_$i/run.h5; done < "$TAKES_LIST"; }
link(){ tag=$1; shift; for r in "$@"; do dd=$(dirname "$r"); hasep "$dd" || continue; d=${tag}__$(basename "$dd"); mkdir -p "$d"; ln -sfn "$r" "$d/run.h5"; done; }
if [ -n "${BAG_DIRS:-}" ]; then
  n=0; for kv in $BAG_DIRS; do kind=${kv%%=*}; dr=${kv#*=}; n=$((n+1))
    case $kind in climbclean|climbpush|handover|dagger|walkrec|walkcup) ;; *) echo "[ROUND] BAG_DIRS: unknown kind '$kind' in '$kv'" >&2; exit 1 ;; esac
    [ -d "$dr" ] || { echo "[ROUND] BAG_DIRS: no folder $dr" >&2; exit 1; }
    link "$kind$n" "$dr"/*/run.h5
    ls -d "$kind${n}__"*/ > /dev/null 2>&1 || echo "[ROUND] WARNING: BAG_DIRS $kv gave no bag with an episode" >&2
  done
  for dr in $S/${DAGGER_GLOB:-dagger_*}/; do [ -d "$dr" ] && link "$(basename "$dr")" "$dr"/L*_s*/run.h5; done
else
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
fi
echo "[ROUND] staged: $(ls | sed 's/__.*//;s/_[0-9]*$//' | sort | uniq -c | tr '\n' ' ')"
"$FIATLUX_PY" "$CLIMB/sonic/encode_bag_tokens.py" --takes $T --out $S/enc > $S/encode.log 2>&1
TT=(); for tk in $CLIMB_TASKS; do TT+=("$tk=$(task_tokens $tk)") || exit 1; done
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_tokens.py" --takes $T --own $S/enc --out $S/enc_intent --clip "$CLIP" --task_tokens "${TT[@]}" \
  $([ "$TAKES_LIST" != none ] && echo --takes_list "$TAKES_LIST") 2>&1 | grep TOKENS
if [ ! -f $S/robot_gains.json ]; then  # the simulated G1's PD gains: one short simulator run, first time only
  echo "[ROUND] writing $S/robot_gains.json (one simulator run)"
  sim_run $S/robot_gains.log "GAINS\] wrote" 900 -- "$FIATLUX_PY" "$CLIMB/sonic/dump_robot_gains.py" --out $S/robot_gains.json --headless --enable_cameras || true
  [ -f $S/robot_gains.json ] || { echo "[ROUND] dump_robot_gains.py failed: see $S/robot_gains.log" >&2; exit 1; }
fi
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_data.py" --takes $T --enc $S/enc_intent --gains $S/robot_gains.json --out $S/data_$RUN.npz ${LADDER:+--ladder} 2>&1 | tail -1
"$FIATLUX_PY" "$CLIMB/sonic/sonic_ft_train.py" --data $S/data_$RUN.npz --out $S/$RUN --steps ${STEPS:-15000} ${JUNCTION_W:+--junction_weight $JUNCTION_W} ${HOLD:+--hold $HOLD} 2>&1 | grep SONIC-FT
