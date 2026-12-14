#!/bin/bash
# dagger_loop.sh <first round> <last round>: DAgger rounds for ONE shared SONIC decoder over several climb tasks, on the
# local simulator. Round r: model <prefix>r (retrained on everything so far if it does not exist yet) drives rollouts on
# every task in TASKS, each row labelled with that task's own expert (collect_dagger.sh) -> $SONIC_FT/dagger_<task>_<prefix>r.
# After the last round: retrain the next model and evaluate it on every task (collect_dagger.sh EVAL=1: the student
# alone, bulb rules on). The S10-only loop this generalises is sonic_local_chain.sh, kept unchanged.
#   BAG_DIRS (required): the teacher data the first model trains on, "kind=folder ..." (see sonic_ft_round.sh), e.g.
#            "climbclean=$CLIMB_DATA/bags/s02_demos climbclean=$CLIMB_DATA/bags/s12_demos climbpush=..."
#   START_PT: the first round's student instead of a retrain (a .pt, or 'released' for SONIC's released decoder)
#   TASKS (default "S02 S04 S10 S12"), TAG_PREFIX (default M), SEED_BASE (200), SWITCHES (default "200 400 550 700": the
#   expert drives to that climb step, then the student), MIX_BETA (0.5: the expert's share in the 2 mixed rollouts),
#   EVAL_AFTER (default 1), EVAL_ROOMS (default "0 1 3 4 7 9 12 13"), EVAL_SEED (default 101), TAKES_LIST (none = no walk)
# Per round and task: 10 rollouts (4 student-alone from the start, 4 handed over at SWITCHES, 2 mixed) -- about 40
# simulator runs a round for four tasks.
source "$(dirname "$0")/../climb_env.sh"
[ -n "${BAG_DIRS:-}" ] || { echo "dagger_loop: set BAG_DIRS to the teacher bags (kind=folder ...; see sonic_ft_round.sh)" >&2; exit 1; }
S=$SONIC_FT; P=${TAG_PREFIX:-M}; TASKS=${TASKS:-$CLIMB_TASKS}
export DAGGER_GLOB="dagger_S[0-9][0-9]_${P}[0-9]*"  # the retrain aggregates THIS loop's rounds (+ BAG_DIRS), no others
for r in $(seq $1 $2) $([ "${EVAL_AFTER:-1}" = 1 ] && echo next); do
  [ "$r" = next ] && r=$(($2 + 1))
  tag=$P$r; sd=$((${SEED_BASE:-200} + r)); pt=$S/${tag}ft/sonic_decoder_ft.pt
  if [ ! -f $pt ] && [ "$r" = "$1" ] && [ -n "${START_PT:-}" ]; then
    pt=$START_PT; echo "== round $r student: $pt"
  elif [ ! -f $pt ]; then
    echo "== retrain ${tag} $(date +%H:%M)"
    "$CLIMB/dagger/sonic_ft_round.sh" ${tag}ft 2>&1 | grep -E "ROUND|TOKENS|SONIC-DATA|step  15000"
    [ -f $pt ] || { echo "== round $r: RETRAIN FAILED -- stopping"; exit 1; }
  fi
  if [ $r -gt $2 ]; then
    for t in $TASKS; do
      echo "== $t eval of ${tag} $(date +%H:%M)"
      EVAL=1 "$CLIMB/collect_dagger.sh" $t $tag $pt $(for l in ${EVAL_ROOMS:-0 1 3 4 7 9 12 13}; do echo $l:${EVAL_SEED:-101}; done) | tail -1
    done
    break
  fi
  read -r k1 k2 k3 k4 <<< "${SWITCHES:-200 400 550 700}"; mb=${MIX_BETA:-0.5}
  specs="0:$sd:0.0 3:$sd:0.0 7:$sd:0.0 12:$sd:0.0 1:$sd:0.0:$k1 9:$sd:0.0:$k2 4:$sd:0.0:$k3 13:$sd:0.0:$k4 0:$((sd + 50)):$mb 3:$((sd + 50)):$mb"
  for t in $TASKS; do
    echo "== round $r ($tag) $t rollouts $(date +%H:%M)"
    "$CLIMB/collect_dagger.sh" $t $tag $pt $specs
  done
  echo "== round $r done $(date +%H:%M): $(ls -d $S/dagger_S??_$tag/L*_s*/ 2>/dev/null | wc -l) rollouts"
done
echo "DAGGER-LOOP-DONE $(date +%H:%M)"
