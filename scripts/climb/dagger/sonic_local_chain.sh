#!/bin/bash
# sonic_local_chain.sh <first round> <last round>: DAgger rounds entirely on the LOCAL simulator. Round r: model <prefix>r (retrained on every bag so far if it does not exist yet) drives 10 rollouts,
# every row labelled with the climb expert's action -> $SONIC_FT/dagger_<prefix>r. After the last round: retrain the
# next model and run the S10 evaluation on it (dagger/s10eval_local.sh: SONIC alone, bulb rules on).
#   TAG_PREFIX (default D: ladder-input SONIC; set LADDER=1 so the retrain adds the 5 ladder inputs), SEED_BASE (200),
#   SWITCHES (default "200 400 550 700": the expert drives to that step, then SONIC), EVAL_AFTER (default 1)
# A ladder-input model gets the ladder from the HEAD LIDAR in rollouts and evaluation (record_climb's default
# --ladder_source lidar); the simulator's ladder pose (+ noise) is only a training input.
source "$(dirname "$0")/../climb_env.sh"
S=$SONIC_FT; P=${TAG_PREFIX:-D}
for r in $(seq $1 $2) $([ "${EVAL_AFTER:-1}" = 1 ] && echo next); do
  [ "$r" = next ] && r=$(($2 + 1))
  tag=$P$r; sd=$((${SEED_BASE:-200} + r))
  if [ ! -f $S/${tag}ft/sonic_decoder_ft.pt ]; then
    echo "== retrain ${tag} $(date +%H:%M)"
    "$CLIMB/dagger/sonic_ft_round.sh" ${tag}ft 2>&1 | grep -E "ROUND|SONIC-DATA|step  15000"
  fi
  [ -f $S/${tag}ft/sonic_decoder_ft.pt ] || { echo "== round $r: RETRAIN FAILED -- stopping"; exit 1; }
  if [ $r -gt $2 ]; then
    echo "== S10 eval of ${tag} $(date +%H:%M)"
    PREFIX=$P "$CLIMB/dagger/s10eval_local.sh" ${tag}_morning $r
    break
  fi
  read -r k1 k2 k3 k4 <<< "${SWITCHES:-200 400 550 700}"
  specs="0:$sd:0.0 3:$sd:0.0 7:$sd:0.0 12:$sd:0.0 1:$sd:0.0:$k1 9:$sd:0.0:$k2 4:$sd:0.0:$k3 13:$sd:0.0:$k4 0:$((sd + 50)):0.5 3:$((sd + 50)):0.5"
  echo "== round $r ($tag) rollouts $(date +%H:%M)"
  "$CLIMB/dagger/sonic_dagger_local.sh" $tag $S/${tag}ft/sonic_decoder_ft.pt $specs
  echo "== round $r done $(date +%H:%M): $(ls -d $S/dagger_$tag/L*_s*/ 2>/dev/null | wc -l) rollouts"
done
echo "LOCAL-CHAIN-DONE $(date +%H:%M)"
