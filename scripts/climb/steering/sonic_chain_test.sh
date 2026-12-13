#!/bin/bash
# sonic_chain_test.sh <decoder .pt> <tag> <room:seed ...>: the full S09 -> S10 chain with ONE fine-tuned blind SONIC. From
# S09's own start, the steering stand-in (floor-plan route [a stated known-map assumption], then the head-lidar ladder
# estimate) picks walk tokens from the VR takes; when S09's own arrival gate passes and the robot has squared up on the
# climbing spot, SONIC gets a 1 s bridge into the climb clip. Bulb rules ON. Fixed + head camera per run.
#   WALK_DB (default $SONIC_FT/walk_db_s10arms.npz: the takes' walking re-encoded in the climb's carry)
#   BETA (default 0.0): the climb expert's share of the climb action after the hand-over (1.0 = the expert climbs alone)
#   CHAIN_EXTRA: extra record_climb.py arguments for every run (e.g. "--d455_kit")
#   IGNORE_BULB=1: bulb rules OFF, to measure the BODY: walk -> hand-over -> climb onto the platform. Each run then also
#   reports "body TOP" when S10's climb conjuncts held at some 100-step gate sample (climbed to the top, both feet on
#   it, soles within it), whatever the bulb did; the bulb's own fate is reported beside it. Not the benchmark score.
source "$(dirname "$0")/../climb_env.sh"
PT=$1; TAG=$2; shift 2; O=$SONIC_FT/chain_$TAG; mkdir -p $O; cd "$CLIMB_REPO"
for spec in "$@"; do LAY=${spec%%:*}; SD=${spec##*:}; out=$O/L${LAY}_s$SD; mkdir -p $out
  sim_run $out.log "wrote head-camera\|REFUSED" 2400 -- "$FIATLUX_PY" "$CLIMB/record_climb.py" "${CLIMB_ARGS[@]}" --layout_seed $LAY --seed $SD \
    --max_steps 2800 --walk_max_steps 2500 --walk_s09 --sonic_walk --walk_db ${WALK_DB:-$SONIC_FT/walk_db_s10arms.npz} --sonic_student $PT \
    --sonic_tokens $SONIC_FT/clip_tokens.npz --dagger_beta ${BETA:-0.0} --video $out/fixed.mp4 --teleop_layout --out $out --headless \
    $([ "${IGNORE_BULB:-0}" = 1 ] && echo "--ignore_bulb --gate_table 100") ${CHAIN_EXTRA:-}
  body=""
  if [ "${IGNORE_BULB:-0}" = 1 ]; then
    top=$(grep -a "^\[GATETB\]" $out.log | grep -c "climbed_to_ladder_top=True feet_on_ladder_top=True soles_within_ladder_top=True")
    feet=$(grep -a "^\[GATETB\]" $out.log | grep -c "climbed_to_ladder_top=True feet_on_ladder_top=True")
    body=" | body $([ "$top" -gt 0 ] && echo TOP || { [ "$feet" -gt 0 ] && echo "TOP-but-heel-over-edge" || echo "no-top"; }), max pelvis $(grep -aoE 'highest pelvis [0-9.]+' $out.log | tail -1 | cut -d' ' -f3) m | bulb $(grep -aoE 'LEFT THE HAND at step [0-9]+|stayed in the hand' $out.log | tail -1)"
  fi
  echo "$TAG L$LAY s$SD: $(grep -aq 'S09 SUCCESS' $out.log && echo S09-PASS || echo S09-fail) | $(grep -aE '^\[WALK  \] (HANDOVER|NO HANDOVER|REFUSED|the episode ENDED)' $out.log | head -1 | cut -c10-120) | $(grep -aE '^\[EPISODE\]|^\[RESULT\] [0-9]' $out.log | head -1 | cut -c1-100)$body"
done
