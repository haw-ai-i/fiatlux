#!/bin/bash
# sonic_walk_test.sh <decoder .pt | onnx> <tag> <take#:room ...>: S09 walk driven ONLY by SONIC on each VR take's own tokens,
# from the take's start (sonic/sonic_walk_eval.py). 'onnx' = the released SONIC, for comparison.
source "$(dirname "$0")/../climb_env.sh"
PT=$1; TAG=$2; shift 2; O=$SONIC_FT/walktest_$TAG; mkdir -p $O; cd "$CLIMB_REPO"
for spec in "$@"; do i=${spec%%:*}; LS=${spec##*:}; TK=$(sed -n ${i}p "$TAKES_LIST"); out=$O/t${i}_L$LS; mkdir -p $out
  sim_run $out.log "wrote head-camera\|^\[BLOCKED\]" 1200 -- "$FIATLUX_PY" "$CLIMB/sonic/sonic_walk_eval.py" --bag "$TK" \
    --tokens $SONIC_FT/enc/walktake_$i.npz --decoder_pt $PT --out $out --layout_seed $LS --seed $LS --headless --enable_cameras
  echo "$TAG take $i room $LS: $(grep -aE '^\[RESULT\] (ENDED|ran out)|^\[BLOCKED\]' $out.log | cut -c1-150)"
done
