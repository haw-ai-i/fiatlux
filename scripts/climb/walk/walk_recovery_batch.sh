#!/bin/bash
# walk_recovery_batch.sh <carry: take|climb> <out folder name>: S09 walk RECOVERY bags from the 10 VR takes (walk_recovery.py):
# each take re-run through the teleop's walking controller with its own walk command + a pull back onto its path, small
# OU pushes on the executed legs/waist, clean targets kept as the label. Per take: noise 0.015 and 0.03 rad, room seeds
# 0-9 tried until 2 pass (rooms with furniture on the take's path are refused). -> $CLIMB_DATA/bags/<out>/
source "$(dirname "$0")/../climb_env.sh"
CARRY=$1; B=$CLIMB_DATA/bags/$2; mkdir -p $B/fail; touch $B/blocked.txt; cd "$CLIMB_REPO"
i=0
while read -r TK; do i=$((i+1))
  for NZ in 0.015 0.03; do for LS in 0 1 2 3 4 5 6 7 8 9; do
    [ $(ls -d $B/t${i}_n${NZ}_L*/ 2>/dev/null | wc -l) -ge 2 ] && break
    name=t${i}_n${NZ}_L$LS; out=$B/$name
    [ -d $out ] || [ -d $B/fail/$name ] || grep -qx "$name" $B/blocked.txt && continue; mkdir -p $out
    sim_run $out.log "wrote head-camera\|^\[BLOCKED\]" 1200 -- "$FIATLUX_PY" "$CLIMB/walk/walk_recovery.py" --bag "$TK" --out $out \
      --noise $NZ --carry $CARRY --clip "$CLIP" --layout_seed $LS --seed $LS --headless --enable_cameras
    if grep -aq "^\[BLOCKED\]" $out.log; then echo "$name" >> $B/blocked.txt; rm -rf $out; mv $out.log $B/fail/$name.blocked.log; continue; fi
    cp $out.log $out/run.log 2>/dev/null
    if grep -aq "^\[RESULT\].*-> SUCCESS" $out/run.log; then r=PASS; else r=fail; mv $out $B/fail/; fi
    echo "$name: $r | passes $(ls -d $B/t*_n*/ 2>/dev/null | wc -l)"
  done; done
done < "$TAKES_LIST"
