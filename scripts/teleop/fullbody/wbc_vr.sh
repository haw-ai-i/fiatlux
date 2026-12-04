#!/usr/bin/env bash
# WHOLE-BODY VR session: the operator's whole body drives the G1 through GEAR-SONIC (encoder
# mode 2). Unlike rail_vr.sh this does NOT use wrist IK -- torso, arms and legs all come from the
# body tracker at once, so the rail-hand and grasp behaviour of sonic_teleop.py does not apply.
#
# Three pieces: a fresh CloudXR runtime, the body bridge streaming all 24 joints, and the driver.
# Body data only flows once the headset is in an IMMERSIVE session, so connect the Pico when the
# sim window comes up; the driver waits for it and then calibrates.
#
# Usage: wbc_vr.sh [S01..S12 | full task id] [seed]
#
# All TWELVE subtasks have teleop twins in fiatlux_teleop/subtasks -- this used to list five, which
# made the other seven look unavailable when they were only unmapped. A full task id is also
# accepted, so anything registered can be run without editing this file.
set -u
LEG="${1:-S02}"; SEED="${2:-1}"
case "$LEG" in
  S01) TASK=FIATLUX-S01-MoveLadder-Teleop-v0 ;;
  S02) TASK=FIATLUX-S02-ClimbLadder-Teleop-v0 ;;
  S03) TASK=FIATLUX-S03-RemoveOldBulb-Teleop-v0 ;;
  S04) TASK=FIATLUX-S04-DescendWithBulb-Teleop-v0 ;;
  S05) TASK=FIATLUX-S05-CarryBulbToDisposal-Teleop-v0 ;;
  S06) TASK=FIATLUX-S06-DisposeBulb-Teleop-v0 ;;
  S07) TASK=FIATLUX-S07-ApproachNewBulb-Teleop-v0 ;;
  S08) TASK=FIATLUX-S08-GrabNewBulb-Teleop-v0 ;;
  S09) TASK=FIATLUX-S09-CarryBulbToLadder-Teleop-v0 ;;
  S10) TASK=FIATLUX-S10-ClimbWithBulb-Teleop-v0 ;;
  S11) TASK=FIATLUX-S11-ScrewInBulb-Teleop-v0 ;;
  S12) TASK=FIATLUX-S12-ClimbDown-Teleop-v0 ;;
  FIATLUX-*) TASK="$LEG" ;;
  *) echo "unknown subtask '$LEG' -- use S01..S12 or a full FIATLUX-*-Teleop-v0 id"; exit 1 ;;
esac
# The repo root is derived from where THIS script sits (scripts/teleop/fullbody/), so any checkout
# works with no edit. FIATLUX_WBC_REPO overrides it outright.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${FIATLUX_WBC_REPO:-$HERE/../../..}"
[ -d "$REPO/scripts/teleop/fullbody" ] || {
  echo "not a fiatlux checkout: $REPO -- set FIATLUX_WBC_REPO to the repo root"; exit 1; }
REPO="$(cd "$REPO" && pwd)"
PORT="${PORT:-47901}"
TAILNET="${NV_CXR_ENDPOINT_IP:-$(tailscale ip -4 2>/dev/null | head -1)}"
[ -n "$TAILNET" ] || { echo "no tailscale IP: set NV_CXR_ENDPOINT_IP to the address the headset can reach"; exit 1; }
# Takes go OUTSIDE the repo: FIATLUX_CAPTURES_DIR, else teleop-captures/ beside the checkout (the
# driver's own default).
CAPTURES="${FIATLUX_CAPTURES_DIR:-$REPO/../teleop-captures}"
OUT="${OUT:-$CAPTURES/wbc-vr/$LEG/seed$SEED-$(date +%Y%m%d-%H%M%S)}"
# Only the log dir: the driver appends the commit stamp to OUT and creates THAT, so creating
# the bare path here just leaves an empty folder beside every real one.
LOGDIR=/tmp/fiatlux-xr; mkdir -p "$LOGDIR"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
cd "$REPO" || exit 1
echo "[branch] $(git branch --show-current) @ $(git rev-parse --short HEAD)"

# fresh runtime every launch (a reused one muddles the control channel on relaunch)
for p in $(pgrep -f 'isaacteleop.cloudx[r]'); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f 'body_bridg[e].py'); do kill -9 "$p" 2>/dev/null; done
sleep 2
# The CloudXR web client ships with body tracking OFF, and with it off the runtime serves a
# placeholder skeleton (every joint identical) that the bridge reports as inactive: 0 of 24 joints.
CLIENT_JS="${CXR_CLIENT_JS:-$HOME/.cloudxr/static-client/bundle.js}"
if [ -f "$CLIENT_JS" ]; then
  sed -i 's/bodyTracking:!1/bodyTracking:!0/' "$CLIENT_JS"
  grep -q 'bodyTracking:!0' "$CLIENT_JS" && echo "[client] body tracking ON" \
    || echo "[client] WARNING: no bodyTracking switch found in $CLIENT_JS -- expect no skeleton"
else
  echo "[client] WARNING: $CLIENT_JS not found -- body tracking may be off in the web client"
fi
echo "[runtime] starting CloudXR runtime (tailnet $TAILNET)..."
conda activate "${VR_TELEOP_ENV:-vr_teleop}"
export CXR_HOST_VOLUME_PATH="$HOME/.cloudxr" CXR_INSTALL_DIR="$HOME/.cloudxr"
export NV_CXR_ENABLE_PUSH_DEVICES=true NV_CXR_ENABLE_TENSOR_DATA=true NV_CXR_FILE_LOGGING=true
export NV_CXR_OUTPUT_DIR="$HOME/.cloudxr/logs" NV_CXR_RUNTIME_DIR="$HOME/.cloudxr/run"
export NV_DEVICE_PROFILE=auto-webrtc XR_RUNTIME_JSON="$HOME/.cloudxr/openxr_cloudxr.json"
export NV_CXR_ENDPOINT_IP="$TAILNET" NV_CXR_MEDIA_PORT=47998
nohup python -u -m isaacteleop.cloudxr --accept-eula --host-client > "$LOGDIR/runtime.log" 2>&1 &
for _ in $(seq 1 30); do ss -tln 2>/dev/null | grep -q ":48322" && break; sleep 2; done
ss -tln 2>/dev/null | grep -q ":48322" || { echo "   RUNTIME FAILED"; tail -8 "$LOGDIR/runtime.log"; exit 1; }

# body bridge: all 24 joints (v3). It waits for the headset itself, so start it before the sim.
echo "[bridge] starting body bridge -> udp://127.0.0.1:$PORT"
nohup python -u "$REPO/scripts/teleop/fullbody/body_bridge.py" --skeleton --port "$PORT" \
  > "$LOGDIR/body_bridge.log" 2>&1 &
conda deactivate

echo "[sim] starting $LEG ($TASK) seed=$SEED  -- WHOLE BODY, no wrist IK"
echo "    >>> Pico:  https://$TAILNET:48322/client/"
echo "    >>> connect the headset, then STAND STILL facing the robot's forward direction"
echo "    >>> bridge log: $LOGDIR/body_bridge.log"
source ~/.cloudxr/run/cloudxr.env
export PYTHONPATH="$REPO/source/fiatlux_task:$REPO/source/fiatlux_teleop"
export DISPLAY="${SIM_DISPLAY:-:1}" OMNI_KIT_ACCEPT_EULA=YES
# The sim's Python: ISAACLAB_PY or SIM_PYTHON if set, else the repo's own env from
# setup_sim_teleop.sh (.venv), else the legacy conda env.
SIM_PY="${ISAACLAB_PY:-${SIM_PYTHON:-}}"
for _c in "$REPO/.venv/bin/python" "$HOME/miniconda3/envs/env_isaaclab/bin/python"; do
  [ -n "$SIM_PY" ] || { [ -x "$_c" ] && SIM_PY="$_c"; }
done
[ -n "$SIM_PY" ] && [ -x "$SIM_PY" ] || {
  echo "no sim Python: run scripts/teleop/setup_sim_teleop.sh, or set SIM_PYTHON"; exit 1; }
exec "$SIM_PY" -u scripts/teleop/fullbody/wbc_teleop.py \
  --task "$TASK" --seed "$SEED" --port "$PORT" --out "$OUT" ${WBC_ARGS:-}
