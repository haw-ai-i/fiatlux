#!/usr/bin/env bash
# Clean relaunch of the GEAR-SONIC three-process stack (sim + policy + pico streamer).
# Run via file path so in-line pgrep patterns can never match the caller's cmdline.
set -u
# The GR00T-WholeBodyControl checkout (NVlabs v1.1) is external: GR00T_WBC_DIR, else a checkout
# beside this repo or one level further up. CUDA_RUNTIME_LIB is the folder holding libcudart for
# the deploy runtime; it defaults to the one in this repo's .venv when that exists.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
WBC="${GR00T_WBC_DIR:-}"
for _c in "$REPO/../GR00T-WholeBodyControl" "$REPO/../../GR00T-WholeBodyControl" "$HOME/GR00T-WholeBodyControl"; do
  [ -n "$WBC" ] || { [ -d "$_c/gear_sonic_deploy" ] && WBC="$(cd "$_c" && pwd)"; }
done
[ -n "$WBC" ] && [ -d "$WBC/gear_sonic_deploy" ] || {
  echo "no GR00T-WholeBodyControl checkout found: set GR00T_WBC_DIR"; exit 1; }
if [ -z "${CUDA_RUNTIME_LIB:-}" ]; then
  for _c in "$REPO"/.venv/lib/python3.*/site-packages/nvidia/cuda_runtime/lib; do
    [ -d "$_c" ] && CUDA_RUNTIME_LIB="$_c"
  done
fi
mkdir -p /tmp/fiatlux-xr
for p in $(pgrep -f "run_sim_loo[p]") $(pgrep -f "g1_deploy_onnx_re[f]") \
         $(pgrep -f "pico_manager_thread_serve[r]") $(pgrep -f "deploy.s[h] --input-type"); do
  kill -9 "$p" 2>/dev/null || true
done
sleep 3
cd "$WBC"
export DISPLAY="${DISPLAY:-:1001}"
nohup .venv_sim/bin/python gear_sonic/scripts/run_sim_loop.py > /tmp/fiatlux-xr/gear_sim.log 2>&1 &
sleep 8
cd gear_sonic_deploy
export TensorRT_ROOT=$HOME/TensorRT onnxruntime_ROOT=$HOME/onnxruntime
export LD_LIBRARY_PATH=$HOME/TensorRT/lib:$HOME/onnxruntime/lib:${CUDA_RUNTIME_LIB:+$CUDA_RUNTIME_LIB:}${LD_LIBRARY_PATH:-}
echo "Y" | nohup bash deploy.sh --input-type zmq_manager sim > /tmp/fiatlux-xr/gear_deploy.log 2>&1 &
sleep 5
cd "$WBC"
nohup .venv_teleop/bin/python gear_sonic/scripts/pico_manager_thread_server.py --manager > /tmp/fiatlux-xr/gear_pico.log 2>&1 &
start=$(date +%s)
until [ $(( $(date +%s) - start )) -ge 150 ] || grep -q "Init Done" /tmp/fiatlux-xr/gear_deploy.log; do sleep 5; done
S=$(pgrep -cf "run_sim_loo[p]"); P=$(grep -c "Init Done" /tmp/fiatlux-xr/gear_deploy.log || true); T=$(pgrep -cf "pico_manager_thread_serve[r]")
echo "RESULT sim=$S policy_init=$P streamer=$T"
