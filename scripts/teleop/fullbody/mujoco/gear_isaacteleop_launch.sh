#!/usr/bin/env bash
# GEAR-SONIC exactly per docs/source/tutorials/isaac_teleop_publisher_setup.md:
# MuJoCo + policy + streamer(--input-source isaac-teleop). Client = NVIDIA's HOSTED
# web client (https://nvidia.github.io/IsaacTeleop/client/), cert accepted at :48322.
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
LOGD=/tmp/fiatlux-xr
for p in $(pgrep -f "run_sim_loo[p]") $(pgrep -f "g1_deploy_onnx_re[f]") \
         $(pgrep -f "pico_manager_thread_serve[r]") $(pgrep -f "deploy.s[h] --input-type") \
         $(pgrep -f "isaacteleop.cloudx[r]") $(pgrep -f "scripts/teleop/sonic_teleop.p[y]") \
         $(pgrep -f "serve_client.p[y]"); do kill -9 "$p" 2>/dev/null || true; done
sleep 4
rm -f ~/.cloudxr/run/cloudxr.pid ~/.cloudxr/run/ipc_cloudxr ~/.cloudxr/run/runtime_started 2>/dev/null || true

cd "$WBC"
DISPLAY="${DISPLAY:-:1001}" nohup .venv_sim/bin/python gear_sonic/scripts/run_sim_loop.py > $LOGD/gear_sim.log 2>&1 &
sleep 8
cd gear_sonic_deploy
export TensorRT_ROOT=$HOME/TensorRT onnxruntime_ROOT=$HOME/onnxruntime
export LD_LIBRARY_PATH=$HOME/TensorRT/lib:$HOME/onnxruntime/lib:${CUDA_RUNTIME_LIB:+$CUDA_RUNTIME_LIB:}${LD_LIBRARY_PATH:-}
echo "Y" | nohup bash deploy.sh --input-type zmq_manager sim > $LOGD/gear_deploy.log 2>&1 &
sleep 5
cd "$WBC"
# full CloudXR env (the earlier working run had these; without them the in-process
# runtime starts and immediately exits -- IPC dir mismatch)
export CXR_HOST_VOLUME_PATH="$HOME/.cloudxr" CXR_INSTALL_DIR="$HOME/.cloudxr"
export NV_CXR_OUTPUT_DIR="$HOME/.cloudxr/logs" NV_CXR_RUNTIME_DIR="$HOME/.cloudxr/run"
export NV_CXR_ENABLE_PUSH_DEVICES=true NV_CXR_FILE_LOGGING=true
export XR_RUNTIME_JSON="$HOME/.cloudxr/openxr_cloudxr.json"
: "${NV_CXR_ENDPOINT_IP:?set NV_CXR_ENDPOINT_IP to the address the headset can reach}"
export NV_CXR_ENDPOINT_IP NV_CXR_MEDIA_PORT=47998
nohup .venv_teleop/bin/python gear_sonic/scripts/pico_manager_thread_server.py \
  --manager --input-source isaac-teleop > $LOGD/gear_pico.log 2>&1 &
start=$(date +%s)
until [ $(( $(date +%s) - start )) -ge 200 ] || grep -q "Init Done" $LOGD/gear_deploy.log; do sleep 5; done
for _ in $(seq 1 30); do ss -tln | grep -q ":48322" && break; sleep 2; done
sleep 3
echo "RESULT mujoco=$(pgrep -cf 'run_sim_loo[p]') policy_init=$(grep -c 'Init Done' $LOGD/gear_deploy.log || true) streamer=$(pgrep -cf 'pico_manager_thread_serve[r]') cxr48322=$(ss -tln | grep -c ':48322')"
grep -a "session initialized" $LOGD/gear_pico.log | tail -1
