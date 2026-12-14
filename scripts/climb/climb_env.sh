# Shared settings for the climb / SONIC shell drivers (dagger/, steering/, walk/). Sourced, never run.
# Every path can be overridden from the environment; the defaults assume the usual sibling checkouts:
#   <parent>/fiatlux-climb (this repo)   <parent>/fiatlux (benchmark venv + assets)   <parent>/LadderMan (climb expert)
CLIMB_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export CLIMB_REPO
export CLIMB_DATA=${CLIMB_DATA:-$HOME/psi0_ft/climb}            # bags, clips, SONIC fine-tune runs, work files
export LADDERMAN_DIR=${LADDERMAN_DIR:-$CLIMB_REPO/../LadderMan}
export FIATLUX_PY=${FIATLUX_PY:-$CLIMB_REPO/../fiatlux/.venv/bin/python}
export FIATLUX_ASSETS_DIR=${FIATLUX_ASSETS_DIR:-$CLIMB_REPO/../fiatlux/assets}
# Checkpoints and run inputs default to the haw-ai-i Hugging Face repos (private: needs an HF token with access to the
# org), downloaded once into $FIATLUX_MODELS_DIR. To use a copy kept elsewhere, set the variable itself (EXPERT_CKPT,
# CLIP, SONIC_TOKENS): nothing is downloaded then.
export FIATLUX_MODELS_DIR=${FIATLUX_MODELS_DIR:-$HOME/.cache/fiatlux_models}
export HF_EXPERTS_REPO=${HF_EXPERTS_REPO:-haw-ai-i/fiatlux-ladderman-climb-experts}
export HF_CHAIN_REPO=${HF_CHAIN_REPO:-haw-ai-i/fiatlux-psi0-chain-s09s10}
hf_fetch() {  # hf_fetch REPO PATH: print the local path of PATH (a file or a folder) in REPO, downloading it the first time
    local dir="$FIATLUX_MODELS_DIR/${1#*/}"
    if [ ! -e "$dir/$2" ]; then
        "$FIATLUX_PY" -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=[sys.argv[3], sys.argv[3] + "/*"])' \
            "$1" "$dir" "$2" > /dev/null 2>&1
        [ -e "$dir/$2" ] || { echo "climb_env: could not fetch $2 from $1 (HF token? access?); set the variable to a local copy" >&2; return 1; }
    fi
    echo "$dir/$2"
}
export EXPERT_CKPT=${EXPERT_CKPT:-$(hf_fetch "$HF_EXPERTS_REPO" S10-ClimbWithBulb/bulb36rf/checkpoint_20700.pt)}  # the S10 expert
export CLIP=${CLIP:-$(hf_fetch "$HF_EXPERTS_REPO" S10-ClimbWithBulb/clip_bulb36rf)}                       # the clip it tracks
export SONIC_TOKENS=${SONIC_TOKENS:-$(hf_fetch "$HF_CHAIN_REPO" run_inputs/clip_tokens.npz)}           # the clip's SONIC tokens
export TAKES_LIST=${TAKES_LIST:-$CLIMB_DATA/s09_takes.txt}      # the S09 VR takes, one run.h5 per line
export SONIC_FT=${SONIC_FT:-$CLIMB_DATA/sonic_ft}               # SONIC fine-tune workspace
export SIM_LOCK=${SIM_LOCK:-$CLIMB_DATA/work/.sim.lock}         # one local simulator at a time
export KOA_HOST=${KOA_HOST:-koa}
export KOA_EVAL=${KOA_EVAL:-/mnt/lustre/koa/scratch/${KOA_USER:-UNSET}/fiatlux_eval}   # Koa drivers check KOA_USER
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
export PYTHONPATH=$CLIMB_REPO/source/fiatlux_task
export FIATLUX_DEX3_FINGER_EFFORT=${FIATLUX_DEX3_FINGER_EFFORT:-0.1}   # the teleop takes' finger torque
CLIMB=$CLIMB_REPO/scripts/climb
# the record_climb.py arguments every S10 expert / SONIC climb run shares
CLIMB_ARGS=(--task FIATLUX-S10-ClimbWithBulb-v0 --checkpoint "$EXPERT_CKPT" --motion "$CLIP" --step_ladder
  --asset_meta "$CLIMB/ladderman_port/asset_meta_edge72.json" --robot dex3 --episodes 1 --print_every 500 --gate_table 500
  --right_curl 0.9 --residual_ramp 100 --ramp_joints "(waist|left_(shoulder|elbow)|right_(shoulder|elbow)).*")
koa() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$KOA_HOST" "$1" 2>/dev/null | grep -v "tput\|motd\|utils.sh"; }
# run one simulator job under the local lock; stop it once its log shows $2, kill the Kit tree after (Kit can hang on exit)
sim_run() {  # sim_run <log> <done pattern> <timeout s> -- <command...>
  local log=$1 pat=$2 to=$3; shift 4
  [ -n "${SLURM_JOB_ID:-}" ] && [ "$to" -lt 5400 ] && to=5400   # Koa: Isaac boots off Lustre can take 40 min when it is busy
  ( exec 9>"$SIM_LOCK"; flock 9
    timeout "$to" "$@" > "$log" 2>&1 9>&- & local pid=$!  # 9>&-: the lock is NOT inherited (Apptainer's fuse helpers outlive a killed run and would hold it)
    for _ in $(seq 1 $((to / 10))); do grep -aq "$pat\|Traceback" "$log" 2>/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 10; done
    sleep 15; pkill -9 -P $pid 2>/dev/null; kill $pid 2>/dev/null; wait $pid 2>/dev/null )
}
