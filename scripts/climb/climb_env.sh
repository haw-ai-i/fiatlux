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
# CLIP, SONIC_TOKENS; TASK_EXPERT, TASK_CLIP, TASK_TOKENS for the per-task drivers): nothing is downloaded then.
export FIATLUX_MODELS_DIR=${FIATLUX_MODELS_DIR:-$HOME/.cache/fiatlux_models}
export HF_EXPERTS_REPO=${HF_EXPERTS_REPO:-haw-ai-i/fiatlux-ladderman-climb-experts}
export HF_CHAIN_REPO=${HF_CHAIN_REPO:-haw-ai-i/fiatlux-psi0-chain-s09s10}
hf_fetch() {  # hf_fetch REPO PATH: print the local path of PATH (a file or a folder) in REPO, downloading it the first time
    # A marker per fetched PATH, not the path's existence, says "done": fetching one file of a folder creates the folder,
    # and an existence check would then skip the rest of it (S04's clip once arrived as only its sonic_tokens.npz).
    local dir="$FIATLUX_MODELS_DIR/${1#*/}" mark="$FIATLUX_MODELS_DIR/${1#*/}/.fetched/${2//\//%}"
    if [ ! -e "$mark" ]; then
        "$FIATLUX_PY" -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=[sys.argv[3], sys.argv[3] + "/*"])' \
            "$1" "$dir" "$2" > /dev/null 2>&1
        [ -e "$dir/$2" ] || { echo "climb_env: could not fetch $2 from $1 (HF token? access?); set the variable to a local copy" >&2; return 1; }
        mkdir -p "${mark%/*}" && touch "$mark"
    fi
    echo "$dir/$2"
}
export EXPERT_CKPT=${EXPERT_CKPT:-$(hf_fetch "$HF_EXPERTS_REPO" S10-ClimbWithBulb/bulb36ws/checkpoint_21600.pt)}  # the S10 expert
export CLIP=${CLIP:-$(hf_fetch "$HF_EXPERTS_REPO" S10-ClimbWithBulb/clip_bulb36rf)}                          # the clip it tracks
export SONIC_TOKENS=${SONIC_TOKENS:-$(hf_fetch "$HF_EXPERTS_REPO" S10-ClimbWithBulb/clip_bulb36rf/sonic_tokens.npz)}  # its SONIC tokens
export TAKES_LIST=${TAKES_LIST:-$CLIMB_DATA/s09_takes.txt}      # the S09 VR takes, one run.h5 per line
export SONIC_FT=${SONIC_FT:-$CLIMB_DATA/sonic_ft}               # SONIC fine-tune workspace
export SIM_LOCK=${SIM_LOCK:-$CLIMB_DATA/work/.sim.lock}         # one local simulator at a time
mkdir -p "$(dirname "$SIM_LOCK")"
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
# The four climb subtasks, for drivers that take a task (collect_demos.sh, collect_dagger.sh, the DAgger loop): each one's
# env, LadderMan expert, clip and the record_climb.py flags its expert's demos were recorded with.
CLIMB_TASKS="S02 S04 S10 S12"
climb_task() {  # climb_task <S02|S04|S10|S12>: sets TASK_ENV TASK_HF (folder in the experts repo) TASK_CK TASK_CLIPNAME
  #                                           TASK_MAX (step budget) TASK_NOISE_STOP TASK_ARGS (record_climb.py flags)
  #                                           TASK_EFFORT (Dex3 finger effort, N.m; the driver exports it)
  # Finger effort: S04's expert descends with its left hand hooked on the rail and its demos were recorded at 0.86 N.m,
  # the real Dex3-1's driving torque; at the benchmark's 0.1 the hand lets go of the rail at ~50 N and the descent
  # stalls a tread up (measured 2026-12-14: room 0 stalls at 0.1, passes at 0.86). TASK_FINGER_EFFORT overrides.
  local ramp=(--right_curl 0.9 --residual_ramp 100 --ramp_joints "(waist|left_(shoulder|elbow)|right_(shoulder|elbow)).*") extra
  case $1 in
    S02) TASK_ENV=FIATLUX-S02-ClimbLadder-v0; TASK_HF=S02-ClimbLadder; TASK_CK=edge88h4/checkpoint_15300.pt
         TASK_CLIPNAME=edge88; TASK_MAX=2300; TASK_NOISE_STOP=1500; TASK_EFFORT=0.1; extra=() ;;
    S04) TASK_ENV=FIATLUX-S04-DescendWithBulb-v0; TASK_HF=S04-DescendWithBulb; TASK_CK=descbulb05hk/checkpoint_20699.pt
         TASK_CLIPNAME=descbulb05; TASK_MAX=2300; TASK_NOISE_STOP=1600; TASK_EFFORT=0.86
         extra=(--curl_ramp 1 --left_grip 0.9 --left_grip_always --gate_table 300 "${ramp[@]}") ;;
    S10) TASK_ENV=FIATLUX-S10-ClimbWithBulb-v0; TASK_HF=S10-ClimbWithBulb; TASK_CK=bulb36ws/checkpoint_21600.pt
         TASK_CLIPNAME=bulb36rf; TASK_MAX=2800; TASK_NOISE_STOP=1900; TASK_EFFORT=0.1
         extra=(--gate_table 500 "${ramp[@]}") ;;
    S12) TASK_ENV=FIATLUX-S12-ClimbDown-v0; TASK_HF=S12-ClimbDown; TASK_CK=desc01fx/checkpoint_15600.pt
         TASK_CLIPNAME=desc01; TASK_MAX=2300; TASK_NOISE_STOP=1480; TASK_EFFORT=0.1; extra=() ;;
    *) echo "climb_task: unknown task '$1' ($CLIMB_TASKS)" >&2; return 2 ;;
  esac
  TASK_EFFORT=${TASK_FINGER_EFFORT:-$TASK_EFFORT}
  TASK_ARGS=(--task "$TASK_ENV" --step_ladder --asset_meta "$CLIMB/ladderman_port/asset_meta_edge72.json" --robot dex3
    --episodes 1 --print_every 500 "${extra[@]}")
}
task_tokens() {  # task_tokens <task>: local path of the task clip's SONIC tokens (downloaded the first time)
  climb_task "$1" && hf_fetch "$HF_EXPERTS_REPO" "$TASK_HF/clip_$TASK_CLIPNAME/sonic_tokens.npz"
}
task_inputs() {  # after climb_task: TASK_EXPERT, TASK_CLIP, TASK_TOKENS as local paths. Set any of them yourself to use
  #              your own copy (nothing is downloaded for it); DEMO_CKPT / DEMO_CLIP are older names for the first two.
  TASK_EXPERT=${TASK_EXPERT:-${DEMO_CKPT:-$(hf_fetch "$HF_EXPERTS_REPO" "$TASK_HF/$TASK_CK")}} || return 1
  TASK_CLIP=${TASK_CLIP:-${DEMO_CLIP:-$(hf_fetch "$HF_EXPERTS_REPO" "$TASK_HF/clip_$TASK_CLIPNAME")}} || return 1
  TASK_TOKENS=${TASK_TOKENS:-$(hf_fetch "$HF_EXPERTS_REPO" "$TASK_HF/clip_$TASK_CLIPNAME/sonic_tokens.npz")} || return 1
}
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
