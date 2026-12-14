#!/usr/bin/env bash
# The 8-task Psi-0 fine-tune: one instruction-conditioned model over the eight
# subtasks that have VR demonstrations (S01 S03 S05 S06 S07 S08 S09 S11; the four climb legs have
# none). Three stages, each idempotent; run them in order:
#
#   HF_TOKEN=... scripts/psi0/multitask.sh prep   # takes -> SONIC tokens -> one pack, weights, warm start, CPU checks
#   scripts/psi0/multitask.sh train               # 12000 steps on the raw frame mix (EXP all8ft)
#   WEIGHTED=1 scripts/psi0/multitask.sh train    # the same with equal task weighting (EXP all8ftw)
#   RUN_DIR=~/psi0_ft/runs/finetune/<run> scripts/psi0/multitask.sh eval   # 8 tasks x seeds 0-9, scored
#
# Needs what docs/psi0_reproduce.md sections 1-2 set up (`scripts/psi0/setup.sh` steps 1-3: the
# Psi0 repo and venv, the released checkpoint, the SONIC ONNX models), `ffmpeg`, and one
# 24 GB GPU. Training needs the GPU to itself; eval runs Isaac Sim and one Psi-0 server together.
# Paths default to that page's layout and can be moved with the same variables.
#
# Same steps and settings as the runs reported on 2026-11-13: the finetune_s06.sh recipe
# unchanged (batch 8 x 2), PACK_ID all8_teleop, 12000 steps, a checkpoint every 2000 (7 kept),
# scored at ckpt_12000 with scripts/psi0/sweep.sh. Success rate over the 80 episodes:
#
#   raw mix   (all8ft):  S05 0.2  S06 0.9  S09 0.2, the other five 0  -> mean 0.163, subtask_score 0.177
#   weighted  (all8ftw): S05 0.2  S06 0.7  S09 0.1, the other five 0  -> mean 0.125, subtask_score 0.160
#
# The policy's flow-matching sampling is unseeded, so a re-run reproduces the distribution, not
# the same episodes (one seed has scored 0.00 and 1.00 on two passes).
set -euo pipefail

STAGE="${1:-}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOLS="${TOOLS:-$HOME/tools}"
FT="${FT:-$HOME/psi0_ft}"
PSI0_REPO="${PSI0_REPO:-$TOOLS/Psi0}"
CKPTS="${CKPTS:-$TOOLS/psi0_checkpoints}"
SONIC_DIR="${SONIC_DIR:-$TOOLS/sonic_models}"
PY="${PY:-$REPO/.venv/bin/python}"        # the fiatlux venv
PSI="$PSI0_REPO/.venv-psi/bin/python"      # the Psi0 venv
PACK_ID="${PACK_ID:-all8_teleop}"
PACK="$FT/packs/$PACK_ID"
RAW="$FT/raw_mt"
ENCODED="$FT/encoded_mt"
TASKS_JSON="$FT/tasks_$PACK_ID.json"
WEIGHTS_FILE="$FT/weights_$PACK_ID.txt"
INIT="$FT/init/psi_dream_40k"
BASE_RUN="$CKPTS/psi0/sonic-checkpoints/multi-task.psi-dream.2609092156"
HF_ROOT="2026-09-13-dex3-teleop-takes"
TASKS=(
    FIATLUX-S01-MoveLadder-Teleop-v0
    FIATLUX-S03-RemoveOldBulb-Teleop-v0
    FIATLUX-S05-CarryBulbToDisposal-Teleop-v0
    FIATLUX-S06-DisposeBulb-Teleop-v0
    FIATLUX-S07-ApproachNewBulb-Teleop-v0
    FIATLUX-S08-GrabNewBulb-Teleop-v0
    FIATLUX-S09-CarryBulbToLadder-Teleop-v0
    FIATLUX-S11-ScrewInBulb-Teleop-v0
)

# The fiatlux venv's editable install may point at another checkout; use this one's source.
export PYTHONPATH="$REPO/source/fiatlux_task:${PYTHONPATH:-}"

# The Hugging Face CLI: `hf` on PATH, else the one in the Psi0 venv (setup.sh step 1). Not the fiatlux .venv's:
# its hf (huggingface_hub 1.16 with typer 0.26) crashes on exit after a finished download and returns 1.
hf() {
    local bin
    bin="$(type -P hf || true)"
    [ -n "$bin" ] || [ ! -x "$PSI0_REPO/.venv-psi/bin/hf" ] || bin="$PSI0_REPO/.venv-psi/bin/hf"
    [ -n "$bin" ] || { echo "FATAL: no hf CLI (pip install 'huggingface_hub[cli]', or run setup.sh step 1)" >&2; return 1; }
    "$bin" "$@"
}
say() { echo "[multitask] $*"; }
die() { echo "[multitask] FATAL: $*" >&2; exit 1; }
cd "$REPO"

prep() {
    [ -x "$PSI" ] || die "no Psi0 venv at $PSI (scripts/psi0/setup.sh step 1)"
    [ -x "$PY" ] || die "no fiatlux venv at $PY (set PY)"
    local encoder="$SONIC_DIR/policy/release/model_encoder.onnx"
    [ -s "$encoder" ] || die "no $encoder (scripts/psi0/setup.sh step 3)"
    [ -s "$BASE_RUN/checkpoints/ckpt_40000/model.safetensors" ] || die "no released checkpoint (setup.sh step 2)"

    # 1. the success takes of each task, from the private teleop dataset
    for task in "${TASKS[@]}"; do
        local sub="$HF_ROOT/$task/dex3/hdf5/vr"
        if [ ! -d "$RAW/$task" ]; then
            : "${HF_TOKEN:?set HF_TOKEN for the private teleop dataset}"
            hf download haw-ai-i/fiatlux-teleoperation --repo-type dataset \
                --include "$sub/success/*" --local-dir "$FT/_hf_teleop"
            mkdir -p "$RAW/$task"
            for take in "$FT/_hf_teleop/$sub/success"/*/; do
                [ -d "$take" ] && ln -sfn "${take%/}" "$RAW/$task/$(basename "$take")"
            done
        fi
        local n
        n=$(find "$RAW/$task" -mindepth 1 -maxdepth 1 | wc -l)
        [ "$n" -gt 0 ] || die "no success takes for $task"
        say "$task: $n takes"
    done

    # 2. SONIC tokens, state and finger targets per take (50 Hz)
    "$PY" scripts/psi0/encode_sonic_tokens.py --check-stand --encoder "$encoder"
    for task in "${TASKS[@]}"; do
        [ -d "$ENCODED/$task" ] || "$PY" scripts/psi0/encode_sonic_tokens.py \
            --takes "$RAW/$task" --out "$ENCODED/$task" --encoder "$encoder"
        say "encoded $task: $(find "$ENCODED/$task" -name '*.npz' | wc -l)"
    done

    # 3. one pack, each task under the sentence the benchmark serves at eval
    "$PSI" scripts/psi0/dump_task_instructions.py --repo "$REPO" --tasks "${TASKS[@]}" --out "$TASKS_JSON"
    [ -s "$PACK/meta/stats_psi0.json" ] || "$PSI" scripts/psi0/build_psi0_pack_multitask.py \
        --encoded-root "$ENCODED" --takes-root "$RAW" --out "$PACK" \
        --ckpt-run-dir "$BASE_RUN" --tasks-json "$TASKS_JSON"
    say "pack: $PACK, $(wc -l < "$PACK/meta/tasks.jsonl") tasks"

    # 4. equal-task weights (used only by WEIGHTED=1 train)
    "$PSI" scripts/psi0/pack_task_weights.py --pack "$PACK"
    "$PSI" scripts/psi0/pack_task_weights.py --pack "$PACK" --format args > "$WEIGHTS_FILE"

    # 5. warm start from the released checkpoint, then the CPU checks
    [ -s "$INIT/model.safetensors" ] || PSI0_REPO="$PSI0_REPO" RUN="$BASE_RUN" HF_FROM="$FT/hf_from" OUT="$INIT" \
        bash scripts/psi0/export_warmstart.sh
    PSI0_REPO="$PSI0_REPO" PACK_ID="$PACK_ID" PACK_ROOT="$FT/packs" INIT_DIR="$INIT" DRY_RUN=1 \
        bash scripts/psi0/finetune_s06.sh
    PSI0_REPO="$PSI0_REPO" PACK_ID="$PACK_ID" PACK_ROOT="$FT/packs" INIT_DIR="$INIT" CHECK_INIT=1 \
        bash scripts/psi0/finetune_s06.sh
    say "prep done; next: scripts/psi0/multitask.sh train"
}

train() {
    [ -s "$PACK/meta/stats_psi0.json" ] || die "no pack at $PACK (run prep first)"
    local exp=all8ft weights=""
    if [ -n "${WEIGHTED:-}" ]; then
        [ -s "$WEIGHTS_FILE" ] || die "no $WEIGHTS_FILE (run prep first)"
        exp=all8ftw weights="$WEIGHTS_FILE"
    fi
    say "training $exp: 12000 steps, checkpoints every 2000 -> $FT/runs/finetune/"
    PSI0_REPO="$PSI0_REPO" PACK_ID="$PACK_ID" PACK_ROOT="$FT/packs" INIT_DIR="$INIT" OUT_DIR="$FT/runs" \
        EXP="${EXP:-$exp}" STEPS="${STEPS:-12000}" CKPT_EVERY="${CKPT_EVERY:-2000}" \
        MAX_CKPT_KEEP="${MAX_CKPT_KEEP:-7}" TASK_WEIGHTS_FILE="$weights" \
        bash scripts/psi0/finetune_s06.sh
}

eval_run() {
    : "${RUN_DIR:?set RUN_DIR to the training run dir (~/psi0_ft/runs/finetune/<run>)}"
    local step="${STEP:-12000}" port="${PORT:-8016}"
    local out="${PSI0_OUT:-logs/runs/psi0_$(basename "$RUN_DIR" | cut -d. -f1)_subtasks_n10}"
    [ -s "$RUN_DIR/checkpoints/ckpt_$step/model.safetensors" ] || die "no ckpt_$step in $RUN_DIR"
    # Psi0 re-reads argv.txt with line.split(), which breaks the instruction sentences in
    # --data.task_sample_weights apart and crashes tyro. The weights only build the training
    # sampler and nothing that serves the model reads them, so drop that line (original kept).
    if grep -q '^--data\.task_sample_weights' "$RUN_DIR/argv.txt" 2>/dev/null; then
        [ -f "$RUN_DIR/argv.txt.orig" ] || cp "$RUN_DIR/argv.txt" "$RUN_DIR/argv.txt.orig"
        sed -i '/^--data\.task_sample_weights/d' "$RUN_DIR/argv.txt"
        say "dropped --data.task_sample_weights from argv.txt for serving (argv.txt.orig kept)"
    fi
    mkdir -p "$out"
    say "serving $RUN_DIR ckpt_$step on :$port"
    PSI0_REPO="$PSI0_REPO" PSI0_RUN_DIR="$RUN_DIR" PSI0_CKPT_STEP="$step" PSI0_PORT="$port" \
        bash scripts/psi0/serve.sh > "$out/server.log" 2>&1 &
    local server=$!
    trap 'kill $server 2>/dev/null || true' EXIT
    local up=0
    for _ in $(seq 1 90); do
        curl -s -m 5 "localhost:$port/health" | grep -q ok && { up=1; break; }
        kill -0 "$server" 2>/dev/null || { tail -20 "$out/server.log"; die "server exited; see $out/server.log"; }
        sleep 5
    done
    [ "$up" = 1 ] || die "server never became healthy; see $out/server.log"
    # bags only: score.py reads the bag, and video costs ~2.3 GB of RAM per episode
    OMNI_KIT_ACCEPT_EULA=YES PY="$PY" PSI0_OUT="$out" PSI0_SPEC="psi0:localhost:$port" \
        SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}" VIDEO_SEEDS="${VIDEO_SEEDS:-}" \
        bash scripts/psi0/sweep.sh S01 S03 S05 S06 S07 S08 S09 S11
    "$PY" scripts/psi0/summarize.py "$out" | tee "$out/summary.txt"
}

case "$STAGE" in
    prep) prep ;;
    train) train ;;
    eval) eval_run ;;
    *) sed -n '2,10p' "$0"; exit 2 ;;
esac
