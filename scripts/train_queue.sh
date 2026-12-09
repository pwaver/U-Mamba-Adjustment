#!/usr/bin/env bash
# train_queue.sh — run several nnU-Net trainings one after another on a single-GPU host,
# each in its own container from the umamba-ts image. Safe to re-run: finished jobs are
# skipped, interrupted jobs resume with --c, and missing plans are preprocessed first.
#
# Run on the EC2 host (not inside a container), detached so it survives SSH logout:
#   nohup bash scripts/train_queue.sh > ~/nnunet/queue.log 2>&1 &
#
# Jobs are "Trainer:Plans" pairs given as arguments; with none, the default four below run.
#
# Environment (defaults in brackets):
#   DATASET_ID [440]   CONFIG [2d]   FOLD [all]
#   IMAGE [umamba-ts:g5]             DATA_ROOT [$HOME/nnunet]  (raw/ preprocessed/ results/ inside)
#   DATA_S3_URI        tarball of the raw dataset, downloaded if $DATA_ROOT/raw/Dataset<ID>_* missing
#   RESULTS_S3_URI     if set, results are synced there every RESULTS_SYNC_INTERVAL [600] s and after each job
#   N_PROC_DA [4]      augmentation worker processes (nnUNet_n_proc_DA)
#   SMOKE_SECONDS      if set, each job is stopped after this many seconds (smoke test; resumable later)
#   SHUTDOWN_WHEN_DONE [0]  set to 1 to power the instance off when the queue completes

set -uo pipefail

DATASET_ID="${DATASET_ID:-440}"
CONFIG="${CONFIG:-2d}"
FOLD="${FOLD:-all}"
IMAGE="${IMAGE:-umamba-ts:g5}"
DATA_ROOT="${DATA_ROOT:-$HOME/nnunet}"
N_PROC_DA="${N_PROC_DA:-4}"
RESULTS_SYNC_INTERVAL="${RESULTS_SYNC_INTERVAL:-600}"

if [ "$#" -gt 0 ]; then
    JOBS=("$@")
else
    JOBS=(
        "nnUNetTrainerUMambaBot3_LowDoseContrastSim:nnUNetPlans"
        "nnUNetTrainer_LowDoseContrastSim:nnUNetResEncUNetPlans"
        "nnUNetTrainerUxLSTMBot_LowDose:nnUNetPlans"
        "nnUNetTrainerUNETR_LowDoseContrastSim:nnUNetPlans"
    )
fi

log() { printf '\n\e[1;32m[queue %s]\e[0m %s\n' "$(date '+%F %T')" "$*"; }

RAW="$DATA_ROOT/raw"; PRE="$DATA_ROOT/preprocessed"; RES="$DATA_ROOT/results"
mkdir -p "$RAW" "$PRE" "$RES"

run_in_image() {  # run a one-off command in the image with the standard mounts
    docker run --rm --gpus all --ipc=host \
        -v "$RAW":/data/raw -v "$PRE":/data/preprocessed -v "$RES":/data/results \
        -e nnUNet_n_proc_DA="$N_PROC_DA" \
        "$@"
}

dataset_dir() {  # print the Dataset<ID>_* folder name under $1, if any
    local d; d=$(ls -d "$1"/Dataset$(printf '%03d' "$DATASET_ID")_* 2>/dev/null | head -1)
    [ -n "$d" ] && basename "$d"
}

# ── 1. Raw data ──────────────────────────────────────────────────────────
if [ -z "$(dataset_dir "$RAW")" ]; then
    if [ -z "${DATA_S3_URI:-}" ]; then
        echo "ERROR: no Dataset${DATASET_ID}_* in $RAW and DATA_S3_URI not set" >&2; exit 1
    fi
    log "Downloading $DATA_S3_URI into $RAW"
    aws s3 cp "$DATA_S3_URI" - --no-progress | tar -x -C "$RAW" || { echo "ERROR: download failed" >&2; exit 1; }
fi
DS="$(dataset_dir "$RAW")"
# macOS tar adds AppleDouble "._*" files; nnU-Net would count them as extra cases.
find "$RAW/$DS" -name '._*' -delete
log "Dataset: $DS   config: $CONFIG   fold: $FOLD   image: $IMAGE"

# ── 2. Plans / preprocessing (once per plans identifier) ─────────────────
declare -A PLANNER=( [nnUNetPlans]=ExperimentPlanner [nnUNetResEncUNetPlans]=ResEncUNetPlanner )
verify_flag="--verify_dataset_integrity"
for job in "${JOBS[@]}"; do
    plans="${job#*:}"
    if [ -f "$PRE/$DS/$plans.json" ] && [ -d "$PRE/$DS/${plans}_${CONFIG}" ]; then continue; fi
    planner="${PLANNER[$plans]:-}"
    if [ -z "$planner" ]; then echo "ERROR: don't know which planner makes $plans" >&2; exit 1; fi
    log "Planning + preprocessing $plans with $planner"
    # NB: -overwrite_plans_name must be explicit; its default (nnUNetPlans) would otherwise
    #     make the ResEnc planner overwrite the default plans.
    run_in_image "$IMAGE" nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c "$CONFIG" -np 4 \
        -pl "$planner" -overwrite_plans_name "$plans" $verify_flag \
        || { echo "ERROR: preprocessing for $plans failed" >&2; exit 1; }
    verify_flag=""
done

# ── 3. Training queue ────────────────────────────────────────────────────
sync_results() {
    [ -n "${RESULTS_S3_URI:-}" ] && aws s3 sync "$RES" "$RESULTS_S3_URI" --no-progress >/dev/null \
        || true
}

declare -a SUMMARY=()
for job in "${JOBS[@]}"; do
    trainer="${job%%:*}"; plans="${job#*:}"
    out="$RES/$DS/${trainer}__${plans}__${CONFIG}/fold_${FOLD}"
    name="q-${trainer,,}"; name="${name//_/-}"; name="${name:0:60}"

    if [ -f "$out/checkpoint_final.pth" ]; then
        log "SKIP $trainer ($plans): already finished"; SUMMARY+=("done(skipped)  $trainer"); continue
    fi
    cont=""; [ -f "$out/checkpoint_latest.pth" ] && cont="--c"

    log "START $trainer  plans=$plans  ${cont:+(resuming)}"
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" --gpus all --ipc=host \
        -v "$RAW":/data/raw -v "$PRE":/data/preprocessed -v "$RES":/data/results \
        -e nnUNet_n_proc_DA="$N_PROC_DA" \
        -e RESULTS_S3_URI="${RESULTS_S3_URI:-}" -e RESULTS_SYNC_INTERVAL="$RESULTS_SYNC_INTERVAL" \
        "$IMAGE" nnUNetv2_train "$DATASET_ID" "$CONFIG" "$FOLD" -tr "$trainer" -p "$plans" $cont >/dev/null

    if [ -n "${SMOKE_SECONDS:-}" ]; then
        timeout "$SMOKE_SECONDS" docker wait "$name" >/dev/null 2>&1 || docker stop -t 60 "$name" >/dev/null
        docker logs --tail 25 "$name"
        SUMMARY+=("smoke  $trainer"); docker rm "$name" >/dev/null; sync_results; continue
    fi

    rc="$(docker wait "$name")"
    docker logs --tail 40 "$name" > "$RES/${name}.last.log" 2>&1
    docker rm "$name" >/dev/null
    sync_results
    if [ "$rc" = "0" ] && [ -f "$out/checkpoint_final.pth" ]; then
        log "DONE $trainer"; SUMMARY+=("done  $trainer")
    else
        log "FAILED $trainer (exit $rc) — tail in $RES/${name}.last.log; re-run the queue to resume"
        SUMMARY+=("FAILED(rc=$rc)  $trainer")
    fi
done

log "Queue summary:"; printf '  %s\n' "${SUMMARY[@]}"

if [ "${SHUTDOWN_WHEN_DONE:-0}" = "1" ] && [ -z "${SMOKE_SECONDS:-}" ]; then
    log "Shutting down instance in 2 minutes (SHUTDOWN_WHEN_DONE=1)"
    sudo shutdown -h +2
fi
