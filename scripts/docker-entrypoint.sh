#!/usr/bin/env bash
# docker-entrypoint.sh — runs as PID 1 inside the container.
#
# Responsibilities:
#   1. Make sure the nnUNet_* env vars point at the expected /data paths
#      (so the user doesn't have to set them at `docker run` time).
#   2. Optionally pull the raw dataset from S3 if DATA_S3_URI is set.
#   3. Optionally start a background loop that syncs results back to S3.
#   4. Exec whatever command was passed (default: nnUNetv2_train --help).
#
# Everything is best-effort; if S3 env vars aren't set, we just skip those
# steps and assume the user mounted the data with `-v`.

set -euo pipefail

log() { printf '\n\e[1;34m[entrypoint]\e[0m %s\n' "$*"; }

export nnUNet_raw="${nnUNet_raw:-/data/raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-/data/preprocessed}"
export nnUNet_results="${nnUNet_results:-/data/results}"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

log "nnUNet_raw=$nnUNet_raw"
log "nnUNet_preprocessed=$nnUNet_preprocessed"
log "nnUNet_results=$nnUNet_results"

# Quick GPU/torch sanity print — surfaces driver/CUDA problems immediately
python - <<'PY' || true
import torch
print(f"[entrypoint] torch {torch.__version__}  cuda_available={torch.cuda.is_available()}  "
      f"device_count={torch.cuda.device_count()}  "
      f"device_name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
PY

# ── Optional: pull the raw dataset from S3 ───────────────────────────────
# Set DATA_S3_URI at `docker run` time to enable. Two forms:
#   folder:  -e DATA_S3_URI=s3://angiowave-nnunet-datasets/Dataset430/ \
#            -e DATASET_DIR=Dataset430_Angiography3d        (synced into $nnUNet_raw/$DATASET_DIR)
#   tarball: -e DATA_S3_URI=s3://angiowave-nnunet-datasets/Dataset440/Dataset440_AngiographyRevised.tar
#            (extracted into $nnUNet_raw; skipped if $nnUNet_raw/<tar basename> already exists)
if [ -n "${DATA_S3_URI:-}" ]; then
    case "$DATA_S3_URI" in
        *.tar|*.tar.gz|*.tgz)
            tar_name="$(basename "$DATA_S3_URI")"
            ds_name="${tar_name%%.t*}"
            if [ -d "${nnUNet_raw}/${ds_name}" ]; then
                log "${nnUNet_raw}/${ds_name} already present, skipping download"
            else
                log "Downloading ${DATA_S3_URI} and extracting into ${nnUNet_raw}/"
                aws s3 cp "$DATA_S3_URI" - --no-progress | tar -x -C "$nnUNet_raw" \
                    $( [[ "$tar_name" == *gz ]] && echo -z )
                # macOS tar adds AppleDouble "._*" files; nnU-Net would count them as cases
                find "$nnUNet_raw/${ds_name}" -name '._*' -delete
            fi
            ;;
        *)
            ds_dir="${DATASET_DIR:-Dataset430_Angiography3d}"
            log "Syncing dataset from ${DATA_S3_URI} -> ${nnUNet_raw}/${ds_dir}/"
            aws s3 sync "${DATA_S3_URI}" "${nnUNet_raw}/${ds_dir}/" --no-progress
            ;;
    esac
fi

# ── Optional: background results-to-S3 sync loop ─────────────────────────
# Set RESULTS_S3_URI to enable; syncs every RESULTS_SYNC_INTERVAL seconds
# (default 600). Protects training progress from spot-instance interruptions.
if [ -n "${RESULTS_S3_URI:-}" ]; then
    interval="${RESULTS_SYNC_INTERVAL:-600}"
    log "Background results sync enabled: ${nnUNet_results} -> ${RESULTS_S3_URI} every ${interval}s"
    (
        while true; do
            sleep "$interval"
            aws s3 sync "${nnUNet_results}" "${RESULTS_S3_URI}" --no-progress \
                || echo "[entrypoint] WARN: results sync failed, will retry in ${interval}s"
        done
    ) &
fi

log "Executing: $*"
exec "$@"
