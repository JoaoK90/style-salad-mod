#!/usr/bin/env bash
# Drunk <-> Neutral interpolation at epoch 10 and at epoch 150 (HTI, 2026-11-20).
#
#   bash scripts/run_interp.sh                    # Drunk <-> Neutral, epochs 10 and 150
#   STYLE_B=035071 bash scripts/run_interp.sh     # Drunk <-> Quail instead
#   bash scripts/run_interp.sh --mode lerp        # extra args go to style_interp.py
#
# 1. Trains configs/exp2_baseline_ckpts.yaml if it does not exist yet: the SAME config as
#    exp2_baseline, only up to epoch 10, without per-epoch SRA/FID (a few minutes). Since
#    training is deterministic, this is the baseline's own epoch 10.
# 2. Runs scripts/style_interp.py at epoch 10 (replay) and epoch 150 (exp2_baseline).
# Output: artifacts/hti_inference/interp_Drunk-Neutral_a_person_walks_forward/ (bvh/, CSVs, interp.png)
# Epoch-10 TSNE: outputs/exp2_baseline_ckpts/train/tsne3d_epoch010.png
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python}"
STYLE_A="${STYLE_A:-031871}"   # Drunk
STYLE_B="${STYLE_B:-034114}"   # Neutral
REPLAY="exp2_baseline_ckpts"
LOG_DIR="artifacts/exp2_logs"
mkdir -p "${LOG_DIR}"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/timeline.log"; }

early="checkpoints/t2sm/${REPLAY}/epoch_0010.ckpt"
late="checkpoints/t2sm/exp2_baseline/epoch_0150.ckpt"
[[ -f "${late}" ]] || { log "ERROR: ${late} does not exist"; exit 1; }

if [[ ! -f "${early}" ]]; then
  stamp="$(date '+%Y%m%d_%H%M%S')"
  for path in "outputs/${REPLAY}" "checkpoints/t2sm/${REPLAY}" "artifacts/tensorboard/${REPLAY}"; do
    if [[ -e "${path}" ]]; then
      mv "${path}" "${path}.interrupted_${stamp}"
      log "WARNING: incomplete ${path} moved to ${path}.interrupted_${stamp}"
    fi
  done
  log "START  train_${REPLAY} (10 epochs)"
  "${PYTHON}" -m style_salad.training.train --config "configs/${REPLAY}.yaml" 2>&1 | tee "${LOG_DIR}/train_${REPLAY}.log"
  log "END    train_${REPLAY}"
  [[ -f "${early}" ]] || { log "ERROR: ${early} was not created"; exit 1; }
  "${PYTHON}" scripts/exp2_tools.py prune-latest "checkpoints/t2sm/${REPLAY}/latest.ckpt" "${early}" || true
fi

log "START  interpolation (epochs 10 and 150)"
"${PYTHON}" scripts/style_interp.py --config configs/exp2_baseline.yaml \
  --style_a "${STYLE_A}" --style_b "${STYLE_B}" --checkpoints "ep010=${early}" "ep150=${late}" "$@" 2>&1 | tee "${LOG_DIR}/interp.log"
log "END    interpolation"
