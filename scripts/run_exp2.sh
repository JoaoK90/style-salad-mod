#!/usr/bin/env bash
# Experiment 2 (HTI, 2026-11-20): new baseline, isolated weight tests,
# conditional loss from the baseline @150 and alpha sweep.
#
# Run on the VM, from the style-salad root, with the conda env active:
#   bash scripts/run_exp2.sh                       # everything, in the order below
#   bash scripts/run_exp2.sh check                 # only checks environment and configs
#   bash scripts/run_exp2.sh conditional alpha     # selected stages
# Stages: check baseline conditional alpha sweeps summary
#
# To keep it running after leaving SSH:
#   mkdir -p artifacts/exp2_logs
#   nohup bash scripts/run_exp2.sh > artifacts/exp2_logs/run_all.log 2>&1 &
#
# Safe to re-run after a crash: finished trainings, evaluations and generations
# are skipped. A training interrupted midway is moved to
# <folder>.interrupted_<date> and restarted from scratch.
#
# Optional variables: PYTHON, KEEP_LATEST=1 (keeps latest.ckpt),
# MOMASK_BVH_DIR (BVH converter), REF_MOTION_ID, CAPTION, GEN_SEED.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python}"
TOOLS="scripts/exp2_tools.py"
LOG_DIR="artifacts/exp2_logs"
EVAL_DIR="artifacts/evaluation"
INFER_DIR="artifacts/hti_inference"
KEEP_LATEST="${KEEP_LATEST:-0}"

# Same reference and caption as the previous "drunk1" inferences.
REF_MOTION_ID="${REF_MOTION_ID:-031871}"
CAPTION="${CAPTION:-a person walks forward}"
GEN_SEED="${GEN_SEED:-42}"

BASELINE="exp2_baseline"
INFERENCE_ONLY=(exp2_tw12-5 exp2_sw5 exp2_sg0)
SWEEPS=(exp2_tw12-5 exp2_sw5 exp2_sg0 exp2_lstyle0-5 exp2_lstyle2 exp2_supcon0 exp2_supcon4)
CONDITIONAL="exp2_conditional"
ALPHAS=(0 0.25 0.5 0.75 1)

mkdir -p "${LOG_DIR}"

log()  { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/timeline.log"; }
warn() { log "WARNING: $*"; }
die()  { log "ERROR: $*"; exit 1; }

# run_logged <log_name> <command...>: saves the output to artifacts/exp2_logs/<name>.log
run_logged() {
  local name="$1"; shift
  local start=${SECONDS}
  log "START  ${name}"
  if "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"; then
    log "END    ${name} ($(( (SECONDS - start) / 60 )) min)"
  else
    log "FAILED ${name} ($(( (SECONDS - start) / 60 )) min); see ${LOG_DIR}/${name}.log"
    return 1
  fi
}

set_aside_incomplete() {
  local run="$1" stamp path
  stamp="$(date '+%Y%m%d_%H%M%S')"
  for path in "outputs/${run}" "checkpoints/t2sm/${run}" "artifacts/tensorboard/${run}"; do
    if [[ -e "${path}" ]]; then
      mv "${path}" "${path}.interrupted_${stamp}"
      warn "leftovers of an incomplete training moved to ${path}.interrupted_${stamp}"
    fi
  done
}

# train_run <run> <last_epoch>
train_run() {
  local run="$1" final="$2"
  local ckpt_dir="checkpoints/t2sm/${run}"
  local final_ckpt
  final_ckpt="${ckpt_dir}/$(printf 'epoch_%04d.ckpt' "${final}")"
  if [[ -f "${final_ckpt}" ]]; then
    log "SKIP   training ${run}: ${final_ckpt} already exists"
    return 0
  fi
  set_aside_incomplete "${run}"
  run_logged "train_${run}" "${PYTHON}" -m style_salad.training.train --config "configs/${run}.yaml" || return 1
  [[ -f "${final_ckpt}" ]] || { warn "${final_ckpt} was not created"; return 1; }
  if [[ "${KEEP_LATEST}" != "1" ]]; then
    "${PYTHON}" "${TOOLS}" prune-latest "${ckpt_dir}/latest.ckpt" "${final_ckpt}" 2>&1 \
      | tee -a "${LOG_DIR}/timeline.log" || warn "could not check/remove ${ckpt_dir}/latest.ckpt"
  fi
  return 0
}

# evaluate_run <config> <csv_in_artifacts/evaluation> [extra evaluate args]
evaluate_run() {
  local run="$1" csv="$2"; shift 2
  if [[ -f "${EVAL_DIR}/${csv}" ]]; then
    log "SKIP   evaluation ${csv}: already exists"
    return 0
  fi
  run_logged "eval_${csv%.csv}" "${PYTHON}" -m style_salad.evaluation.evaluate \
    --config "configs/${run}.yaml" --csv_name "${csv}" "$@"
}

# generate_run <config> <folder_in_artifacts/hti_inference> [extra generate args]
generate_run() {
  local run="$1" name="$2"; shift 2
  local out="${INFER_DIR}/${name}"
  if [[ -f "${out}/sample00_rep00.bvh" ]]; then
    log "SKIP   generation ${name}: already exists"
    return 0
  fi
  run_logged "gen_${name}" env CONFIG="configs/${run}.yaml" REF_MOTION_ID="${REF_MOTION_ID}" \
    CAPTION="${CAPTION}" NUM_SAMPLES=2 OUTPUT_LENGTH=120 NUM_INFERENCE_STEPS=50 OUTPUT_DIR="${out}" \
    bash scripts/generate.sh --seed "${GEN_SEED}" "$@"
}

stage_check() {
  log "== Environment and config check"
  "${PYTHON}" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0))" \
    || die "PyTorch with CUDA not found; activate the conda environment"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
  "${PYTHON}" "${TOOLS}" check-configs || die "configs with unexpected differences"
  local asset
  for asset in checkpoints/t2m/t2m_denoiser_vpred_vaegelu/opt.txt checkpoints/t2m/t2m_vae_gelu/opt.txt \
               checkpoints/style_classifier/style_classifier.pt checkpoints/t2m/text_mot_match/model/finest.tar \
               dataset/100style/new_joint_vecs dataset/humanml3d/new_joint_vecs; do
    [[ -e "${asset}" ]] || die "required file not found: ${asset}"
  done
  local momask="${MOMASK_BVH_DIR:-${REPO_ROOT}/../momask-bvh}"
  [[ -f "${momask}/visualization/joints2bvh.py" ]] \
    || warn "BVH converter not found in ${momask}; generations will fail, trainings will not"
  "${PYTHON}" -m unittest discover -s tests -p 'test_loss_conditional.py' 2>&1 | tail -3 \
    || die "conditional loss tests failed"
}

stage_baseline() {
  log "== Baseline: 300 epochs, checkpoints at 150 and 300"
  train_run "${BASELINE}" 300 || die "the baseline is required by the other stages"
  local ep run
  for ep in 0150 0300; do
    evaluate_run "${BASELINE}" "exp2_baseline_ep${ep}.csv" --checkpoint "epoch_${ep}.ckpt" || warn "evaluation failed"
    generate_run "${BASELINE}" "drunk1_exp2_baseline_ep${ep}" \
      --checkpoint_path "checkpoints/t2sm/${BASELINE}/epoch_${ep}.ckpt" || warn "generation failed"
  done
  # Controls: the SAME baseline checkpoint, evaluated with the inference setting of
  # each inference-only test. Separates the effect of training from that of inference.
  # The SG 0 one is also the starting point of the alpha sweep.
  for run in "${INFERENCE_ONLY[@]}"; do
    evaluate_run "${run}" "exp2_baseline_ep0150_as_${run#exp2_}.csv" \
      --checkpoint_path "checkpoints/t2sm/${BASELINE}/epoch_0150.ckpt" || warn "evaluation failed"
  done
}

stage_conditional() {
  log "== Conditional loss from ${BASELINE} @150"
  [[ -f "checkpoints/t2sm/${BASELINE}/epoch_0150.ckpt" ]] || die "run the baseline stage first"
  train_run "${CONDITIONAL}" 150 || die "conditional training failed"
}

stage_alpha() {
  log "== Alpha sweep: ${ALPHAS[*]}"
  [[ -f "checkpoints/t2sm/${CONDITIONAL}/epoch_0150.ckpt" ]] || die "run the conditional stage first"
  local a
  for a in "${ALPHAS[@]}"; do
    evaluate_run "${CONDITIONAL}" "exp2_conditional_ep0150_alpha${a}.csv" --alpha "${a}" || warn "evaluation failed"
    generate_run "${CONDITIONAL}" "drunk1_exp2_conditional_alpha${a}" --alpha "${a}" || warn "generation failed"
  done
}

stage_sweeps() {
  log "== Isolated tests (150 epochs each)"
  local run
  for run in "${SWEEPS[@]}"; do
    if ! train_run "${run}" 150; then
      warn "training ${run} failed; moving on to the next one"
      continue
    fi
    evaluate_run "${run}" "${run}_ep0150.csv" || warn "evaluation failed"
    generate_run "${run}" "drunk1_${run}" || warn "generation failed"
  done
}

stage_summary() {
  log "== Summary"
  "${PYTHON}" "${TOOLS}" summary || warn "summary failed"
}

STAGES=("$@")
[[ ${#STAGES[@]} -gt 0 ]] || STAGES=(check baseline conditional alpha sweeps summary)
for stage in "${STAGES[@]}"; do
  case "${stage}" in
    check|baseline|conditional|alpha|sweeps|summary) "stage_${stage}" ;;
    *) die "unknown stage: ${stage} (use: check baseline conditional alpha sweeps summary)" ;;
  esac
done
log "Done: ${STAGES[*]}"
