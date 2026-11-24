#!/usr/bin/env bash
# One inference per experiment-2 training (HTI, 2026-11-20) and collection of the BVHs.
#
# Run on the VM, from the style-salad root, with the conda env active:
#   bash scripts/infer_exp2.sh
#   REF_MOTION_ID=035071 bash scripts/infer_exp2.sh      # another reference (035071 = Quail)
#
# Inferences (only those whose checkpoint exists; the others are skipped with a warning):
#   baseline @150 and @300, the 7 isolated tests @150 and the conditional @150 with
#   alpha = 0, 0.25, 0.5, 0.75 and 1. Each config uses its own inference weights.
#
# Output: artifacts/hti_inference/exp2_<ref>_<caption>/
#   <run>/          full output of each inference (mp4, npy, bvh, metadata.json)
#   bvh/            ONLY the .bvh files: ref_<ref>.bvh (reference, once) + <run>_sNN.bvh (generated)
#   manifest.csv    where each .bvh came from (checkpoint, weights, alpha, seed)
# In the generator, sample00 is the reference clip; sample01 onwards are generated.
#
# Re-running skips inferences already done with the same parameters (FORCE=1 redoes all).
# Variables: REF_MOTION_ID, CAPTION, GEN_SEED, NUM_SAMPLES (includes the reference),
# OUTPUT_LENGTH, NUM_INFERENCE_STEPS, PYTHON, MOMASK_BVH_DIR, FORCE.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python}"
REF_MOTION_ID="${REF_MOTION_ID:-031871}"
CAPTION="${CAPTION:-a person walks forward}"
GEN_SEED="${GEN_SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-2}"
OUTPUT_LENGTH="${OUTPUT_LENGTH:-120}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
FORCE="${FORCE:-0}"

(( NUM_SAMPLES >= 2 )) || { echo "NUM_SAMPLES must be >= 2 (slot 0 is the reference)." >&2; exit 1; }
CAPTION_SLUG="$(printf '%s' "${CAPTION}" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '_' | sed 's/^_//; s/_$//')"
ROOT="artifacts/hti_inference/exp2_${REF_MOTION_ID}_${CAPTION_SLUG}"
mkdir -p "${ROOT}"
LOG="${ROOT}/infer.log"

log()  { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG}"; }

# label | config | checkpoint | alpha (empty = no alpha)
RUNS=(
  "baseline_ep0150|exp2_baseline|checkpoints/t2sm/exp2_baseline/epoch_0150.ckpt|"
  "baseline_ep0300|exp2_baseline|checkpoints/t2sm/exp2_baseline/epoch_0300.ckpt|"
)
for run in tw12-5 sw5 sg0 lstyle0-5 lstyle2 supcon0 supcon4; do
  RUNS+=("${run}|exp2_${run}|checkpoints/t2sm/exp2_${run}/epoch_0150.ckpt|")
done
for pair in 0:0.00 0.25:0.25 0.5:0.50 0.75:0.75 1:1.00; do   # value:label (sorts well in the folder)
  RUNS+=("conditional_alpha${pair#*:}|exp2_conditional|checkpoints/t2sm/exp2_conditional/epoch_0150.ckpt|${pair%%:*}")
done

# Is there already a complete inference with exactly these parameters?
already_done() {
  local out="$1" ckpt="$2" alpha="$3"
  [[ "${FORCE}" != "1" && -f "${out}/metadata.json" ]] || return 1
  "${PYTHON}" - "${out}" "${ckpt}" "${alpha}" "${REF_MOTION_ID}" "${CAPTION}" "${GEN_SEED}" \
      "${NUM_SAMPLES}" "${OUTPUT_LENGTH}" "${NUM_INFERENCE_STEPS}" << 'PY'
import json, sys
from pathlib import Path
out, ckpt, alpha, ref, caption, seed, n, length, steps = sys.argv[1:]
m = json.loads((Path(out) / "metadata.json").read_text())
same = (m.get("checkpoint") == ckpt and str(m.get("ref_motion_id")) == ref and m.get("caption") == caption
        and int(m.get("seed")) == int(seed) and int(m.get("num_samples")) == int(n)
        and int(m.get("output_length")) == int(length) and int(m.get("num_inference_steps")) == int(steps)
        and (alpha == "" or abs(float(m.get("alpha")) - float(alpha)) < 1e-9))
bvhs = all((Path(out) / f"sample{i:02d}_rep00.bvh").is_file() for i in range(int(n)))
sys.exit(0 if same and bvhs else 1)
PY
}

log "Reference ${REF_MOTION_ID}, caption \"${CAPTION}\", seed ${GEN_SEED}, ${NUM_SAMPLES} slots, ${OUTPUT_LENGTH} frames -> ${ROOT}"
failed=()
for entry in "${RUNS[@]}"; do
  IFS='|' read -r label config ckpt alpha <<< "${entry}"
  out="${ROOT}/${label}"
  if [[ ! -f "${ckpt}" ]]; then
    log "SKIP   ${label}: checkpoint does not exist yet (${ckpt})"
    continue
  fi
  if already_done "${out}" "${ckpt}" "${alpha}"; then
    log "SKIP   ${label}: already done with the same parameters"
    continue
  fi
  extra=(--seed "${GEN_SEED}" --checkpoint_path "${ckpt}")
  [[ -z "${alpha}" ]] || extra+=(--alpha "${alpha}")
  log "START  ${label} (configs/${config}.yaml${alpha:+, alpha ${alpha}})"
  if env CONFIG="configs/${config}.yaml" REF_MOTION_ID="${REF_MOTION_ID}" CAPTION="${CAPTION}" \
       NUM_SAMPLES="${NUM_SAMPLES}" OUTPUT_LENGTH="${OUTPUT_LENGTH}" \
       NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS}" OUTPUT_DIR="${out}" \
       bash scripts/generate.sh "${extra[@]}" >> "${LOG}" 2>&1; then
    log "END    ${label}"
  else
    log "FAILED ${label}; details in ${LOG}"
    failed+=("${label}")
  fi
done

# Gather only the .bvh files in one folder, with unique names.
"${PYTHON}" - "${ROOT}" "${REF_MOTION_ID}" "${NUM_SAMPLES}" "${RUNS[@]}" << 'PY' | tee -a "${LOG}"
import csv, json, shutil, sys
from pathlib import Path
root, ref, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
labels = [entry.split("|")[0] for entry in sys.argv[4:]]
target = root / "bvh"
if target.exists():
    shutil.rmtree(target)          # derived folder: rebuilt from scratch on every run
target.mkdir()
rows, reference_done = [], False
for label in labels:
    run_dir = root / label
    meta_path = run_dir / "metadata.json"
    if not meta_path.is_file():
        continue
    meta = json.loads(meta_path.read_text())
    info = {k: meta.get(k) for k in ("checkpoint", "text_weight", "style_weight", "style_guidance",
                                     "alpha", "seed", "caption", "ref_motion_id")}
    if not reference_done and (run_dir / "sample00_rep00.bvh").is_file():
        name = f"ref_{ref}.bvh"
        shutil.copy2(run_dir / "sample00_rep00.bvh", target / name)
        rows.append({"file": name, "run": label, "kind": "reference", **info})
        reference_done = True
    for i in range(1, n):
        source = run_dir / f"sample{i:02d}_rep00.bvh"
        if source.is_file():
            name = f"{label}_s{i:02d}.bvh"
            shutil.copy2(source, target / name)
            rows.append({"file": name, "run": label, "kind": "generated", **info})
with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["file", "run", "kind", "checkpoint", "text_weight",
                                                "style_weight", "style_guidance", "alpha", "seed",
                                                "caption", "ref_motion_id"])
    writer.writeheader()
    writer.writerows(rows)
print(f"[bvh] {len(rows)} files in {target} (list in {root / 'manifest.csv'})")
PY

if (( ${#failed[@]} )); then
  log "Finished with failures: ${failed[*]}"
  exit 1
fi
log "Done"
