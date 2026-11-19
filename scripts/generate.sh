# styles id at the end of the code

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# New BVH section: capture the output directory reported by inference.
BVH_RUN_LOG="$(mktemp)"
trap 'rm -f "${BVH_RUN_LOG}"' EXIT
# End of new section

python -m style_salad.cli.generate \
  --config "${CONFIG:-configs/hti_loss_conditional.yaml}" \
  --ref_motion_id "${REF_MOTION_ID:-031871}" \
  --caption "${CAPTION:-a person walks forward}" \
  --num_samples "${NUM_SAMPLES:-2}" \
  --output_length "${OUTPUT_LENGTH:-120}" \
  --num_inference_steps "${NUM_INFERENCE_STEPS:-50}" \
  --output_dir "${OUTPUT_DIR:-artifacts/hti_inference/last_inference}" \
  "$@" | tee "${BVH_RUN_LOG}"

# New BVH section: export all samples using the same filenames as the MP4 files.
MOMASK_BVH_DIR="${MOMASK_BVH_DIR:-${REPO_ROOT}/../momask-bvh}" \
python - "${BVH_RUN_LOG}" <<'PY'
import os
import sys
from pathlib import Path

import numpy as np

saved_dirs = [
    line.removeprefix("[saved] ").strip()
    for line in Path(sys.argv[1]).read_text().splitlines()
    if line.startswith("[saved] ")
]
if not saved_dirs:
    raise SystemExit("Inference did not report its output directory ([saved]).")
output_dir = Path(saved_dirs[-1]).expanduser().resolve()

momask_dir = Path(os.environ["MOMASK_BVH_DIR"]).expanduser().resolve()
if not (momask_dir / "visualization/joints2bvh.py").is_file():
    raise SystemExit(
        f"MoMask converter not found in {momask_dir}. Set MOMASK_BVH_DIR."
    )

data = np.load(output_dir / "results.npy", allow_pickle=True).item()
motions = np.asarray(data["motion"])
lengths = np.asarray(data["lengths"]).reshape(-1)
num_samples = int(data["num_samples"])
num_repetitions = int(data["num_repetitions"])
if motions.ndim != 4 or motions.shape[1:3] != (22, 3):
    raise ValueError(f"Unexpected motion shape: {motions.shape}.")
if motions.shape[0] != num_samples * num_repetitions or len(lengths) != len(motions):
    raise ValueError("The number of motions does not match the metadata.")

sys.path.insert(0, str(momask_dir))
os.chdir(momask_dir)
from visualization.joints2bvh import Joint2BVHConvertor

converter = Joint2BVHConvertor()
for repetition in range(num_repetitions):
    for sample in range(num_samples):
        index = repetition * num_samples + sample
        length = int(lengths[index])
        if not 0 < length <= motions.shape[-1]:
            raise ValueError(f"Invalid frame count for sample {sample}: {length}.")
        joints = motions[index, :, :, :length].transpose(2, 0, 1).astype(np.float64)
        if not np.isfinite(joints).all():
            raise ValueError(f"Invalid coordinates in sample {sample}.")

        bvh_path = output_dir / f"sample{sample:02d}_rep{repetition:02d}.bvh"
        animation, fitted = converter.convert(
            joints, str(bvh_path), iterations=10, foot_ik=False
        )
        if not np.isfinite(fitted).all() or not np.isfinite(animation.rotations.qs).all():
            raise ValueError(f"BVH conversion contains invalid values: {bvh_path}.")
        if not bvh_path.is_file() or bvh_path.stat().st_size == 0:
            raise RuntimeError(f"The BVH file was not saved: {bvh_path}.")
        print(f"[saved] {bvh_path}")
PY


# Style reference guide: 47 styles in the released metadata.
# Set REF_MOTION_ID to an example reference clip ID below.
# Example: REF_MOTION_ID=038006 NUM_SAMPLES=2 bash scripts/generate.sh
#
# Reference ID  Style
# 030031        Aeroplane
# 030191        Angry
# 030592        Balance
# 031151        Cat
# 031238        Chicken
# 031391        Crouched
# 031478        CrowdAvoidance
# 031551        Depressed
# 031617        Dinosaur
# 031712        DragLeftLeg
# 031797        DragRightLeg
# 031871        Drunk
# 031953        DuckFoot
# 032031        Elated
# 032111        FairySteps
# 032191        Flapping
# 032671        Heavyset
# 032831        InTheDark
# 033071        LawnMower
# 033954        Monk
# 034031        Morris
# 034114        Neutral
# 034193        Old
# 034278        OnHeels
# 034351        OnPhoneLeft
# 034431        OnPhoneRight
# 034519        OnToesBentForward
# 034591        OnToesCrouched
# 034675        PendulumHands
# 034757        Penguin
# 034834        PigeonToed
# 034911        Proud
# 035071        Quail
# 035398        Roadrunner
# 035479        Robot
# 035551        Rocket
# 035631        Rushed
# 035711        ShieldedLeft
# 035791        ShieldedRight
# 036234        Star
# 036399        Stiff
# 036552        Superman
# 036636        Swat
# 036796        Swimming
# 036871        SwingArmsRound
# 036959        SwingShoulders
# 038006        Zombie