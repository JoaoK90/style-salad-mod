#!/usr/bin/env bash
set -euo pipefail

# Coloque este arquivo em scripts/, ao lado do seu generate.sh.
REPO_ROOT="${STYLE_SALAD_ROOT:-/home/hti_2025/hti_2026/style-salad}"
OUTPUT_ROOT="${REPO_ROOT}/artifacts/hti_inference"
GENERATE_SCRIPT="${REPO_ROOT}/scripts/generate.sh"
cd "${REPO_ROOT}"

if [[ ! -f "${GENERATE_SCRIPT}" ]]; then
  echo "generate.sh não encontrado: ${GENERATE_SCRIPT}" >&2
  exit 1
fi

# Resolve todos os YAMLs antes de iniciar a primeira inferência.
# Os arquivos são lidos pelo generate.sh sem alteração de pesos ou checkpoint.
CONFIG_PATHS="$(python - "${REPO_ROOT}/configs" <<'PY'
from pathlib import Path
import sys

config_dir = Path(sys.argv[1])
names = [
    "lora-scale0-5.yaml",
    "lora-scale2.yaml",
    "drunkSG1.yaml",
    "drunkSW7-5.yaml",
    "drunkTW12-5.yaml",
    "hti_loss_conditional.yaml",
    "supcon-weight0-5.yaml",
    "supcon-weight2.yaml",
]

resolved = []
errors = []
for name in names:
    matches = sorted(path for path in config_dir.rglob(name) if path.is_file())
    if len(matches) != 1:
        detail = ", ".join(str(path) for path in matches) or "nenhum arquivo"
        errors.append(f"{name}: esperado 1 arquivo; encontrados {len(matches)} ({detail}).")
    else:
        resolved.append(matches[0])

if errors:
    raise SystemExit("Não foi possível resolver os YAMLs:\n" + "\n".join(errors))

for path in resolved:
    print(path)
PY
)"
mapfile -t CONFIGS <<< "${CONFIG_PATHS}"

mkdir -p "${OUTPUT_ROOT}"
for config in "${CONFIGS[@]}"; do
  yaml_name="$(basename "${config}" .yaml)"
  output_dir="${OUTPUT_ROOT}/drunk1_${yaml_name}"
  echo "[inferência] ${yaml_name} -> ${output_dir}"

  # Mesmos padrões do generate.sh anexado: 2 slots, 120 frames, 50 passos.
  # O próprio generate.sh também executa a conversão para BVH.
  CONFIG="${config}" \
  REF_MOTION_ID="031871" \
  CAPTION="a person walks forward" \
  NUM_SAMPLES="2" \
  OUTPUT_LENGTH="120" \
  NUM_INFERENCE_STEPS="50" \
  OUTPUT_DIR="${output_dir}" \
    bash "${GENERATE_SCRIPT}"
done

echo "[concluído] ${#CONFIGS[@]} inferências em ${OUTPUT_ROOT}"
