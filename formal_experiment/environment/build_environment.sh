#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$(realpath -m "${1:-${PROJECT_ROOT}/.venv}")"
uv venv --allow-existing --python 3.12.13 "${VENV}"
cd "${PROJECT_ROOT}"
uv pip install --python "${VENV}/bin/python" --torch-backend cu130 \
  -r "${PROJECT_ROOT}/environment/requirements.txt"
"${VENV}/bin/python" - <<'PY'
from modelscope import snapshot_download

snapshot_download(
    "LLM-Research/Meta-Llama-3.1-8B-Instruct",
    local_dir="./Model/Llama-3.1-8B-Instruct",
    allow_patterns=["*.json", "model-*.safetensors", "LICENSE", "USE_POLICY.md"],
)
PY
echo "environment ready: ${VENV}"
