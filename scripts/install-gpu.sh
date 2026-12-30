#!/usr/bin/env bash
# Install the application into .venv with an NVIDIA CUDA PyTorch build.
# TORCH_VERSION and CUDA_TAG must name a published wheel pair (for example
# TORCH_VERSION=2.11.0 CUDA_TAG=cu128); 2.15.0 is only published for cu132.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=install-common.sh
source "${SCRIPT_DIR}/install-common.sh"

# PyTorch 2.16 removed torch.jit.script, which curated-transformers/misaki still use.
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
CUDA_TAG="${CUDA_TAG:-cu132}"
TORCH_SPEC="torch==${TORCH_VERSION}+${CUDA_TAG}"
PYTORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"

if [[ ! "${CUDA_TAG}" =~ ^cu[0-9]{3,}$ ]]; then
    echo "Error: CUDA_TAG must look like cu128 or cu132 (got '${CUDA_TAG}')." >&2
    exit 1
fi
CUDA_DIGITS="${CUDA_TAG#cu}"
EXPECTED_CUDA="${CUDA_DIGITS%?}.${CUDA_DIGITS: -1}"

ensure_venv gpu

PY="${VENV_DIR}/bin/python"
echo "Using ${PY} ($("${PY}" --version))"
echo "Installing ${TORCH_SPEC} from ${PYTORCH_INDEX}"

"${PY}" -m pip install --upgrade pip
"${PY}" -m pip install "${TORCH_SPEC}" --index-url "${PYTORCH_INDEX}"
"${PY}" -m pip install -r "${ROOT_DIR}/requirements.txt"

ensure_unidic "${PY}"

echo "Verifying CUDA installation..."
EXPECTED_TORCH_VERSION="${TORCH_VERSION}+${CUDA_TAG}" EXPECTED_CUDA="${EXPECTED_CUDA}" "${PY}" - <<'EOF'
import os
import torch

expected_torch = os.environ["EXPECTED_TORCH_VERSION"]
expected_cuda = os.environ["EXPECTED_CUDA"]
assert torch.__version__ == expected_torch, f"Expected torch {expected_torch}, got {torch.__version__}"
assert torch.version.cuda == expected_cuda, (
    f"Expected a CUDA {expected_cuda} build, got torch {torch.__version__} "
    f"(CUDA {torch.version.cuda})"
)
assert hasattr(torch.jit, "script"), "Installed PyTorch lacks torch.jit.script; pin torch <2.16"

import kokoro, numpy, PyQt6
from misaki import ja, zh
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), kokoro {kokoro.__version__}, numpy {numpy.__version__}")
ja.JAG2P()
zh.ZHG2P()
if not torch.cuda.is_available():
    print("Warning: PyTorch was built for CUDA, but no usable NVIDIA GPU/driver was detected.")
    print("The app will fall back to CPU unless KOKORO_DEVICE=cuda forces an error.")
EOF

"${PY}" -m pip check
echo
echo "GPU installation complete. Activate with: source .venv/bin/activate"
