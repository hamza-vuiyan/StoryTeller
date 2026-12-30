#!/usr/bin/env bash
# Install the application into .venv with CPU-only PyTorch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=install-common.sh
source "${SCRIPT_DIR}/install-common.sh"

# PyTorch 2.16 removed torch.jit.script, which curated-transformers/misaki still use.
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
TORCH_SPEC="torch==${TORCH_VERSION}+cpu"
PYTORCH_INDEX="https://download.pytorch.org/whl/cpu"

ensure_venv cpu

PY="${VENV_DIR}/bin/python"
echo "Using ${PY} ($("${PY}" --version))"

"${PY}" -m pip install --upgrade pip
"${PY}" -m pip install "${TORCH_SPEC}" --index-url "${PYTORCH_INDEX}"
"${PY}" -m pip install -r "${ROOT_DIR}/requirements.txt"

ensure_unidic "${PY}"

echo "Verifying CPU-only installation..."
EXPECTED_TORCH_VERSION="${TORCH_VERSION}+cpu" "${PY}" - <<'EOF'
import os
import importlib.metadata as md
import torch

expected = os.environ["EXPECTED_TORCH_VERSION"]
assert torch.__version__ == expected, f"Expected torch {expected}, got {torch.__version__}"
assert torch.version.cuda is None, f"Expected CPU torch, got CUDA {torch.version.cuda}"
assert hasattr(torch.jit, "script"), "Installed PyTorch lacks torch.jit.script; pin torch <2.16"

names = {(d.metadata.get("Name") or "").lower().replace("_", "-") for d in md.distributions()}
gpu_packages = sorted(n for n in names if n and n.startswith(("nvidia-", "cuda-", "triton")))
assert not gpu_packages, f"Unexpected GPU packages present: {', '.join(gpu_packages)}"

import kokoro, numpy, PyQt6
from misaki import ja, zh
print(f"torch {torch.__version__}, kokoro {kokoro.__version__}, numpy {numpy.__version__}")
ja.JAG2P()
zh.ZHG2P()
EOF

"${PY}" -m pip check
echo
echo "CPU-only installation complete. Activate with: source .venv/bin/activate"
