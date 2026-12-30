# shellcheck shell=bash
# Shared helpers for install-cpu.sh and install-gpu.sh.

VENV_DIR="${ROOT_DIR}/.venv"

pick_python() {
    local candidate
    for candidate in python3.13 python3.12 python3.11 python3.10; do
        if command -v "${candidate}" >/dev/null 2>&1 && "${candidate}" - <<'EOF' >/dev/null 2>&1
import sys
raise SystemExit(not (sys.version_info >= (3, 10) and sys.version_info < (3, 14)))
EOF
        then
            command -v "${candidate}"
            return 0
        fi
    done
    return 1
}

create_venv() {
    local python_bin
    if python_bin="$(pick_python)"; then
        "${python_bin}" -m venv "${VENV_DIR}"
    elif command -v uv >/dev/null 2>&1; then
        uv venv --seed --python "${PYTHON_VERSION:-3.11}" "${VENV_DIR}"
    else
        echo "Error: no supported Python (3.10-3.13) found and 'uv' is not installed." >&2
        echo "Install Python 3.10-3.13 or uv, then re-run this script." >&2
        exit 1
    fi
}

venv_python_supported() {
    "${VENV_DIR}/bin/python" - <<'EOF' >/dev/null 2>&1
import sys
raise SystemExit(not (sys.version_info >= (3, 10) and sys.version_info < (3, 14)))
EOF
}

detect_profile() {
    local py="${VENV_DIR}/bin/python"
    if [[ ! -x "${py}" ]]; then
        echo "missing"
        return 0
    fi
    "${py}" - <<'EOF'
import importlib.metadata as md

names = set()
for dist in md.distributions():
    name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
    if name:
        names.add(name)

gpu_packages = any(n.startswith(("nvidia-", "cuda-", "triton")) for n in names)
torch_installed = False
torch_cuda = False
try:
    import torch
    torch_installed = True
    torch_cuda = torch.version.cuda is not None
except Exception:
    pass

if gpu_packages or torch_cuda:
    print("gpu")
elif torch_installed:
    print("cpu")
else:
    print("unknown")
EOF
}

ensure_venv() {
    local desired="$1"
    local profile

    if [[ ! -d "${VENV_DIR}" ]]; then
        echo "Creating virtual environment in ${VENV_DIR}..."
        create_venv
        return
    fi

    if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
        echo "Existing .venv has no usable Python interpreter; recreating it..."
        rm -rf "${VENV_DIR}"
        create_venv
        return
    fi

    if ! venv_python_supported; then
        echo "Existing .venv uses a broken or unsupported Python; recreating it..."
        rm -rf "${VENV_DIR}"
        create_venv
        return
    fi

    if ! profile="$(detect_profile 2>/dev/null)"; then
        echo "Could not inspect the existing .venv; recreating it..."
        rm -rf "${VENV_DIR}"
        create_venv
        return
    fi

    if [[ "${desired}" == "cpu" && "${profile}" == "gpu" ]]; then
        echo "Existing .venv contains a GPU/CUDA PyTorch build; recreating it for CPU-only use..."
        rm -rf "${VENV_DIR}"
        create_venv
    elif [[ "${desired}" == "gpu" && "${profile}" == "cpu" ]]; then
        echo "Existing .venv contains a CPU-only PyTorch build; recreating it for GPU use..."
        rm -rf "${VENV_DIR}"
        create_venv
    elif [[ "${profile}" == "missing" || "${profile}" == "unknown" ]]; then
        echo "Existing .venv has no conflicting PyTorch build; installing the ${desired} profile into it."
    fi
}

ensure_unidic() {
    local py="$1"
    echo "Ensuring UniDic dictionary (required for Japanese G2P)..."
    if ! "${py}" - <<'EOF'
import os
import unidic

raise SystemExit(not os.path.isfile(os.path.join(unidic.DICDIR, "mecabrc")))
EOF
    then
        "${py}" -m unidic download
    fi
}
