#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3)}"

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "[setup] Initializing environment in $VENV_DIR"

if ! command -v uv >/dev/null 2>&1; then
  if command -v curl >/dev/null 2>&1; then
    echo "[setup] Installing uv for fast dependency resolution..."
    curl -LsSf https://astral.sh/uv/install.sh | sh || true
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  if [ ! -d "$VENV_DIR" ]; then
    uv venv "$VENV_DIR" --python "$PYTHON_BIN" --system-site-packages
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  PIP_INSTALL="uv pip install"
else
  if [ ! -d "$VENV_DIR" ]; then
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  PIP_INSTALL="python -m pip install --no-cache-dir"
fi

echo "[setup] Verifying PyTorch + CUDA..."
if ! python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0))" 2>/dev/null; then
  echo "[setup] Installing PyTorch CUDA 12.6 wheels..."
  $PIP_INSTALL torch --index-url https://download.pytorch.org/whl/cu126
fi

echo "[setup] Installing benchmark dependencies..."
$PIP_INSTALL -r "$SCRIPT_DIR/requirements.txt"

echo "[setup] Checking transformers support for qwen4_moe_text..."
if ! python -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe_text' in CONFIG_MAPPING, 'qwen4_moe_text missing'" 2>/dev/null; then
  echo "[setup] Installed transformers lacks qwen4_moe_text; upgrading from Hugging Face main..."
  $PIP_INSTALL "git+https://github.com/huggingface/transformers.git@main"
  python -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe_text' in CONFIG_MAPPING"
fi

echo "[setup] Checking optional prebuilt kernels for SM 8.9 (L4) without compiling from source..."
# flash-linear-attention is pure-Python + Triton (no nvcc compilation) and accelerates DeltaNet layers.
if ! python -c "import fla" 2>/dev/null; then
  $PIP_INSTALL --only-binary=:all: "flash-linear-attention>=0.6.1" >/dev/null 2>&1 || \
    echo "[setup] flash-linear-attention wheel unavailable; falling back to PyTorch DeltaNet."
fi

# flash-attn and causal-conv1d often lack wheels for newer torch builds: only install prebuilt wheels, never compile 20m.
for pkg in flash-attn causal-conv1d; do
  mod="${pkg//-/_}"
  if ! python -c "import $mod" 2>/dev/null; then
    $PIP_INSTALL --only-binary=:all: "$pkg" >/dev/null 2>&1 || \
      echo "[setup] Prebuilt wheel for $pkg unavailable; using PyTorch SDPA/native fallback."
  fi
done

echo "[setup] Checking optional vLLM support for qwen4_moe_text..."
if python -c "import vllm" 2>/dev/null; then
  echo "[setup] vLLM is installed: $(python -c 'import vllm; print(vllm.__version__)')"
else
  if [ "${INSTALL_VLLM:-0}" = "1" ]; then
    $PIP_INSTALL --only-binary=:all: vllm >/dev/null 2>&1 || \
      echo "[setup] Prebuilt vLLM wheel unavailable; Phase 2 will fall back to HuggingFace backend."
  else
    echo "[setup] vLLM not preinstalled (set INSTALL_VLLM=1 to attempt prebuilt wheel); HF backend ready."
  fi
fi

mkdir -p "$SCRIPT_DIR/results" "$SCRIPT_DIR/logs" "$SCRIPT_DIR/artifacts" "$SCRIPT_DIR/.cache"
echo "[setup] Done. Activate with: source $VENV_DIR/bin/activate"
