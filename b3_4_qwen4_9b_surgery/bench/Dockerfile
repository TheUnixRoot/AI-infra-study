# Optional cloud-native container for Qwen4-9B-A3B L4 (24GB) benchmarking
# Base digest matches Scaleway-verified PyTorch 2.14.1 + CUDA 12.6 + cuDNN 9 + Triton runtime
FROM pytorch/pytorch@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    USE_HUB_KERNELS=NO \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        tmux \
        curl \
        ca-certificates \
        bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/bench

COPY requirements.txt setup.sh ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && (python -m pip install --no-cache-dir --only-binary=:all: "flash-linear-attention>=0.6.1" || true) \
    && (python -m pip install --no-cache-dir --only-binary=:all: flash-attn || true) \
    && (python -m pip install --no-cache-dir --only-binary=:all: causal-conv1d || true)

COPY . .
RUN chmod +x setup.sh run_detached.sh

ENTRYPOINT ["python", "run_benchmarks.py"]
CMD ["--phase", "all"]
