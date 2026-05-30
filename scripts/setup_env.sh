#!/usr/bin/env bash
# NexusGS environment setup
# Target: Ubuntu 22.04, A100 (sm_80), CUDA 11.8 toolkit, conda
# Usage: bash scripts/setup_env.sh
set -e

ENV_NAME=nexus

echo "========================================"
echo " NexusGS env setup -> conda env: $ENV_NAME"
echo "========================================"

# ---- 0. pin build toolchain to CUDA 11.8 (matches torch cu118) ----
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# A100 = compute capability 8.0; building only for it speeds compile up
export TORCH_CUDA_ARCH_LIST="8.0"

echo "[check] nvcc:"; nvcc --version | grep release

# ---- 1. create conda env ----
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "[skip] env '$ENV_NAME' already exists"
else
    conda create -y -n $ENV_NAME python=3.10
fi
conda activate $ENV_NAME

# ---- 2. PyTorch 2.0.0 + cu118 ----
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 \
    --index-url https://download.pytorch.org/whl/cu118

# sanity check torch sees CUDA
python - <<'PY'
import torch
print("torch:", torch.__version__, "| cuda build:", torch.version.cuda,
      "| cuda avail:", torch.cuda.is_available())
PY

# ---- 3. python deps ----
pip install \
    plyfile==0.8.1 tqdm \
    matplotlib==3.5.3 \
    torchmetrics==1.2.0 \
    timm==0.9.12 \
    opencv-python==4.8.1.78 \
    imageio==2.31.2 \
    open3d==0.17.0 \
    tensorboard \
    scikit-image scipy \
    huggingface_hub safetensors

# ---- 4. CUDA submodules (compiled against cuda-11.8, sm_80) ----
# --no-build-isolation: setup.py imports torch at build time; the isolated
# PEP517 build env has no torch, so reuse the env we just populated.
pip install --no-build-isolation submodules/diff-gaussian-rasterization-confidence
pip install --no-build-isolation submodules/simple-knn

# ---- 5. final verification ----
python - <<'PY'
import torch, torchvision
import diff_gaussian_rasterization, simple_knn._C
print("=== OK ===")
print("torch", torch.__version__, "torchvision", torchvision.__version__)
print("cuda available:", torch.cuda.is_available(), "| device:", torch.cuda.get_device_name(0))
print("diff_gaussian_rasterization + simple_knn imported successfully")
PY

echo "========================================"
echo " DONE. Activate with: conda activate $ENV_NAME"
echo "========================================"
