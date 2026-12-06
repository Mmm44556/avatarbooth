#!/usr/bin/env bash
# One-time setup of the NVIDIA generation host (Linux). Windows: scripts/setup_nvidia.ps1
#   bash scripts/setup_nvidia.sh [--tensorrt] [--onnx-gpu]
# Afterwards ALWAYS use `uv run --no-sync ...` (a plain `uv sync` / `uv run` sync would
# remove the CUDA packages, which are not in uv.lock).
set -euo pipefail
cd "$(dirname "$0")/.."

TORCH_INDEX="https://download.pytorch.org/whl/cu128"   # CUDA 12.8: RTX 40xx and 50xx
SD_COMMIT="4c90d9e437aa28cca7cae1acfab1e52157261939"
TRT=0; ORT_GPU=0
for a in "$@"; do
  case "$a" in
    --tensorrt) TRT=1 ;;
    --onnx-gpu) ORT_GPU=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== 1/6 project dependencies (uv.lock)"
uv sync --inexact

echo "== 2/6 CUDA torch 2.7.0 + xformers 0.0.30 (StreamDiffusion pins xformers==0.0.30 -> torch 2.7.0)"
uv pip install --index-url "$TORCH_INDEX" torch==2.7.0 torchvision==0.22.0 xformers==0.0.30

echo "== 3/6 StreamDiffusion dependencies (requirements-nvidia.txt)"
uv pip install -r requirements-nvidia.txt

echo "== 4/6 StreamDiffusion @ ${SD_COMMIT:0:9} (no deps: see requirements-nvidia.txt)"
uv pip install --no-deps "streamdiffusion @ git+https://github.com/daydreamlive/StreamDiffusion@${SD_COMMIT}"

if [ "$TRT" = 1 ]; then
  echo "== TensorRT 10.12 (then set gen.acceleration = \"tensorrt\" in config.toml)"
  uv pip install nvidia-cudnn-cu12==9.7.1.26
  uv pip install --extra-index-url https://pypi.nvidia.com tensorrt==10.12.0.36
fi
if [ "$ORT_GPU" = 1 ]; then
  echo "== onnxruntime-gpu for the content-safety classifier"
  uv pip uninstall onnxruntime || true
  uv pip install onnxruntime-gpu==1.23.2
fi

echo "== 5/6 models (vision, safety, approved generation weights ~7 GB)"
uv run --no-sync python tools/fetch_models.py --generation

echo "== 6/6 check"
[ -f config.toml ] || cp config.nvidia.example.toml config.toml
uv run --no-sync python tools/doctor.py --generator streamdiffusion
echo "Done. Start the booth: uv run --no-sync python tools/run_booth.py"
