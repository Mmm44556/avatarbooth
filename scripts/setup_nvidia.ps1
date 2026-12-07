# One-time setup of the NVIDIA generation host (Windows PowerShell). Linux: scripts/setup_nvidia.sh
#   powershell -ExecutionPolicy Bypass -File scripts\setup_nvidia.ps1 [-TensorRT] [-OnnxGpu]
# Afterwards ALWAYS use `uv run --no-sync ...` (a plain `uv sync` / `uv run` sync would
# remove the CUDA packages, which are not in uv.lock).
param([switch]$TensorRT, [switch]$OnnxGpu)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$TorchIndex = "https://download.pytorch.org/whl/cu128"   # CUDA 12.8: RTX 40xx and 50xx
$SdCommit = "4c90d9e437aa28cca7cae1acfab1e52157261939"

function Run([string]$cmd) {
    Write-Host "> $cmd"
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $cmd" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "install uv first: https://docs.astral.sh/uv/" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "nvidia-smi not found: install the NVIDIA driver" }
Run "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"

Write-Host "== 1/6 project dependencies (uv.lock)"
Run "uv sync --inexact"
# OpenCV 5.x Windows wheels ship highgui without a GUI backend (namedWindow raises).
# 4.11 may pull numpy 1.x; put numpy 2 back so matplotlib/MediaPipe still import.
Run "uv pip install opencv-contrib-python==4.11.0.86"
Run "uv pip install numpy==2.2.6"

Write-Host "== 2/6 CUDA torch 2.7.0 + xformers 0.0.30 (PyPI torch on Windows is CPU-only: use the CUDA index)"
Run "uv pip install --index-url $TorchIndex torch==2.7.0 torchvision==0.22.0 xformers==0.0.30"

Write-Host "== 3/6 StreamDiffusion dependencies (requirements-nvidia.txt)"
Run "uv pip install -r requirements-nvidia.txt"

Write-Host "== 4/6 StreamDiffusion (no deps: see requirements-nvidia.txt)"
Run "uv pip install --no-deps `"streamdiffusion @ git+https://github.com/daydreamlive/StreamDiffusion@$SdCommit`""

if ($TensorRT) {
    Write-Host "== TensorRT 10.12 (then set gen.acceleration = `"tensorrt`" in config.toml)"
    Run "uv pip install nvidia-cudnn-cu12==9.7.1.26"
    Run "uv pip install --extra-index-url https://pypi.nvidia.com tensorrt==10.12.0.36"
    Run "uv pip install triton-windows==3.4.0.post21"
}
if ($OnnxGpu) {
    Write-Host "== onnxruntime-gpu for the content-safety classifier"
    uv pip uninstall onnxruntime
    Run "uv pip install onnxruntime-gpu==1.23.2"
}

Write-Host "== 5/6 models (vision, safety, approved generation weights ~7 GB)"
Run "uv run --no-sync python tools/fetch_models.py --generation"

Write-Host "== 6/6 check"
if (-not (Test-Path config.toml)) { Copy-Item config.nvidia.example.toml config.toml }
uv run --no-sync python tools/doctor.py --generator streamdiffusion
Write-Host "Done. Start the booth: uv run --no-sync python tools/run_booth.py"
