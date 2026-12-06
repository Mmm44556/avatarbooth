# NVIDIA 生成主機安裝（Windows / Linux + RTX 4090/5090）

StreamDiffusion 不放進 `uv.lock`：它的 `setup.py` 遇到 CPU 版 torch 會直接報錯，也依賴 git 上特定 commit 的 diffusers 分支。所以 Mac 上的 lock 永遠不含它，生成主機要另外安裝（D-18）。

## 版本鎖定
| 元件 | 版本 |
|---|---|
| StreamDiffusion | `daydreamlive/StreamDiffusion` @ `4c90d9e437aa28cca7cae1acfab1e52157261939`（2026-02-26，Apache-2.0） |
| torch / torchvision | 依 CUDA 版本，從 PyTorch 官方 index 安裝（CUDA 版） |

T-31 的程式是照這個 commit 的 `src/streamdiffusion/wrapper.py` 寫的。換 commit 前要重讀 API，並重跑 `make test-cuda`。

## 步驟
```bash
git clone <this repo> && cd avatar
uv sync --extra cuda                     # 專案本身 + torch
# 1) 換成 CUDA 版 torch（依顯卡驅動選 cu12x）
uv pip install --reinstall --index-url https://download.pytorch.org/whl/cu128 torch torchvision
# 2) StreamDiffusion（鎖 commit；需要已裝好 CUDA 版 torch，所以關掉 build isolation）
uv pip install --no-build-isolation \
  "streamdiffusion @ git+https://github.com/daydreamlive/StreamDiffusion@4c90d9e437aa28cca7cae1acfab1e52157261939"
# 3) 確認
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
make test-cuda
```

## 授權注意
- 生成主機上 `make licenses` 會擋下 NVIDIA 專屬授權的 `nvidia-*` 套件，以及 git 版 diffusers 分支等。逐一確認條款後，在 `tools/license_policy.toml` 加上附理由的覆寫（T-32 會處理 TensorRT）。
- **基底模型、LoRA、ControlNet 只能用 D-06 核准的項目。** 核准前可以用候選模型做開發測試（例如 `AVB_CUDA_TEST_MODEL`），但不得寫進預設設定。
- **不要用** StreamDiffusion 範例裡的 `KBlueLeaf/kohaku-v2.1`（CC-BY-NC-ND），也不要用 IP-Adapter-FaceID / InsightFace（D-04）。

## 跑生成伺服器
```bash
uv run avb-server --generator streamdiffusion --bind tcp://0.0.0.0:5555 --config config.toml
```
`config.toml` 裡的 `[gen]` 要設定 `base_model`（核准後的模型）、`lcm_lora`、`vae_model`。
