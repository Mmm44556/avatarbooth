# NVIDIA 生成主機安裝（Windows / Linux + RTX 4090/5090）

StreamDiffusion 不放進 `uv.lock`：它的 `setup.py` 遇到 CPU 版 torch 會直接報錯，也依賴 git 上特定 commit 的 diffusers 分支。所以 Mac 上的 lock 永遠不含它，生成主機要另外安裝（D-18）。

## 版本鎖定
| 元件 | 版本 |
|---|---|
| StreamDiffusion | `daydreamlive/StreamDiffusion` @ `4c90d9e437aa28cca7cae1acfab1e52157261939`（2026-02-26，Apache-2.0） |
| torch / torchvision / xformers | 2.7.0 / 0.22.0 / 0.30（cu128 index） |
| TensorRT（選用） | 10.12.0.36 ＋ cuDNN 9.7.1.26 |

T-31 的程式是照這個 commit 的 `src/streamdiffusion/wrapper.py` 寫的。換 commit 前要重讀 API，並重跑 `make test-cuda`。

## 快速開始（Windows，RTX 4090/5090）
前置：
- 已安裝 NVIDIA 驅動，能執行 `nvidia-smi`；需要支援 CUDA 12.8，RTX 50 系列要 570 版以上。
- 已安裝 Git。
- 已安裝 [uv](https://docs.astral.sh/uv/)：`powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`。
- Python 不用另外裝，uv 會依 `.python-version` 自動下載 3.10。

```powershell
git clone <repo URL> avatar
cd avatar
# 一鍵安裝：依賴、CUDA torch、StreamDiffusion、模型（約 7 GB）、config.toml、環境檢查
powershell -ExecutionPolicy Bypass -File scripts\setup_nvidia.ps1
# 要用 TensorRT（更快，第一次啟動要建 engine，約 10–20 分鐘）：
#   powershell -ExecutionPolicy Bypass -File scripts\setup_nvidia.ps1 -TensorRT
#   然後在 config.toml 把 [gen] acceleration 改成 "tensorrt"
```
最後一步會印出 `tools/doctor.py` 的報告，每一項 `FAIL` 都附修正指令。看到 `READY for generator = streamdiffusion` 就可以啟動：

```powershell
uv run --no-sync python tools/run_booth.py              # 生成伺服器（受 supervisor 保護）＋ booth 視窗
uv run --no-sync python tools/run_booth.py -- --source demo.mp4   # 用影片代替相機
```
- 第一次啟動要載入模型，xformers 約 1 分鐘，TensorRT 第一次要建 engine。
- 視窗按鍵：← → 切換主題，`p` 拍照（`y`／`n` 同意或取消），`h` 顯示 HUD，`f` 全螢幕，`q` 或 Esc 離開。
- 相機編號、輸出解析度、旋轉等設定在 `config.toml`（範本：`config.nvidia.example.toml`）。
- 內容預設是 **1080×1920 直向**（LED 牆）。Windows 視窗會對齊螢幕原生解析度並加黑邊，**不會**改系統顯示模式。若全螢幕曾把桌面改成 1080×1920：設定 → 系統 → 顯示器 → 改回 1920×1080。

**重要：在 NVIDIA 主機上一律用 `uv run --no-sync`。** 一般的 `uv run` / `uv sync` 會照 `uv.lock` 同步，把 CUDA 版 torch、StreamDiffusion 等 lockfile 以外的套件移除。不小心移除的話，重跑 `setup_nvidia.ps1` 即可。

### 常見錯誤
- `No module named 'controlnet_aux'` 或 `mediapipe has no attribute 'solutions'`：StreamDiffusion 的 `__init__` 會 import Lineart / OpenPose 前處理，那些程式依賴舊的 `controlnet_aux` + `mediapipe.solutions`。本專案用 MediaPipe 1.3 Tasks API，而且 ControlNet 圖是自己畫的（passthrough）。`streamdiffusion_backend` 會在 import 前放一個 dummy `controlnet_aux`，**不要**裝 `controlnet-aux`，也不要降級 mediapipe。
  若這台機器還沒 `git pull` 到含 stub 的版本，可暫時覆寫 venv 的 `sitecustomize.py`（pull 之後可刪）：把 dummy `controlnet_aux` 放進 `sys.modules`，不要再補 `mediapipe.solutions`。
- `PEFT backend is required`（LCM-LoRA 載不進去）：`uv pip install peft==0.17.1`
- `No module named 'diffusers_ipadapter'` / `Acceleration has failed`：TensorRT 的 export wrapper 會 import IP-Adapter（D-04 禁用）。先把 `config.toml` 的 `[gen] acceleration` 改成 `"xformers"`。不要裝 `diffusers-ipadapter`。
- `namedWindow` / `The function is not implemented`：Windows 上 OpenCV 5.x wheel 沒有 GUI。`uv pip install opencv-contrib-python==4.11.0.86` 之後再 `uv pip install numpy==2.2.6`（4.11 可能把 numpy 降成 1.x，matplotlib / MediaPipe 會炸掉）。

### 之後更新程式（Mac 上 push 之後）
```powershell
git pull
uv run --no-sync python tools/doctor.py --generator streamdiffusion
```
- `pyproject.toml` 或 `requirements-nvidia.txt` 有變動時，重跑 `setup_nvidia.ps1`。已下載的模型會跳過，只檢查大小。
- `models/manifest.toml` 有變動時，重跑 `uv run --no-sync python tools/fetch_models.py --generation`。

### Linux
```bash
bash scripts/setup_nvidia.sh [--tensorrt] [--onnx-gpu]
uv run --no-sync python tools/run_booth.py
```

### 腳本做了什麼（要手動排錯時參考）
1. `uv sync --inexact`：專案本身與 `uv.lock` 裡的依賴。
2. `uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0 xformers==0.0.30`：PyPI 上 Windows 的 torch 只有 CPU 版。xformers 0.0.30 綁定 torch 2.7.0。
3. `uv pip install -r requirements-nvidia.txt`：StreamDiffusion 實際需要的依賴，已排除 insightface 等禁用套件（D-32）。
4. `uv pip install --no-deps "streamdiffusion @ git+...@4c90d9e…"`：鎖定 commit，不裝它自己宣告的依賴。
5. 選用：TensorRT 10.12 ＋ cuDNN 9.7（＋ Windows 用的 triton-windows）；`onnxruntime-gpu`，讓內容安全分類器跑在 GPU 上。
6. `fetch_models.py --generation` 下載的模型：
   - MediaPipe。
   - NSFW 分類器。
   - D-06 核准的 SD1.5 ＋ LCM-LoRA ＋ ControlNet openpose / canny ＋ TAESD。
   - 全部鎖定 revision 並驗證雜湊，存到 `models/`，不進 git。
7. 複製 `config.nvidia.example.toml` 成 `config.toml`（已存在就不動），然後執行 `tools/doctor.py`。

### 驗證
```powershell
uv run --no-sync python tools/make_synthetic_fixtures.py   # 測試用的合成影片（Windows 沒有 make）
uv run --no-sync pytest -q -m cuda                         # 真實生成的測試（D-06 核准的本地模型）
uv run --no-sync python tools/bench.py --stages pipeline --pipeline-generator streamdiffusion
```

## 授權注意
- 在生成主機上執行 `uv run --no-sync python tools/check_licenses.py` 時，NVIDIA 專屬授權的套件（TensorRT、部分 cuda-python 版本）和 git 版 diffusers 分支可能被擋下。逐一確認條款後，在 `tools/license_policy.toml` 加上附理由的覆寫（D-20、D-32）。
- **生成權重只能用 D-06 核准的項目。** 目前核准的是 SD1.5 主線（2026-12-06）。SDXL 等其他候選只能用 `AVB_CUDA_TEST_MODEL` 做內部評估，不得寫進預設設定。
- **不要用** StreamDiffusion 範例裡的 `KBlueLeaf/kohaku-v2.1`（CC-BY-NC-ND），也不要用 IP-Adapter-FaceID / InsightFace（D-04）。這也是安裝時用 `--no-deps` 的原因。

## 只跑生成伺服器（booth 在另一台機器）
```bash
uv run --no-sync avb-server --supervise --generator streamdiffusion --bind tcp://0.0.0.0:5555 --config config.toml
```
- `[gen]` 預設就是核准的模型（D-31），不用另外設定。
- `--supervise` 讓 server 以子程序執行，崩潰或 15 秒沒有回應（`--hang-s`）時自動重啟。
- booth 端用 `--generator remote://<主機>:5555` 連線，`[gen] transport` 設成 `"jpeg"`。server 重啟期間畫面顯示「準備中」，恢復後自動回到待機（D-30）。

## StreamDiffusionV2（實驗，T-35.b / D-34）

**不要和 SD1.5 StreamDiffusion 裝在同一個環境。** V2 鎖 `diffusers==0.35.1`、`numpy==1.24.4`。正式機請另開一個目錄／venv，只跑 `avb-server --generator streamdiffusionv2`，booth 用 `remote://` 連過去。

Linux + NVIDIA。論文公布的約 24 fps（512²）／16 fps（480p）依 2026-12-07 靜態分析（research-advisor，論文 §5.2.2／Fig.8）是 **4 張 4090** pipeline 平行的結果，不是單卡；單卡數字未公布，以 `tools/bench_v2.py`（T-99）實測為準。寬高必須是 16 的倍數；顯存不夠就降 `gen.width/height` 或 `gen.v2_steps`（OOM 時畫面進維護並在 `gen.v2_oom_retry_s` 後重試）。

```bash
# 獨立環境（範例）
uv venv --python 3.10 .venv-v2
source .venv-v2/bin/activate   # Windows: .venv-v2\Scripts\activate
uv pip install -e .
uv pip install streamdiffusionv2
# 權重（Wan 1.3B + V2 causal DMD）
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir models/streamdiffusionv2/Wan2.1-T2V-1.3B
huggingface-cli download jerryfeng/StreamDiffusionV2 --include "wan_causal_dmd_v2v/*" --local-dir models/streamdiffusionv2
curl -L https://github.com/madebyollin/taehv/raw/main/taew2_1.pth -o models/streamdiffusionv2/taew2_1.pth
```

`config.toml`：

```toml
[gen]
timeout_ms = 8000
watchdog_s = 30
v2_checkpoint = "streamdiffusionv2/wan_causal_dmd_v2v"
v2_mode = "single"
v2_use_taehv = false          # official default; true = tiny VAE, faster and softer
v2_steps = 2
v2_fps = 16               # model fps
v2_stall_s = 3.0          # fed but no output this long -> error + stream reset
restyle_path = true       # skip seg / ControlNet maps / DIS (auto-on if [server] is V2)
```

啟動（booth 仍可用原來的 `.venv`）：

```powershell
# 生成程序（V2 環境）
uv run --no-sync avb-server --generator streamdiffusionv2 --bind tcp://127.0.0.1:5555 --config config.toml
# booth
uv run --no-sync python tools/run_booth.py --server-generator streamdiffusionv2
```

或同一個 launcher：`python tools/run_booth.py --server-generator streamdiffusionv2`（該 Python 必須已裝 V2）。

CausVid 衍生權重**未核准商用**（D-22）。這條後端只給功能原型。

## 效能與穩定性量測
- 全流程：`uv run --no-sync python tools/bench.py --stages pipeline --pipeline-generator remote://127.0.0.1:5555`（或 `streamdiffusion` 加上 `--gen-*` 參數），結果寫入 `reports/bench_pipeline.json`。
- 長時間測試：`uv run --no-sync python tools/soak.py --minutes 240 --generator remote://127.0.0.1:5555`，結果寫入 `reports/soak.json`（T-81 實機 4 小時）。
- 內容安全分類器若要用 GPU，請以 `onnxruntime-gpu` 取代 `onnxruntime`（D-27）。
