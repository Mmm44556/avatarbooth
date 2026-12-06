# avatarbooth：即時 AI Avatar 互動裝置

使用者站在大螢幕（LED 牆）前，相機拍到的人**每一幀都被生成模型即時重畫**成主題角色（例如：穿著球衣、站在球場上的足球員版本的自己），保留本人的長相特徵與動作。可以多人同時入鏡、切換主題、拍照帶走。

技術路線是**即時擴散模型 img2img（StreamDiffusion 系列）**，不是 3D avatar、不是骨架驅動角色。

本專案以 loop engineering 方式開發：每一輪讀 `docs/LOOP_PROMPT.md` 的流程執行。

## 必讀文件（依序）
1. `docs/LOOP_PROMPT.md`：每一輪要做的事、規則、何時停
2. `docs/PLAN.md`：任務清單、依賴、驗收條件（唯一的任務來源）
3. `docs/PROGRESS.md`：目前進度與上一輪留下的筆記
4. `docs/SPEC.md`：架構、模組介面、演算法、測試策略
5. `docs/DECISIONS.md`：已定案的決策與授權表；新決策追加在最後

## 硬性限制（違反任何一條都算任務失敗）
- **Python 3.10+**（以 StreamDiffusion 實際支援的版本為準），用 `uv` 管理。
- **兩種執行環境都要支援**：
  - 開發機 Mac M4（無 CUDA）：除了真正的生成模型以外，所有功能都要能跑；生成用 `PassthroughGenerator`（OpenCV 濾鏡假生成）或遠端生成伺服器。
  - 生成主機：Windows 或 Linux + NVIDIA RTX（4090/5090 等級）。真正的即時生成只在這裡跑。
- **不得在 import 階段就要求 CUDA**：`torch`、`streamdiffusion`、`tensorrt` 只在 CUDA 後端內部延遲 import。
- **授權必須可商用**，且記錄在 `docs/DECISIONS.md`。特別禁止：
  - 任何依賴 InsightFace 預訓練權重的模型（IP-Adapter-FaceID、InstantID、inswapper、多數換臉工具）。
  - CC-BY-NC 或研究限定授權的模型、LoRA、ControlNet、放大模型。
  - 基底模型尚未經人工核准前（見 DECISIONS D-06），只能用在 `cuda` 測試與內部評估，不得設為預設值。
- **不使用真實品牌與真人 IP**：主題中不得出現真實球隊隊徽、球衣品牌、贊助商、真實球員。主題要用自創隊伍與自創視覺。
- **影像不落地**：預設不儲存任何相機影像或生成結果；只有使用者在畫面上同意拍照時才存，且有保存期限（見 SPEC 4.10）。
- **所有功能都要能 headless 測試**：輸入可以是影片檔，輸出可以是 MP4/PNG/JSON。需要真相機、真螢幕、真人、或真 NVIDIA 硬體才能驗收的項目，標成 `[HUMAN]` 或 `[CUDA]`。

## 環境與指令
- `uv sync`（Mac）；`uv sync --extra cuda`（NVIDIA 主機，安裝 torch CUDA 版、StreamDiffusion、TensorRT 相關）。
- `make check` = `ruff check` + `ruff format --check` + `pytest -q` + 授權檢查。每一輪結束前必須通過。
- `make test-fast`：跳過 `slow` 測試。`make test-cuda`：只跑 `cuda` 測試（在 NVIDIA 主機上）。
- `make bench`：效能量測，輸出 `reports/bench.json`。
- 主程式：`uv run avb --help`；生成伺服器：`uv run avb-server --help`。
- 模型下載：`uv run python tools/fetch_models.py`（存到 `models/`，不進 git）。

## 專案結構
```
src/avb/core/        共用核心：相機、姿態、分割、濾波、型別（之後可與其他產品共用）
src/avb/gen/         生成：Generator 介面、Passthrough、StreamDiffusion 後端、伺服器/客戶端協定
src/avb/booth/       應用：主題、合成、放大、狀態機、UI、輸出、拍照
themes/              主題資料夾（theme.toml + 背景圖 + 疊加框；只能是自創素材）
models/              模型權重（下載，不進 git）
fixtures/            測試輸入（synthetic/ 自動產生；real/ 人工提供並記錄同意）
tests/               pytest
tools/               開發工具（下載模型、錄 fixture、bench、評估面板）
reports/             產出報告（不進 git）
```
`core/` 不得 import `gen/` 或 `booth/`；`gen/` 不得 import `booth/`。

## 程式慣例
- 型別標註；影像一律 `np.ndarray (H, W, 3) uint8 RGB`，除非註明；GPU 上的 tensor 只存在於 `gen/` 內部。
- 設定集中在 `src/avb/config.py`（dataclass），可由 CLI 參數與 `config.toml` 覆寫；主題參數在 `themes/<id>/theme.toml`。
- 每個模組附單元測試；影像演算法用合成影像或錄影 fixture 做可重現測試，時間戳用影片 PTS。
- 熱路徑（每幀執行）禁止 Python 逐像素迴圈。

## Git
- 每完成一個任務 commit 一次，訊息格式：`[T-xx] 簡述`。
- 不 commit `models/`、`reports/`、任何真人影像或生成結果；`fixtures/real/` 用 Git LFS 或放外部並在 README 說明。
