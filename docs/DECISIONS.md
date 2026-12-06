# 決策紀錄（DECISIONS）

已定案的決策不要推翻。要改的話在 PROGRESS「待人工決定」提出，由人工決定後在這裡追加新條目。

## D-01 技術路線：即時擴散 img2img
參考案例的畫面特徵（長得像本人、保留動作、多人同時轉換、靠近鏡頭時五官融化）顯示是逐幀擴散生成，而不是 3D avatar。本專案採 StreamDiffusion 系列做即時 img2img。

## D-02 核心用 Python；TouchDesigner 選配；不用 Unity
StreamDiffusion 本身是 Python，直接整合最可控，也最適合 Claude Code 自動化開發與測試。TouchDesigner 只作為選配的舞台輸出層（接收 Spout/Syphon/NDI），在編輯器中人工製作。Unity 在此產品沒有 3D 需求，不採用。

## D-03 生成獨立程序；只在本機 NVIDIA 上即時執行
生成程序與主程序分開（容錯、可遠端）。正式現場一律本機 NVIDIA（RTX 4090/5090 等級）。雲端 GPU 只用於開發期（遠端伺服器 + 錄影 fixture），不用於現場即時畫面。

## D-04 禁用 InsightFace 系列
InsightFace 的程式碼是 MIT，但預訓練權重限非商用研究；IP-Adapter-FaceID、InstantID 與多數換臉工具都依賴它，因此全部禁用。身分保留改用 strength 調整、ControlNet、臉部區域低強度混合（SPEC 4.7）。若日後取得 InsightFace 商用授權，再由人工追加決策。

## D-05 不使用真實品牌與真人 IP
參考案例中出現真實球隊隊徽、球衣品牌與贊助商；本專案主題一律自創。若客戶提供授權素材，需另立決策並保存授權文件。

## D-06 基底模型（待人工核准）
狀態：**未核准**。T-30 由 loop 整理候選比較表，人工核准後填入。
注意事項（供比較表參考）：
- SD-Turbo / SDXL-Turbo：Hugging Face 模型頁標示的授權與 Stability 官方「核心模型可依社群授權商用（年營收 < 100 萬美元免費）」的說法不一致，需人工向 Stability 或法務確認。
- 任何基於非商用基底（例如 FLUX.1-dev）的模型或 LoRA 不得使用。
- ControlNet、LoRA、放大模型、深度模型、NSFW 分類器各自需要授權紀錄。

## D-07 預設合成模式 person_on_plate
只取生成結果中的人像合成到固定背景，背景不閃爍、品質可控；`full_frame` 保留為主題選項。

## D-08 影像不落地
預設不儲存任何影像；拍照需畫面同意，本機保存，預設 24 小時自動刪除。

## D-09 拍照分享方式（待人工決定）
選項：本機區網網頁 + QR code、上傳到自有雲端並以短期連結分享、只顯示不存。涉及個資與場地網路，由人工決定。

## D-10 專案工具鏈（T-01）
- Python 3.10（`.python-version`），`requires-python >=3.10,<3.13`；uv + hatchling 建置；ruff（lint + format）、pytest。
- 設定：`src/avb/config.py` 的巢狀 dataclass；優先順序為預設值 < `config.toml` < CLI。未知 key 一律報錯，避免打錯字時悄悄用預設值。
- `photo.share_mode` 預設 `display_only`（不存檔），等 D-09 決定。

## D-11 授權閘門規則（T-02）
- 套件與權重共用 `tools/license_policy.toml`：命中拒絕樣式（GPL / LGPL / AGPL / NC / 非商用 / research-only / SSPL / BUSL）或不在允許清單一律失敗。缺少或誤導的 metadata 用逐套件覆寫處理，必須附理由，而且覆寫的授權仍要通過規則。
- LGPL 預設拒絕；確定只做動態連結時，由人工以覆寫放行並記錄理由。
- 權重另需 `approved = true`（人工核准）才能被預設設定或隨附主題引用；`allow_models` 放只適用權重的授權（例如 OpenRAIL 系列），由人工依 D-06 填入。

## D-12 MediaPipe 模型權重核准（T-03）
- Pose Landmarker（lite / full / heavy）、Image Segmenter（selfie multiclass 256、selfie segmenter）、Face Landmarker：Hugging Face `litert-community/MediaPipe-*` 模型卡標示 Apache-2.0，上游 Google model card PDF 附在同一 repo。loop 依此在 manifest 標記 `approved = true`。若人工審查有不同意見，把該條目改回 `false` 即可，check_licenses 會阻止預設設定引用它。
- 固定使用帶版本號的下載網址（`.../float16/1/...`）並鎖 sha256。

## D-13 Vision 介面細節（T-12）
- `Person.missed_frames`：離場遲滯期間（最多 29 幀）仍回報該人，bbox 用預測位置、landmark 用最後一次看到的。下游（手勢、拍照）應忽略 `missed_frames > 0` 的人；狀態機可以把他們算成「仍在場」。
- Track ID 在通過進場遲滯時才分配（從 1 起連號），tentative 的 track 不佔 ID。
- 互動區用 bbox 中心判斷；`person_mask` 在互動區矩形外歸零，避免背景路人進入合成。
- 預設模型：`mp-pose-full`、`mp-selfie-multiclass`；Face Landmarker 預設關閉（`vision.face_landmarks`）。

## D-14 手勢觸發規則（T-13）
- 同一次持續動作只觸發一次（要放下再做）；冷卻時間以「每人 × 手勢類別」計算，左右舉手共用一個冷卻（避免雙手同舉切換兩次主題）。
- 冷卻中完成的動作作廢，不在冷卻結束後補觸發，避免一直舉著手意外觸發第二次。
- `side` 是當事人的解剖學左右（landmark 15 = 左手），不受畫面鏡像影響；UI 要對應「畫面上的左右」時由 booth 層轉換。

## D-15 生成介面細節（T-20）
- `ThemeParams` 定義在 `gen/base.py`（gen 不能 import booth），是不可變的 frozen dataclass。換主題時換掉整個物件（原子交換），後端不會讀到改一半的參數。主題系統（T-40）負責把 `theme.toml` 轉成 `ThemeParams`。
- `strength` 在所有後端都代表 img2img 強度（0 = 不變、1 = 完全重畫）；Passthrough 用它混合原圖與卡通化結果，讓 Mac 上也能預覽主題強度的效果。

## D-16 生成程序通訊（T-21）
- ZeroMQ REQ/REP + Lazy Pirate（逾時就重建 socket）。不用 DEALER/ROUTER：生成本來就是一次一幀，REQ/REP 最簡單，也能自然限制同時只有一個請求在處理。
- 傳輸方式：同一台機器用 `shm`（ZeroMQ 只傳控制訊息）或 `raw`；跨機器用 `jpeg`（或頻寬夠時用 `raw`）。預設 `raw`，因為兩種部署都能用。
- `gen.timeout_ms` 預設 500 ms：正常生成約 50 ms，500 ms 足以涵蓋偶發的延遲尖峰，又能確保 1 s 內發現生成程序異常。伺服器在 bind 之前先暖機，客戶端不會遇到冷啟動的第一幀。

## D-17 Conditioning（T-22）
- 裁切框平滑用臨界阻尼彈簧（ω=6）。比較過 EMA、雙 EMA、One-Euro 後選它：雜訊壓得最好，人進出時鏡頭是滑順的 S 形移動而不是跳動。
- 控制圖一律是生成解析度的 (h, w, 3) uint8 RGB（ControlNet 輸入格式）。pose 的時間平滑做在 landmark 上，不做在圖上，避免殘影。
- coasting 的人（`missed_frames > 0`）仍算進裁切範圍，但不畫進 pose 圖。

---

## 授權表
新增依賴或權重時追加一列。`tools/check_licenses.py` 會檢查套件；權重另記在 `models/manifest.toml`。

| 項目 | 用途 | 授權 | 狀態 |
|---|---|---|---|
| numpy, scipy | 影像處理 | BSD | ✅ |
| opencv-contrib-python | 影像處理、光流、影片讀寫、相機 | Apache-2.0（wheel 內含 FFmpeg 動態函式庫，LGPL-2.1，未修改、動態連結） | ✅（FFmpeg 條款見 PROGRESS 待人工決定） |
| MediaPipe 模型權重（pose / segmenter / face） | 姿態、分割、臉部 landmark | Apache-2.0（HF 模型卡，見 D-12） | ✅ |
| mediapipe（Python 套件，1.3.0） | 推論 | Apache-2.0 | ✅（間接依賴 matplotlib、Pillow〔MIT-CMU〕、sounddevice 等皆寬鬆授權） |
| pyzmq 27.3.0 | 生成伺服器通訊 | BSD-3-Clause（內含 libzmq 4.3.5，MPL-2.0，未修改） | ✅ |
| StreamDiffusion | 即時生成管線 | Apache-2.0 | ✅（使用分支時需另確認） |
| StreamDiffusionV2 | 實驗 | Apache-2.0（HF 模型卡標示） | T-35 確認 |
| torch, diffusers, transformers | 生成 | BSD / Apache-2.0 | T-31 確認 |
| TensorRT | 加速 | NVIDIA 授權條款 | T-32 確認可隨產品部署 |
| 基底模型 / LoRA / ControlNet | 生成 | 見 D-06 | ❌ 待核准 |
| Spout / Syphon / NDI 套件 | 輸出到 TouchDesigner | 各自條款（NDI SDK 有專屬授權） | T-51 確認 |
| NSFW 分類器 | 內容安全 | 待選 | T-70 確認 |
| pytest, ruff, hatchling, tomli | 開發 / 建置 / 3.10 讀 TOML | MIT | ✅ |
| InsightFace 預訓練權重 | — | 非商用 | ⛔ 禁用（D-04） |
