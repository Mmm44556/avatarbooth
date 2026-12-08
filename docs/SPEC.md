# 技術規格（SPEC）

## 1. 目標與範圍

### 參考案例
展場 LED 牆前架一台相機，使用者入鏡後，畫面上的他變成「穿著球衣、站在球場裡的足球員版本」，保留臉型、鬍子、髮色、帽子等特徵與即時動作，可多人同時入鏡、可切換主題（不同球場與隊伍）。從畫面判斷是逐幀 img2img 擴散生成：動作快或靠近鏡頭時會出現臉部模糊、融化的瑕疵。

### v1 要做到
- 1–3 人同時入鏡，即時轉換成主題角色，保留本人特徵與動作。
- 主題可切換（至少 3 個自創主題），換主題 < 1 秒、不中斷畫面。
- 待機畫面 → 有人入鏡自動開始 → 離開自動回到待機。
- 手勢操作：舉手停留切換主題；拍照（需同意）。
- 輸出直立 1080×1920（或設定的解析度）到全螢幕，或用 Spout/NDI 送給 TouchDesigner。
- 開發機 Mac M4 上可用假生成器跑完整流程；NVIDIA 主機上跑真生成。

### v1 不做
- 3D avatar、骨架驅動角色。
- 雲端即時生成（延遲太高；雲端只用於開發期遠端測試）。
- 臉部辨識式的身分保留（InsightFace 系列，授權禁止，見 D-04）。
- 真實品牌、球隊、球員主題（需另外取得授權，不在本專案範圍）。

### 效能目標（生成主機 RTX 4090 等級，以實測為準）
| 項目 | 目標 |
|---|---|
| 生成解析度 | 512×512 起（直立畫面可用 512×896 等，依模型支援） |
| 生成幀率 | ≥ 20 fps（目標 30） |
| 相機到畫面總延遲 | ≤ 150 ms |
| 換主題 | ≤ 1 s，期間畫面不黑屏 |
| 輸出幀率 | ≥ 30 fps（生成幀之間可插值或沿用） |
| Mac 上 Passthrough 模式 | ≥ 30 fps 完整流程 |

這些是目標值，不是保證值；T-34、T-90 負責實測，未達標時拆出優化任務或在 PROGRESS 提出取捨。

## 2. 架構

```
┌─────────────── 主程序（booth，可在 Mac 或生成主機） ───────────────┐
│ FrameSource → Vision（MediaPipe 姿態、分割、入鏡偵測、手勢）         │
│     │                                                               │
│     ├─▶ Conditioning（控制圖：姿態骨架圖 / 邊緣 / 深度，依主題設定）  │
│     ▼                                                               │
│ GeneratorClient ──(本機 shared memory 或網路 ZeroMQ)──▶ 生成程序     │
│     ▲                                                               │
│     └── 生成幀 ── Compositor（背景圖、人像遮罩、羽化、調色、疊加框）   │
│                  → Upscaler → Output（全螢幕 / Spout / NDI / 檔案）   │
│ StateMachine（待機、進行中、拍照、重置）＋ UI 疊加層                   │
└─────────────────────────────────────────────────────────────────────┘
┌─────────────── 生成程序（gen server，只在 NVIDIA 主機） ─────────────┐
│ StreamDiffusion（img2img + ControlNet + LoRA + TensorRT）            │
│ 主題參數熱切換、暖機、健康檢查                                        │
└─────────────────────────────────────────────────────────────────────┘
```

- **生成獨立成程序**：CUDA 當掉或顯存不足不會拖垮主程序；同一套協定在 Mac 開發時可以連到雲端 GPU 上的生成伺服器（延遲高，只用於開發測試）。
- 本機部署時用 shared memory 傳影像；跨機器用 ZeroMQ（影像 JPEG 或 raw，可設定）。
- headless 模式：FrameSource 讀影片、Output 寫 MP4，`--sync` 讓所有步驟同步執行以便重現。

## 3. 資料結構（`src/avb/core/types.py`）

```python
@dataclass
class Person:
    track_id: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 像素
    landmarks_xy: np.ndarray  # (33, 2) 像素，未鏡像
    visibility: np.ndarray  # (33,)
    face_landmarks_xy: np.ndarray | None  # (478, 2)，MediaPipe Face Landmarker，可選


@dataclass
class VisionResult:
    frame_id: int
    timestamp_ms: int
    persons: list[Person]
    person_mask: np.ndarray  # (H, W) float32 0..1，所有人的聯集
    seg_classes: np.ndarray | None  # (h, w) uint8，多類別分割
    gestures: list[GestureEvent]
    detections: int  # 這一幀整張畫面偵測到的姿態數（互動區外、尚未確認的都算；T-101 空場景判斷）


@dataclass
class GenRequest:
    frame_id: int
    timestamp_ms: int
    image: np.ndarray  # (h, w, 3) uint8 RGB，已裁切/縮放到生成解析度
    control: dict[str, np.ndarray]  # 控制圖，key = "pose" | "canny" | "depth"
    theme_id: str
    params_version: int  # 主題參數版本，熱切換用


@dataclass
class GenResult:
    frame_id: int
    image: np.ndarray  # (h, w, 3) uint8 RGB
    latency_ms: float
    skipped: bool  # 相似度過濾器略過時為 True（沿用上一幀）
    pending: bool  # 影片型生成器還沒有任何解碼（T-86）：image 只是輸入，booth 沿用上一張輸出，不顯示原始相機
```

生成器可選方法 `reset_stream()`（T-86）：清掉影片型生成器（V2）的所有時間狀態，包括最後一張解碼。booth 每次進入 IDLE 都會呼叫（新訪客不會看到上一位），也會清掉 GenWorker 的最後結果；伺服器協定對應 `{"type": "reset"}`。換主題保留最後一張解碼直到新主題出圖。

## 4. 模組規格

### 4.1 FrameSource（`core/capture.py`）
- `WebcamSource`、`VideoSource(path, loop, realtime)`、`ImageSequenceSource`。
- 介面 `read() -> (frame_id, timestamp_ms, rgb) | None`；影片來源用 PTS 當時間戳。
- 相機設定：解析度、fps、手動曝光/白平衡（OpenCV 支援時），避免展場燈光讓畫面忽明忽暗。

### 4.2 Vision（`core/vision.py`）
- MediaPipe Pose Landmarker（`num_poses = 3`，VIDEO 模式）、Image Segmenter（selfie multiclass 或 selfie segmentation）、可選 Face Landmarker。
- 人物追蹤：用 bbox IoU + 中心距離給穩定的 `track_id`；人物進出要有遲滯（進入需連續 5 幀、離開需連續 30 幀）。
- `person_mask`：分割結果做時間平滑（指數平均）+ 形態學清理。
- 入鏡區域：只處理畫面中設定的「互動區」內的人（避免背景路人觸發）。

### 4.3 手勢（`core/gestures.py`）
- 舉手：手腕高於頭頂（landmark 15/16 的 y 小於 0 號點）持續 ≥ 0.8 s → `RaiseHand(track_id, side)`。
- 雙手比框（選配）：兩手腕與頭部形成框形持續 1 s → `TakePhoto`。
- 每個手勢觸發後有冷卻時間（預設 2 s）。

### 4.4 Conditioning（`booth/conditioning.py`）
- 生成輸入裁切：依所有人的 bbox 聯集加邊界，裁切成生成解析度的長寬比；無人時用整個畫面。裁切框做時間平滑，避免畫面晃動。
- 遮罩與相機背景取自生成結果所對應的那一幀（`GenResult.frame_id`；V2 回傳的是較舊相機幀的解碼，booth 在 V2 restyle 路徑保留最近 48 幀的 Conditioned 對應，逐幀生成器只保留 4 幀；對應的幀已不在時改用最新一幀並在 log 記 `cond_miss`，T-100）。V2 restyle 路徑在有 `person_on_*` 主題時保留人像分割。
- `conditioning.follow_people`（auto/on/off）：auto 在 V2 restyle 路徑關閉，固定用整個相機畫面（影片模型會把虛擬攝影機的平移縮放當成場景運動，加重殘影；人靠近時也會放得很大）。
- 控制圖（依主題 `controls` 設定，可多個）：
  - `pose`：把 MediaPipe 33 點畫成 OpenPose 風格骨架圖（ControlNet openpose 用）。
  - `canny`：OpenCV Canny，閾值可設定，只取人像遮罩內。
  - `depth`：選配，需要可商用的深度模型（例如 Depth Anything 系列中授權可商用的版本，T-33 確認）。
- 控制圖的時間平滑（避免閃爍傳遞到生成結果）。

### 4.5 Generator 介面（`gen/base.py`）
```python
class Generator(Protocol):
    def load_theme(self, theme: ThemeParams) -> None: ...  # 熱切換，不中斷
    def generate(self, req: GenRequest) -> GenResult: ...
    def warmup(self) -> None: ...
    def health(self) -> dict: ...
```
實作：
- `PassthroughGenerator`（Mac/CI）：OpenCV 卡通化濾鏡 + 依主題調色，模擬延遲參數，讓整條管線可測。
- `StreamDiffusionGenerator`（CUDA，T-30～T-34）。
- `RemoteGenerator`：透過 ZeroMQ 連到 `avb-server`（任何一種實作都可以在伺服器端）。
- `StreamDiffusionV2Generator`（實驗，T-35）：影片擴散版本，時間一致性較好但較吃顯卡；只有在 T-35 實測達標才考慮切換。GPU 執行緒跑 chunk，`generate()` 只放入相機幀並回傳最新解碼幀，沒有播放延遲；新 chunk 解碼後丟掉上一個 chunk 還沒播完的幀。相機幀依 PTS 以 min(`gen.v2_fps`, 實測 GPU 速率) 等間隔取樣，送進 V2 的幀時間連續（輸入跳格會造成殘影）。已餵 chunk 卻超過 `gen.v2_stall_s`（預設 3 秒）沒有輸出時，`generate()` 拋 `GenerationError` 並重設串流，不會停在最後一張。

### 4.6 StreamDiffusion 後端（`gen/streamdiffusion_backend.py`）
- 使用 StreamDiffusion（Apache-2.0）或其維護中的分支（例如 Daydream 的分支，需確認授權並記錄）。以實際安裝版本的 API 為準。
- 模式：img2img；1–4 個去噪步驟（t_index_list 可設定）；TensorRT 加速（首次建置引擎要快取到 `models/trt/`）。
- 主題參數：`prompt`、`negative_prompt`、`strength`（img2img 變形強度，預設 0.4–0.6）、`guidance_scale`、`seed`（固定）、`lora`（路徑 + 權重）、`controlnets`（類型 + 權重；V2 restyle 不使用）。img2img 起點一律是鏡頭裁切（D-35）。
- 熱切換：prompt、strength、ControlNet 權重可即時改；LoRA 切換若需要重建，則在背景準備好再交換，期間沿用舊主題輸出。
- 相似度過濾（stochastic similarity filter）：輸入與上一幀差異小時略過生成，沿用上一幀，降低 GPU 負擔與閃爍。
- 錯誤處理：顯存不足 → 降解析度或步數重試 → 失敗則回報 `health` 異常，由主程序切換到「維護畫面」。

### 4.7 身分保留（不使用臉部辨識模型）
本人特徵靠以下方式保留，不使用 InsightFace 系列：
1. 適中的 `strength`：越低越像本人、越高越像主題。每個主題各自調整。
2. ControlNet（pose / canny）鎖住姿態與輪廓。
3. 臉部區域的 `strength` 可以比身體低（臉部遮罩來自 Face Landmarker；若後端不支援區域強度，則用「生成後把臉部區域與較低強度的結果混合」的方式近似）。
4. 評估：`identity_proxy`：在原圖與生成圖上分別跑 MediaPipe Face Landmarker，比較正規化後的臉部幾何（眼距、鼻長、臉寬比例等）差異；搭配人工評估面板（T-62）。這只是代理指標，不是身分辨識。

### 4.8 時間穩定性（`booth/temporal.py`）
擴散逐幀生成的主要瑕疵是閃爍與五官融化。措施：
- 固定 seed、適中 strength、相似度過濾（4.6）。
- 輸出端時間混合：`out_t = α·gen_t + (1−α)·warp(out_{t−1})`，`warp` 用光流（OpenCV DIS optical flow，在相機影像上算）把上一幀對齊到這一幀；動作大的區域 α 提高（避免拖影），靜止區域 α 降低（抑制閃爍）。
- 指標：
  - `flicker`：在相機影像中靜止的像素（光流 < 0.5 px），計算相鄰生成幀的平均絕對差。
  - `warp_error`：用相機影像算的光流把 gen_{t−1} 對齊到 t，與 gen_t 的平均誤差（人像遮罩內）。
- 驗收以「相對於未處理的逐幀生成」的改善比例計算（PLAN T-50）。

### 4.9 合成與主題（`booth/compositor.py`、`booth/theme.py`）
主題資料夾 `themes/<id>/`：
```
theme.toml        # 名稱、prompt、negative_prompt、strength、controls、lora、調色、版面
background.png    # 背景圖（自創；可用生成模型事先產生，但不得含真實品牌）
overlay.png       # 疊加框（含透明通道），例如記分板樣式的底框
preview.png       # 選單縮圖
background_landscape.png / overlay_landscape.png  # 選用：橫式輸出（display 寬 > 高）時改用
```
- 兩種合成模式（主題設定）：
  - `full_frame`：整張畫面都由生成模型產生（背景也是生成的）。三個示範主題目前用此模式，用來對照官方 V2 整段播出。
  - `person_on_camera`：只取生成結果中的人像，合成到**生成來源那一幀的相機畫面**上（背景是現實，跟著鏡頭動）。`cutout.clean_plate` 預設關閉；打開才會改用沒人時凍結的空場景。把 `theme.toml` 的 `mode` 改回這個就只換人。
  - `person_on_plate`：只取生成結果中的人像（用 `person_mask` 對應到生成座標），合成到 `background.png` 上；背景穩定、不閃爍。**預設此模式**。
- 生成外觀：一律鏡頭 restyle（D-35）。img2img 起點是鏡頭畫面；主題只提供 prompt 與 strength。`generation.appearance = "character"` 已撤回，載入時會失敗。
- 遮罩羽化、邊緣光（rim light）調整、整體調色（LUT 或簡單曲線），讓人和背景融合。
- `overlay.png` 最後疊上。橫式輸出優先用 `*_landscape.png`；沒有就把直式素材 cover 裁切（邊框會被裁掉）。
- 生成解析度與 `display` 要同方向（例：16:9 螢幕用官方 V2 的 gen 832×480、display 1920×1080；9:16 LED 用 480×832、1080×1920），否則視窗會加黑邊或裁掉大半。寬高比容差 3%（832×480 對 16:9 差 2.5%）。
- 負面提示詞預設包含避免文字與標誌的詞（logo、text、watermark、brand 等），減少生成出看起來像真實品牌的標誌。

### 4.10 拍照（`booth/photo.py`）
- 觸發：手勢或按鍵 → 顯示同意畫面（文字說明用途與保存期限）→ 使用者用手勢確認 → 3 秒倒數 → 擷取輸出畫面（不含 UI）。
- 儲存：只存最終合成圖，存在本機 `photos/`，預設保存 24 小時後自動刪除（可設定）。
- 分享方式（QR code 連到哪裡）是待人工決定的事項（D-09）；v1 先做「本機區網網頁 + QR code」與「只顯示不存」兩種模式。

### 4.11 輸出（`booth/output.py`）
- `WindowOutput`：全螢幕視窗（pygame 或 OpenCV，實作時選一個並記錄），可指定螢幕、旋轉 90°（直立 LED）。
- `SpoutOutput`（Windows）/ `SyphonOutput`（macOS）：送給 TouchDesigner；`NdiOutput`：跨機器。使用的套件授權要記錄（NDI SDK 有自己的條款）。
- `FileOutput`：MP4（headless 測試）。
- 鏡像：預設鏡像顯示（像照鏡子），只在輸出前做一次。

### 4.12 放大（`booth/upscale.py`）
- 生成解析度 → 輸出解析度。預設：OpenCV 高品質縮放 + 輕度銳化（零授權風險、最快）。
- 選配：可商用授權的 AI 放大模型（T-43 確認授權與速度），僅在生成主機 GPU 有餘裕時啟用。

### 4.13 狀態機（`booth/state.py`）
```
IDLE（待機動畫） --有人在互動區連續 0.5 s--> LIVE
LIVE --所有人離開互動區連續 2 s--> IDLE
LIVE --拍照手勢--> CONSENT --確認--> COUNTDOWN --> CAPTURE --> SHARE(顯示 10 s) --> LIVE
CONSENT --拒絕或 8 s 無回應--> LIVE
任何狀態 --生成程序異常--> MAINTENANCE（顯示品牌待機畫面，背景重啟生成程序）--恢復--> IDLE
```
- 每位新使用者進入時可自動輪播主題，或固定預設主題（設定）。

### 4.14 內容安全（`booth/safety.py`）
- 對生成結果跑 NSFW 分類器（選用授權可商用的模型，T-80 確認並記錄）；判定不安全時改顯示調色後的相機原圖，並記錄事件（不存影像）。
- 主題審核清單（人工）：prompt、LoRA、背景圖不得含真實品牌、真人、仇恨或不當內容。

### 4.15 CLI
```
avb --source 0|video.mp4 --theme <id> [--generator passthrough|streamdiffusion|streamdiffusionv2|remote://host:port]
    [--output window|spout|syphon|ndi|file:out.mp4] [--headless] [--sync] [--no-mirror]
    [--config config.toml] [--hud]
avb-server --generator streamdiffusion|streamdiffusionv2 --bind tcp://0.0.0.0:5555 [--trt]
```
鍵盤：←/→ 換主題、P 拍照、H 顯示 HUD（各階段耗時、fps、延遲、顯存、人數）、F 全螢幕、Q 離開。

## 5. 測試策略
- **CI / Mac**：全部模組用 `PassthroughGenerator` 與錄影或合成 fixture 測試；`cuda` 標記的測試自動略過。
- **CUDA**：在 NVIDIA 主機（或雲端 GPU）跑 `make test-cuda` 與 `make bench`，結果寫進 PROGRESS。
- **合成 fixtures**：程式產生的測試影片（移動的幾何人形 + 已知遮罩），用來測裁切平滑、遮罩、合成、時間混合、狀態機。
- **真人 fixtures**（`[HUMAN]`）：至少 4 段 20–30 秒：單人慢動作、單人快速動作與靠近鏡頭、兩人同時入鏡、多人進出。錄影工具 `tools/record_fixture.py`。
- **品質評估面板**：`tools/eval_panel.py` 對同一段影片輸出「原圖 / 生成 / 處理後」並排的影片與網頁，附 flicker、warp_error、identity_proxy 數字，供人工比較不同主題參數。
- **效能**：`make bench` 跑 600 幀，輸出各階段 p50/p95、端到端延遲、GPU 顯存峰值。
