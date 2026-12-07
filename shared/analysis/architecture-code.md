# 架構與 Python 熱路徑程式碼審查（architecture-code）

- 範圍：`src/avb/booth/*`、`src/avb/core/*`、`src/avb/gen/*`、`src/avb/config.py`、`src/avb/cli.py`、`src/avb/server_cli.py`
- 方法：只做靜態閱讀（Read / grep / git），**沒有執行任何程式、沒有 profiling、沒有 GPU 主機**。
- 基準分支：`feat/character-appearance`（HEAD `b544fec`）。
- 所有「會變快 / 省多少」的描述都是推論，一律標 **⚠️ 尚未實測**。PROGRESS 裡已有的實測數字（例如 Mac 上 vision 26–40 ms、composite 2.4 ms、V2 260–290 ms/chunk）是別人量的，這裡只引用、沒有重新驗證。

---

## 1. 能優化的地方（摘要清單）

1. **同一張生成結果被重複後製**：live 模式下生成比相機慢（V2 約 13–16 fps、相機 30 fps）時，`_finish` 每個相機幀都對同一張生成圖重跑安全檢查送件、生成圖分割（MediaPipe）、時間穩定、整張合成。⚠️ 尚未實測
2. **人像分割做兩次**：`cutout.mask = "generated"`（預設）時，Vision 對相機幀做一次分割，`_cutout` 又對生成圖做一次。相機那份只在安全攔截時才用到。⚠️ 尚未實測
3. **遮罩先放大到相機全解析度再縮回生成解析度**：Vision 把遮罩 resize 到 1920×1080 float32，Conditioner 再 `astype` 複製一次並 warp 回 512×896。restyle 路徑沒有分割時，每幀還會配置一張全解析度的 `np.ones`。⚠️ 尚未實測
4. **`person_on_camera` 合成的冗餘工作**：每幀對背景（多數時候是不變的 clean plate）做 flip、銳化、放大到 1080×1920；人像整張放大到輸出解析度後只取 bbox 那一塊；alpha 也整張放大。⚠️ 尚未實測
5. **未使用的分割類別圖**：`output_category_mask=True`，再 `.copy()`、再用 INTER_NEAREST 放大到全解析度，但 `seg_classes` 下游沒有人讀。⚠️ 尚未實測
6. **全域把 OpenCV 執行緒限制為 2**：`avb` 每次啟動都呼叫 `limit_cpu_threads(2)`，不只 V2 A/B。全解析度的 resize、remap、cvtColor 都受影響。⚠️ 尚未實測
7. **V2 GPU 執行緒**：每 3 ms 輪詢取鎖；uint8 轉 float32 與正規化在 CPU 上做完才搬上 GPU；V2 輸出依 booth 迴圈速率一次播完，不依時間戳。⚠️ 尚未實測
8. **輸出端多餘的配置與轉換**：WindowOutput 每幀先做全解析度 RGB→BGR 再 letterbox，letterbox 每幀新配置畫布；Spout 多一次 `tobytes()`；UI 每幀 `frame.copy()`。⚠️ 尚未實測
9. **相機擷取與 vision 在同一個執行緒**：沒有設定 `CAP_PROP_BUFFERSIZE` 或 MJPG FOURCC。vision 慢於 33 ms 時，驅動緩衝裡的舊幀可能增加延遲。⚠️ 尚未實測
10. **記憶體**：`_conds` 對所有生成器都保留 48 幀（含 float32 遮罩）；UI 文字層快取每項是全解析度 RGB + float32 alpha，最多 64 項。⚠️ 尚未實測
11. **重複實作**：`cuda_available`、輸入驗證、float→uint8、`CONTROL_KINDS`、latest-wins worker、縮圖函式各有 2–3 份。
12. **錯誤處理與資源釋放**：`close()` 鏈只要其中一個物件丟例外，後面的就不會被關閉；`from_config` 失敗時已開啟的資源會洩漏；SD1.5 後端的熱更新和 `img2img` 有競態；V2 的 `close()` 可能在 GPU 執行緒還在跑時關掉 pipeline。
13. **分層小瑕疵**：booth 的正式調色依賴假生成器模組裡的 `grade`（`booth/compositor.py` → `gen/passthrough.py`）。

---

## 2. 發現

### 2.1 熱路徑：重複計算與多餘工作

**F-1 同一張生成結果每個相機幀都重新後製**
- `src/avb/booth/app.py:364-372`：live 模式 `self.worker.latest()` 會一直回傳同一個 `_result`，直到下一次 `generate` 完成，接著每幀都呼叫 `_finish`。
- `src/avb/gen/streamdiffusion_v2.py:236-247`：`_out` 空了的時候，V2 每次 `generate()` 都回傳同一個 `self._last`（尺寸相同時 `_resize` 回傳原物件，見 `:89-93`），只是包在新的 `GenResult` 裡。
- `src/avb/booth/app.py:374-395`（`_finish`）每次都會：
  - `self.safety.check(image)`（`:378`）：背景模式下會再把同一張圖送去分類。`src/avb/booth/safety.py:225-226`
  - `self.stabilizer(...)`（`:390`）：非 restyle 路徑上，對同一對 (gen, cam) 再做一次 DIS 光流與混合。光流為 0，但混合會把「同一張圖重複」當成更多歷史。
  - `_cutout` → `self.gen_segmenter.segment(gen, ...)`（`:405-413`）：在主執行緒上同步對同一張生成圖跑 MediaPipe，時間戳是假的（`+= 33`，`:407`）。
  - `self.compositor.compose(...)`（`:393`）：整張重新合成。
- PROGRESS 記錄的 V2 實測是 4 幀/chunk、260–290 ms/chunk，所以 30 fps 的 booth 迴圈中大約一半以上的幀是重複的。重複後製的成本佔多少：⚠️ 尚未實測。

**F-2 人像分割跑兩次**
- `src/avb/booth/app.py:764-779`：只要主題庫裡有任何一個非 `full_frame` 主題，Vision 就保留分割（`segment=not restyle or cutout`）。判斷依據是所有主題，不是目前主題。
- `src/avb/booth/app.py:768-772`：`cutout.mask == "generated"`（`src/avb/config.py:83` 預設）時，另外建一個 `MediaPipeSegmenter` 來切生成圖。
- `src/avb/booth/app.py:404-413`：有 `gen_segmenter` 時，`cond.mask`（相機分割）會被覆蓋。只有 `full_frame` 或安全攔截（`:402-403`）才會用到相機遮罩。
- 結論：預設設定下，每幀有兩次 MediaPipe 分割，其中相機那一次大多是浪費。IDLE 狀態下 Vision 也照樣分割（`src/avb/core/vision.py:276-281`），但 IDLE 判斷有沒有人只需要 pose。⚠️ 尚未實測

**F-3 遮罩的全解析度往返**
- `src/avb/core/vision.py:311-313`：沒有分割器時（restyle 且沒有 cutout 主題），每幀配置 `np.ones((h, w), np.float32)`，1080p 約 8 MB。
- `src/avb/core/vision.py:318-322`：有分割時，遮罩在推論尺寸（≤960 或 640）做平滑，然後 **resize 到相機全解析度**；`classes` 也用 INTER_NEAREST 放大到全解析度。
- `src/avb/core/vision.py:323-325`：互動區用 `mask * zone` 在全解析度相乘，又配置一張。
- `src/avb/booth/conditioning.py:285`：`vision.person_mask.astype(np.float32)` 再完整複製一次（astype 預設會複製），然後 `warpAffine` 回生成解析度。
- 結論：一張遮罩從小圖放大到全解析度再縮回去，每幀多出 2–3 張全解析度 float32 配置和一次全解析度 resize。⚠️ 尚未實測

**F-4 沒有人用的分割類別圖**
- `src/avb/core/vision.py:126`：`output_category_mask=True`。
- `src/avb/core/vision.py:136`：`res.category_mask.numpy_view()[..., 0].copy()`。
- `src/avb/core/vision.py:321-322`：放大到全解析度。
- `grep seg_classes` 只出現在 `src/avb/core/types.py:38`，booth 和 gen 都沒有讀它。⚠️ 尚未實測（MediaPipe 產生 category mask 本身的成本未知）

**F-5 合成器（`person_on_camera` / `person_on_plate`）**
- `src/avb/booth/compositor.py:224-229`：`person_on_camera` 每幀對背景做 `cv2.flip`，再用 `Upscaler` 放大到輸出解析度。`Upscaler` 先 GaussianBlur 和 addWeighted 銳化（`src/avb/booth/upscale.py:33-35`），再 cubic resize（`:39`）。
  - 有 clean plate 時（`src/avb/booth/app.py:415-417`），背景在有人期間完全不變：plate 只在畫面沒人時更新（`:420-432`）。所以這段每幀的 flip、銳化、放大都在重算同一個結果。
  - 對真實相機背景做銳化本身也可能讓雜訊更明顯（畫質問題，非效能）。
- `src/avb/booth/compositor.py:241-242`：`person = self.upscale(img, w, h)` 把整張生成圖放大到 1080×1920，`a = cv2.resize(alpha, (w, h))` 也整張放大，但 `:243-245` 只用 bbox 內的 ROI。
- `src/avb/booth/compositor.py:194` 和 `:232`：同一張 alpha 算了兩次 `bbox`。
- `src/avb/booth/compositor.py:195`：`img = gen.copy()` 整張複製，之後只改 ROI。
- `src/avb/booth/compositor.py:188-191`：`full_frame` 模式下也會 flip mask，還配置一張 `np.ones` 的 alpha，但 `compose` 的 full_frame 分支（`:219-222`）兩者都沒用到。
- `src/avb/booth/compositor.py:86-89`：`blend_over` 每次都 `alpha.astype(np.float32)`（已經是 float32 也會複製）並算 `1.0 - a`。疊加框的 alpha 和 1−alpha 在 `set_theme` 時就能預先算好（`:144-148`），每幀卻重算。
- 以上影響：⚠️ 尚未實測。

**F-6 時間穩定（非 V2 路徑）**
- `src/avb/booth/temporal.py:142`：`self._prev_cam = cam.copy()`。`cam` 是 `Conditioned.image`，每幀都是新配置、之後也不會被修改，這次複製多餘。
- `src/avb/booth/temporal.py:118-140`：每幀產生約 10 張生成解析度的暫存陣列（`flow / scale`、`gx + flow`、`np.maximum`、`np.clip`、`astype`、`np.where` 等）。生成解析度下單張約 1–2 MB，屬於次要問題。⚠️ 尚未實測
- restyle（V2）路徑已經停用（`src/avb/booth/app.py:245`）。

**F-7 Conditioning 對 V2 會丟掉的幀也做完整工作**
- `src/avb/booth/app.py:476`：每個 active 幀都跑 `self.conditioner(rgb, vis)`，包括全解析度 warp 和遮罩 warp。
- `src/avb/gen/streamdiffusion_v2.py:249-262`：V2 只依 PTS 以 ≤16 fps 取樣，其餘輸入直接丟掉。
- 被丟掉的幀所做的 conditioning 只用來填 `_conds`（`src/avb/booth/app.py:340-342`），但這些 id 永遠不會被 V2 回傳。⚠️ 尚未實測

### 2.2 色彩轉換、resize、拷貝

**F-8 輸出**
- `src/avb/booth/output.py:159`：`cv2.cvtColor(rotate(frame, ...), RGB2BGR)` 在 1080×1920 全解析度上做。
- `src/avb/booth/output.py:160-161` → `:52-63`：letterbox 再縮小（直式內容放進橫式螢幕時約縮成 608×1080），而且每幀新配置 `np.zeros` 畫布（`:60`）。
- 先 letterbox 再轉色，或者用預先配置的畫布，就能少一次全解析度轉換和一次 6 MB 配置。
- `src/avb/booth/output.py:308`：Spout 的 `img.tobytes()` 又複製了一份 RGBA，約 8 MB。`_rgba` 本身（`:291-292`）也是一次配置。
- 全管線的色彩轉換：輸入 BGR→RGB 一次（`src/avb/core/capture.py:59-64, 236`），輸出 RGB→BGR 一次。這是 CLAUDE.md 規定影像一律用 RGB 的代價，不建議改。
- 影響：⚠️ 尚未實測。

**F-9 UI**
- `src/avb/booth/ui.py:247`：每幀 `out = frame.copy()`（1080×1920）。`frame` 多數時候是 `compose` 剛產生的新陣列，只有 `compose_empty` 的快取和 `last_frame` 需要保護。
- `src/avb/booth/ui.py:213-228`：文字層快取每一項是全解析度 RGB（約 6.2 MB）加 float32 alpha（約 8.3 MB），上限 64 項。最壞情況約 0.9 GB，實際數量看狀態組合。⚠️ 尚未實測

**F-10 V2 前後處理**
- `src/avb/gen/streamdiffusion_v2.py:518-519`：`torch.from_numpy(frames).to(float32).div_().sub_()` 在 **CPU** 上把整個 chunk 轉成 float32 並正規化，然後才 `permute(...).to(device, bfloat16)`。
  - 先把 uint8 搬上 GPU（可用 pinned memory 加 `non_blocking`）再在 GPU 上轉型，可以省掉 CPU 的 float 轉換，H2D 傳輸量也只有 1/4。
- `src/avb/gen/streamdiffusion_v2.py:342` 和 `:551`：`_to_uint8_video` 呼叫了兩次，第二次是 no-op。
- `decode_chunk` 回傳的型別（CPU numpy 還是 GPU tensor）要看上游套件，repo 裡沒有原始碼可以確認。
- 影響：⚠️ 尚未實測。

**F-11 SD1.5 後端前後處理**
- `src/avb/gen/streamdiffusion_backend.py:419`、`:429`、`:484-488`：每幀 numpy → PIL，控制圖也是每幀 numpy → PIL；wrapper 內部再轉成 tensor。
- `src/avb/gen/streamdiffusion_backend.py:305`、`:438-442`：`output_type="np"` 拿到 float 結果，再在 CPU 上 clip、乘 255、轉 uint8。
- 如果 wrapper 支援 tensor 進出，可以少兩次 CPU 轉換。⚠️ 尚未實測，也要看 Daydream 分支的 API。

### 2.3 執行緒、GIL、鎖

**F-12 全域執行緒上限**
- `src/avb/cli.py:63-65` 和 `src/avb/server_cli.py:69-71`：一律呼叫 `limit_cpu_threads(2)`。
- D-34 原本寫的是「A/B 啟動時」才限制，但 booth 在 Mac Passthrough、SD1.5、V2 下全都受 `cv2.setNumThreads(2)` 影響（`src/avb/core/threads.py:22`）。合成、輸出、warp 這些全解析度 OpenCV 運算可能因此變慢。⚠️ 尚未實測
- `src/avb/core/threads.py:29`：`min(n, 1) if n == 1 else 1` 不論 n 多少都等於 1，寫法容易誤導。

**F-13 V2 GPU 執行緒輪詢**
- `src/avb/gen/streamdiffusion_v2.py:332-334`：緩衝不足一個 chunk 時 `self._stop.wait(0.003)`，等於每秒約 333 次喚醒和取鎖。booth 程序內直接用 V2 時（不經 remote），這會和主執行緒、vision 搶 GIL。
- 改成在 `generate()` append 時 notify 的 `Condition`，就能避免空轉。⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:223-239`：每次 `generate()` 取兩次鎖，影響很小。

**F-14 V2 輸出沒有依時間節奏播放**
- `src/avb/gen/streamdiffusion_v2.py:236-238` 每次 `generate()` pop 一幀；`:367-371` 新 chunk 到達時清掉剩下的幀。
- booth 迴圈是 30 fps，所以一個 4 幀的 chunk 大約 133 ms 就播完，接著停在最後一幀直到下一個 chunk（約 270 ms 後）。畫面會出現「快播後停住」的節奏不均（judder）。依 chunk 的實測間隔平均分配播放時間，可以讓播放更平順。
- 這是體感問題，不是 CPU 問題。⚠️ 尚未實測（需要實機觀察）

**F-15 SD1.5 後端熱更新的競態**
- `src/avb/gen/streamdiffusion_backend.py:354-356`：`load_theme` 的熱更新路徑在 `self._lock` 內呼叫 `pipe.wrapper.update_stream_params(...)`。
- 但 `generate`（`:420-430`）只在取 `pipe` 時持鎖，之後的 `update_control_image` 和 `img2img` 都在鎖外。
- booth live 模式下 `set_theme` 在主執行緒（`src/avb/booth/app.py:292`），`generate` 在 GenWorker 執行緒（`:167`），所以本機 `--generator streamdiffusion` 時，同一個 wrapper 可能同時被兩個執行緒操作。remote 模式下伺服器是單執行緒（`src/avb/gen/server.py:1-5`），沒有這個問題。

**F-16 相機擷取與 vision 串在同一個執行緒**
- `src/avb/booth/app.py:616-623`：`for fid, ts, rgb in self.source` 之後馬上 `self.vision.process(...)`。
- `src/avb/core/capture.py:205-213`：沒有設定 `CAP_PROP_BUFFERSIZE`，也沒有設定 `CAP_PROP_FOURCC`（MJPG）。
- PROGRESS 記錄 1080p 輸入時 vision 是 26–40 ms，接近或超過 33 ms 的幀間隔。如果驅動有緩衝，`read()` 可能拿到較舊的幀，而時間戳取的是讀取時間（`:233`），延遲因此被低估。很多 USB 相機在 1080p 下不設 MJPG 只能跑較低的 fps。⚠️ 尚未實測（依相機與平台而定）

### 2.4 記憶體配置

**F-17 `_conds` 歷史大小**
- `src/avb/booth/app.py:53` 設 `COND_HISTORY = 48`，`:340-342` 每幀存入一筆 `Conditioned`，內容包括生成解析度的影像、float32 遮罩和控制圖。
- 512×896 時一筆約 3.2 MB，48 筆約 150 MB。只有 V2 需要這麼長的歷史；Passthrough 和 SD1.5 回傳的就是當前 frame_id，或相似度過濾時的上一張。遮罩也可以存成 uint8，大小變成 1/4。⚠️ 尚未實測

**F-18 記憶體取樣**
- `src/avb/booth/app.py:556-558`：每 30 幀同時算 `rss_mb()` 和 `mem_mb()`。
- macOS 上 `_mac_footprint` 每次都重新定義 ctypes Structure、重新 `find_library`（`:89-98`）。頻率很低，影響很小。

### 2.5 模組分層

- `core/` 沒有 import `gen/` 或 `booth/`，`gen/` 也沒有 import `booth/`（grep 確認），**沒有違反硬性規則**。
- **F-19**：`src/avb/booth/compositor.py:32`：`from avb.gen.passthrough import grade`。正式的合成調色依賴「Mac 假生成器」模組，概念上放錯位置。`grade` 是純影像運算，適合放在 `core/`（例如 `core/color.py`），Passthrough 和 compositor 再一起引用。
- **F-20**：`src/avb/config.py:335-339`：booth 是否走 restyle 路徑，會看 `cfg.server.generator`。booth 設定和伺服器設定因此耦合：同一份 `config.toml` 被兩個程序共用時才會正確。
- **F-21**：`src/avb/config.py:91-130`：`GenConfig` 有 31 個欄位，混合了 SD1.5、V2、傳輸、相似度過濾和看門狗。`ServerConfig.trt`（`:187`）與 `gen.acceleration` 重疊（`src/avb/server_cli.py:67-68`）。grep 結果顯示所有欄位都有被使用，沒有完全沒用的設定，但分組不清楚。

### 2.6 死碼與重複實作

**F-22 `streamdiffusion_backend.py` 與 `streamdiffusion_v2.py` 的重疊**
- 兩者核心不同：一個是逐幀 img2img 加 ControlNet、LoRA 背景重建，另一個是 chunk 化的影片 v2v、KV cache sink。主體不適合合併，而且 D-35 明定保留 SD1.5 後端。
- 重疊的是工具層：
  - `cuda_available()`：`src/avb/gen/streamdiffusion_backend.py:103-108` 和 `src/avb/gen/streamdiffusion_v2.py:79-86` 內容相同。
  - 輸入驗證：`src/avb/gen/passthrough.py:75-76`、`src/avb/gen/streamdiffusion_backend.py:416-417`、`src/avb/gen/streamdiffusion_v2.py:219-220` 三處相同。
  - float→uint8：`src/avb/gen/streamdiffusion_backend.py:441-442` 和 `src/avb/gen/streamdiffusion_v2.py:96-100`。
  - `health()` 的共同欄位（ok、backend、theme_id、params_version、frames、last_latency_ms）在三個後端各寫一次。
- 其他重複：
  - `CONTROL_KINDS`：`src/avb/booth/conditioning.py:27`、`src/avb/gen/streamdiffusion_backend.py:46`，`src/avb/gen/factory.py:65` 又寫死一次 tuple。
  - latest-wins 背景 worker：`src/avb/booth/app.py:128-197`（GenWorker）和 `src/avb/booth/safety.py:119-173`（_Worker）幾乎是同一個模式。
  - 灰階縮圖：`src/avb/gen/similarity.py:33-35` 和 `src/avb/gen/streamdiffusion_v2.py:69-71`，只差尺寸。
- **F-23 死碼或沒接上的功能**
  - `seg_classes`：見 F-4。
  - Face Landmarker：`src/avb/core/vision.py:237-241, 291-293, 337-354` 會計算並指派 `face_landmarks_xy`，但下游沒有任何讀取者。SPEC 4.7 第 3 點的臉部低強度混合沒有實作。預設關閉，所以平常沒有成本。
  - depth 控制圖：`Conditioner` 支援 `depth`（`src/avb/booth/conditioning.py:295-298`），但 `BoothApp` 建 Conditioner 時沒有傳 `depth`（`src/avb/booth/app.py:233-244`）。如果主題寫 `controls = ["depth"]`，會被 `:297` 過濾掉，所以這條路徑在 app 裡實際上是死的。
  - `ThemeLibrary.poll()`（`src/avb/booth/theme.py:423`）只有測試在呼叫，app 沒有接上熱重載。
  - `src/avb/gen/streamdiffusion_v2.py:396`：`_prev_report` 用 `getattr` 預設值，沒有在 `__init__` 初始化（風格問題）。

### 2.7 錯誤處理與資源釋放

- **F-24** `src/avb/booth/app.py:717-727`（`close`）：逐一呼叫各物件的 `close()`，沒有個別 try。例如 output 的 `destroyWindow` 或 NDI 丟例外時，後面的 gen（GPU 記憶體、V2 執行緒）、vision、source（相機）、safety、gen_segmenter 都不會被關閉，log 檔也不會關。
- **F-25** `src/avb/booth/app.py:754-782`（`from_config`）：依序建立 safety（背景執行緒）、source（相機）、vision（MediaPipe）、generator，然後 `warmup()`、`open_output()`。任何一步失敗時，前面已建立的資源都不會被釋放。`__init__` 在 `:281` 開了 log 檔之後才呼叫 `set_theme`（`:284`），`set_theme` 失敗時檔案也會洩漏。
- **F-26** `src/avb/gen/streamdiffusion_v2.py:451-458`：`close()` 對 worker 呼叫 `join(timeout=5.0)`。如果 GPU 執行緒還卡在 `process_chunk`（第一次 compile 可能超過 5 秒），接著就會呼叫 `self._pipe.close()`，等於兩個執行緒同時操作 pipeline。
- **F-27** `src/avb/gen/server.py:75-79`：伺服器 attach 的 shm segment 會一直留在 `_shm` dict。client 因為尺寸變大重建 segment 時（`src/avb/gen/remote.py:102-109`），舊名稱的 mapping 不會被釋放，屬於輕微洩漏。
- **F-28** `src/avb/booth/app.py:174-176`：GenWorker 攔下所有例外是有意的設計（PROGRESS 有記錄原因），沒有問題。`src/avb/gen/streamdiffusion_v2.py:302-305` 也是同樣的設計。

---

## 3. 建議

| # | 優先 | 建議 | 對應發現 | 實測狀態 |
|---|---|---|---|---|
| R-1 | 【高】 | `_finish` 加結果快取：用 `(res.frame_id, id(res.image), theme params_version, 是否攔截)` 當 key，沒有新生成結果時直接重用上一次的合成輸出，跳過安全送件、生成圖分割、時間穩定和合成，只每幀重畫 UI 和 HUD。要注意：攔截的 hold 是以「次數」計算（`safety.py:229-236`），改成只對新幀計數後，`hold_frames` 的語意也要一起調整。 | F-1 | ⚠️ 尚未實測 |
| R-2 | 【高】 | `cutout.mask = "generated"` 時關掉 Vision 的相機分割（restyle 路徑只靠 pose 判斷有沒有人）。安全攔截時的遮罩改用最後一張生成圖遮罩，或直接整張顯示調色後的相機畫面。至少要改成依「目前主題」決定是否分割，而不是看所有主題；IDLE 狀態也可以跳過分割。 | F-2 | ⚠️ 尚未實測 |
| R-3 | 【高】 | `person_on_camera` 用 clean plate 時，快取「flip + 放大後」的背景（plate 物件沒變就重用），背景也不要做銳化。人像只對 bbox 加邊界的 ROI 在生成解析度裁切後再放大，alpha 也一樣。 | F-5 | ⚠️ 尚未實測 |
| R-4 | 【高】 | 確認並修正 `limit_cpu_threads(2)` 的適用範圍：只在 V2 同機 A/B（booth 和 V2 server 在同一台機器）時套用，或改成設定項（例如 `runtime.cpu_threads`，0 = 不限制）。改之前先在 Mac 和 NVIDIA 主機上各量一次 composite、output 階段。 | F-12 | ⚠️ 尚未實測 |
| R-5 | 【中】 | Vision 的遮罩留在推論尺寸，不要放大到全解析度。Conditioner 用「推論尺寸 → 生成座標」的縮放 affine 直接 warp。沒有分割時用一張快取的生成解析度全 1 遮罩，不要每幀配置全解析度的 `np.ones`。互動區乘法也改在推論尺寸做。 | F-3 | ⚠️ 尚未實測 |
| R-6 | 【中】 | 關掉 `output_category_mask`，移除 `classes` 的 copy 和 resize（或改成設定開關）。 | F-4 | ⚠️ 尚未實測 |
| R-7 | 【中】 | SD1.5 後端的 `load_theme` 熱更新和 `generate` 用同一把鎖序列化（或在 GenWorker 執行緒上排隊執行 load_theme），消除 wrapper 的競態。 | F-15 | 正確性問題，不是效能 |
| R-8 | 【中】 | `BoothApp.close()` 對每個物件個別 try/except 並記錄錯誤。`from_config` 用 `contextlib.ExitStack` 管理已建立的資源，失敗時反向釋放。V2 `close()` 在 join 逾時時不要關 pipeline（或改成等更久，並記錄警告）。 | F-24、F-25、F-26 | 非效能 |
| R-9 | 【中】 | V2 播放改成依時間節奏：記錄每個 chunk 的輸出時間和幀數，`generate()` 依「上次 chunk 間隔 ÷ 幀數」決定要不要 pop 下一幀，不要每次呼叫都 pop。 | F-14 | ⚠️ 尚未實測（體感要實機看） |
| R-10 | 【中】 | V2 `_LiveV2.process_chunk` 先把 uint8 搬上 GPU（pinned + `non_blocking`），再在 GPU 上做 float、正規化和 permute。`_step` 的 3 ms 輪詢改成 `Condition` 等待。 | F-10、F-13 | ⚠️ 尚未實測 |
| R-11 | 【中】 | WebcamSource 加上 `CAP_PROP_FOURCC = MJPG`（可設定）和 `CAP_PROP_BUFFERSIZE = 1`（後端支援時）。或者把 `cap.read()` 放到獨立的擷取執行緒，只保留最新一幀，vision 執行緒取最新的那張。 | F-16 | ⚠️ 尚未實測（依相機而定） |
| R-12 | 【中】 | `COND_HISTORY` 依生成器決定：V2 用 48，其他用 2–4。`Conditioned.mask` 存成 uint8，或只在需要時存。restyle 路徑下，被 V2 PTS 網格丟掉的幀不必存進 `_conds`，需要時可由 booth 端先用相同規則判斷（或由 V2 回報保留了哪些 id）。 | F-7、F-17 | ⚠️ 尚未實測 |
| R-13 | 【低】 | WindowOutput 先 letterbox（縮小）再轉色，或直接 `cvtColor(..., dst=畫布 ROI)`，畫布預先配置。Spout 直接傳 contiguous buffer，不要 `tobytes()`。 | F-8 | ⚠️ 尚未實測 |
| R-14 | 【低】 | UI 只在 `frame` 是唯讀快取（`compose_empty`）或 `last_frame` 時才複製，或者讓 compositor 每幀回傳新陣列，UI 直接原地畫。文字層快取改存「row span 範圍內的裁切」與 uint8 alpha。 | F-9 | ⚠️ 尚未實測 |
| R-15 | 【低】 | 合成器小修：full_frame 不 flip mask、不配置 `np.ones`；`bbox` 只算一次；疊加框的 alpha 與 1−alpha 在 `set_theme` 時預先算好；`blend_over` 遇到 float32 時用 `astype(copy=False)`。`temporal.py:142` 的 `cam.copy()` 拿掉。 | F-5、F-6 | ⚠️ 尚未實測 |
| R-16 | 【低】 | 把 `grade` 移到 `core/`（例如 `core/color.py`），compositor 和 passthrough 都從那裡 import。 | F-19 | 非效能 |
| R-17 | 【低】 | 新增 `gen/_util.py`，收納 `cuda_available`、`validate_image`、`to_uint8` 和共同的 health 欄位；`CONTROL_KINDS` 只定義一份（放 `gen/base.py`，booth 從那裡引用）；GenWorker 和 safety `_Worker` 抽成同一個 latest-wins worker。 | F-22 | 非效能 |
| R-18 | 【低】 | `GenConfig` 拆成 `[gen]`（共通）、`[gen.sd]`、`[gen.v2]` 子表；`server.trt` 併入 `gen.acceleration`。改設定格式要依 D-10 的嚴格 schema 處理舊 key（可以沿用 `_REMOVED_KEYS` 的機制）。 | F-21 | 非效能 |
| R-19 | 【低】 | `threads.py:29` 改成直接寫 `torch.set_num_interop_threads(1)`；`_mac_footprint` 的 Structure 和 libc 移到模組層級快取。 | F-12、F-18 | ⚠️ 尚未實測（影響很小） |

---

## 4. 哪些是可以不需要的

只列出「移除或停用就能省工」的項目。D-35 明定 **SD1.5 後端、Passthrough、Mac/CI 測試不刪**，D-27 規定**安全檢查 fail closed**，所以這兩類只能「停用或去重」，不能移除。

| 項目 | 位置 | 建議 | 理由 | 風險 |
|---|---|---|---|---|
| 分割類別圖（category mask） | `core/vision.py:126, 136, 321-322` | 移除 | 下游沒有讀取者 | 低；日後要多類別分割再加回來 |
| 相機端人像分割（restyle + `cutout.mask="generated"` 時） | `booth/app.py:764-779` | 停用 | 已有生成圖分割，相機遮罩只在攔截時用 | 中；攔截時的遮罩要換替代方案（R-2）。`cutout.mask="camera"` 時仍然需要 |
| IDLE 狀態的分割 | `core/vision.py:276-281` | 停用 | IDLE 只需要 pose 判斷有沒有人 | 中；從 IDLE 進 LIVE 的第一幀沒有平滑過的遮罩，MaskSmoother 要從頭累積（可能有一兩幀邊緣不穩） |
| 重複生成結果的後製（安全送件、生成圖分割、穩定、合成） | `booth/app.py:374-395` | 改用快取 | 同一張圖重算 | 中；安全 hold 的計數語意會改變，要同步調整 |
| 背景銳化（`person_on_camera`） | `booth/compositor.py:228` 經 `upscale.py:33-35` | 停用（背景改用純 resize） | 銳化是為了生成圖，對真實相機背景沒有必要，還會放大雜訊 | 低；背景觀感會略軟，需要人工看 |
| 全解析度遮罩、`np.ones` 遮罩 | `core/vision.py:312, 320, 325` | 移除（改成在推論尺寸或生成尺寸處理） | 只是中繼格式 | 低；`VisionResult.person_mask` 的契約是 (H, W) 全解析度，要同步改 SPEC 3 和測試 |
| 非 V2 生成器的 48 幀 `_conds` | `booth/app.py:53, 340-342` | 縮小 | 只有 V2 會回傳舊幀 | 低 |
| Face Landmarker 整條路徑 | `core/vision.py:143-162, 237-241, 291-293, 337-354` | 預設已關，可以保持關閉；長期沒有接 4.7 臉部混合的話可以移除 | 結果沒人用 | 低；SPEC 4.7 第 3 點與 identity_proxy 評估可能要用（`tools/` 的評估面板要另外確認）|
| `Conditioner` 的 depth 分支 | `booth/conditioning.py:205-208, 253-260, 295-298` | 保留介面，但 app 沒接上，等於死碼 | D-21 寫明「目前不接」 | 低；移除會讓 T-33 以後要重寫 |
| `ThemeLibrary.poll()` | `booth/theme.py:423-436` | 保留（開發用）或接上 app 的開發模式 | 執行期沒呼叫 | 無 |
| `TemporalStabilizer`、ControlNet 控制圖、相似度過濾 | `booth/temporal.py`、`booth/conditioning.py`、`gen/similarity.py` | V2 路徑已經停用；SD1.5 路徑仍需要，**不要移除** | D-34、D-35 | — |
| `limit_cpu_threads(2)` 全域套用 | `cli.py:63-65` | 依情境停用 | 可能拖慢 booth 的 OpenCV | 中；同機跑 V2 server 時 CPU 搶核心的問題會回來，所以要做成條件式 |
| 每 30 幀同時記 `rss_mb` 和 `mem_mb` | `booth/app.py:556-560` | 保留（D-30 要求），可以只在 log 或 soak 時開 | 成本很低 | 低 |
| 每幀 JSON log | `booth/app.py:571-572` | 保留；live 模式沒有 `--log` 時本來就不寫 | 成本很低 | 無 |

---

## 5. 尚未實測的結論清單

以下全部是靜態推論，需要在 Mac M4（Passthrough）和 NVIDIA 主機（V2 / SD1.5）上用 `make bench`，或在 `stages_ms` 加細分計時後驗證。

1. ⚠️ 尚未實測：V2 約 13–16 fps、相機 30 fps 時，約一半以上的 booth 幀在重算同一張生成圖；R-1 能省下 safety 送件、gen 分割、合成的大部分成本。
2. ⚠️ 尚未實測：預設設定下相機分割是多餘的；關掉之後 vision 執行緒的延遲（PROGRESS 記錄 26–40 ms、瓶頸在分割）會明顯下降。
3. ⚠️ 尚未實測：遮罩的全解析度往返（resize 到 1080p、astype 複製、warp 回去）每幀有數毫秒和 2–3 張 8 MB 配置。
4. ⚠️ 尚未實測：關掉 `output_category_mask` 能降低 MediaPipe 分割的耗時與記憶體。
5. ⚠️ 尚未實測：`person_on_camera` 的背景 flip、銳化、放大和整張人像放大，是 composite 階段的主要成本；快取背景加 ROI 放大後 composite 會明顯下降。
6. ⚠️ 尚未實測：`cv2.setNumThreads(2)` 會拖慢 booth 的全解析度 OpenCV 運算（compose、output、warp）。
7. ⚠️ 尚未實測：V2 的 CPU 端 float 轉換和 3 ms 輪詢佔用 GPU 執行緒時間和 GIL。
8. ⚠️ 尚未實測：V2 輸出依 booth 迴圈速率 pop，會造成「快播後停住」的節奏不均（體感問題，要實機看）。
9. ⚠️ 尚未實測：WebcamSource 沒設 MJPG 和緩衝大小，在部分相機上會降低 1080p fps 或增加延遲。
10. ⚠️ 尚未實測：WindowOutput 的全解析度轉色和每幀畫布配置、UI 每幀 `copy()`、Spout 的 `tobytes()`，合計約為每幀數毫秒等級。
11. ⚠️ 尚未實測：`_conds` 48 幀約 150 MB；UI 文字層快取最壞約 0.9 GB（實際取決於快取項數）。
12. ⚠️ 尚未實測：SD1.5 後端每幀的 numpy↔PIL↔float 轉換佔生成延遲的一部分（要看 Daydream wrapper 內部實作）。
13. ⚠️ 尚未實測：時間穩定的暫存陣列和多餘的 `cam.copy()` 影響很小（生成解析度，約 1–2 MB 一張）。
