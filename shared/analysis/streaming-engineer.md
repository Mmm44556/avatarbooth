# 即時影音串流分析：相機 → 生成伺服器 → 顯示（streaming-engineer）

- 範圍：只做靜態分析（讀碼、`git log`），沒有執行任何程式，也沒有 GPU 主機。
- 分析對象：HEAD `b544fec`（branch `feat/character-appearance`），聚焦現場路徑 `tools/run_booth.py` → `avb`（booth）+ `avb-server --generator streamdiffusionv2`（D-34/D-35），以 `config.nvidia.example.toml` 為現場設定。
- 數字規則：本文件所有延遲與幀率數字都標 **⚠️ 尚未實測**。唯一的 GPU 數字取自 `docs/PROGRESS.md:25`（人工在 NVIDIA 主機觀察到的「chunk 4 in → 4 out、260–290 ms/chunk、顯示 13–16 fps」）。本次無法驗證，所以也標 ⚠️。
- 角色定義提到的 `shared/config.yaml` 和 `shared/benchmark.md` 目前不存在（`shared/` 底下只有 `analysis/`）。所以解析度與幀率改以 `src/avb/config.py` 與 `config.nvidia.example.toml` 為準，推理時間改用上面那筆 PROGRESS 數字。
- 依呼叫者規則不修改程式、不寫 `src/streaming/`、不另寫 `shared/latency_budget.md`。延遲預算放在本文件第 2.8 節。

## 實際的傳輸架構（先講清楚現況）

```
[WebcamSource cv2.VideoCapture]          booth 程序（avb）
   └─ reader 執行緒：read() → Vision(MediaPipe pose + 分割) → Queue(maxsize=2, 滿了丟最舊)
        └─ 主執行緒：state → Conditioner(整張相機縮到 gen 解析度 672×384) → GenWorker.submit()（最新請求優先）
             │                                    └─ avb-gen 執行緒：RemoteGenerator.generate()
             │                                          ZeroMQ REQ ──tcp://127.0.0.1:5555──▶ REP（avb-server，單執行緒）
             │                                          影像走 shm（現場預設），header 是 JSON
             │                                                                └─ StreamDiffusionV2Generator.generate()：
             │                                                                   PTS 等間隔取樣 → _buf → avb-v2-gpu 執行緒跑 chunk
             │                                                                   → 回傳「最新 chunk 的下一張解碼幀」（每次呼叫 pop 一張）
             └─ worker.latest() → safety(背景) → 生成畫面人像分割 → Compositor → UI → WindowOutput(imshow + waitKeyEx(1))
```

- 這個專案**沒有用 WebRTC**。傳輸是同機的 ZeroMQ REQ/REP（Lazy Pirate），影像走 POSIX/Windows shared memory（`config.nvidia.example.toml:21` `transport = "shm"`）。
- 跨機器時影像走 raw 或 JPEG，放在 ZeroMQ multipart 裡。
- 控制訊息（theme、health、warmup）和影像共用同一條 REQ socket。

---

## 1. 能優化的地方（摘要清單）

1. **V2 輸出是「一個 chunk 的 4 張連發，然後停住」，畫面會一頓一頓（judder）**：booth 每個主迴圈 tick 從 V2 pop 一張，pop 的速度跟著相機（30 Hz）走，不跟 V2 的 chunk 節奏（約 14–16 fps ⚠️）走。
2. **相機驅動緩衝沒有控制**：沒設 `CAP_PROP_BUFFERSIZE`，也沒設 MJPG；vision 又跑在 read 的同一條執行緒。vision 一旦比相機慢，驅動佇列會累積舊幀，延遲可能悄悄多出 1–4 幀 ⚠️。
3. **一次短暫逾時就讓 V2 整條串流重建**：Lazy Pirate 失敗後重送 theme，V2 的 `load_theme` 會無條件 reset 加 re-prepare（KV cache 與 sink 全清）。
4. **換主題時會閃出真實相機畫面**：V2 `load_theme` 用的是 `keep_last=False`，新串流解出第一張之前，`generate()` 回傳的是相機輸入本身。
5. **chunk 例外時幀 id 永久錯位**：`process_chunk` 丟例外時，`_pending_ids` 沒有跟著移除，之後每個 chunk 的來源幀 id 都會對到前一個 chunk，遮罩和背景就對不上。
6. **V2 輸入緩衝上限 2×(cs+1)=10 幀**：GPU 一變慢，最多可累積約 600 ms 的舊輸入 ⚠️，之後還會先消化最舊的。
7. **REQ/REP 鎖步讓「送一張」和「拿一張」綁在一起**：V2 只收 16 fps，booth 卻每 tick 送一張（30 fps）。主迴圈又是 submit 之後馬上讀 `latest()`，拿到的是上一個 tick 的結果，固定多約 1 個 tick（約 33 ms ⚠️）。
8. **同一張生成圖每個 tick 都重做後處理**：生成畫面人像分割（MediaPipe）、合成、safety 取樣全都重跑，CPU 浪費在重複的幀上。
9. **相機端人像分割多半是多餘的**：`cutout.mask="generated"` 時，相機遮罩只在 `full_frame` 或 safety 擋下時才用得到，但 vision 每幀都會跑分割，並放大到相機解析度。
10. **CPU 端的格式轉換可以搬到 GPU**：uint8→float32→bf16 和輸出的 float→uint8 目前在 CPU 上做（`process_chunk`），可以改成上傳 uint8、在 GPU 上轉換。
11. **延遲量測口徑不完整**：`latency_ms` 從 `cap.read()` 回傳之後才開始算，重複顯示的同一張也每 tick 記一次。伺服器端的 chunk 等待與處理時間不會回傳給 booth。
12. **SPEC 的 ≤150 ms 目標和 V2 的 chunk 架構根本衝突**：粗估端到端約 0.5–0.8 s ⚠️（見 2.8）。需要人工決定是改目標，還是換更小的 chunk 或別的模型。
13. **傳輸方式本身不是瓶頸**：同機的 shm 加 ZeroMQ 已接近零拷貝。改用 WebRTC 對現場沒有好處，只在「Mac 開發機連雲端 GPU」時才值得考慮（見 3.4）。

---

## 2. 發現

### 2.1 傳輸協定與序列化

- **F1：協定是 ZeroMQ REQ/REP、multipart，header 用 JSON**
  - 位置：`src/avb/gen/protocol.py:1-15`、`src/avb/gen/protocol.py:35-36`。
  - REQ/REP 一次只能有一個請求在路上（D-16）。伺服器 `src/avb/gen/server.py:55-60` 單執行緒處理，收一則、處理一則、回一則。
  - 這種設計對「同步一次生一幀」的 SD1.5 很合理。但 V2 的 `generate()` 已經是非阻塞（只放入幀、回傳最新解碼，`src/avb/gen/streamdiffusion_v2.py:216-247`），所以 REQ/REP 這時只是把「上傳一幀」和「下載一幀」強行配對成同一個 RTT。
- **F2：shm 路徑已經接近零拷貝**
  - 請求：客戶端把影像寫進自己擁有的 segment（`src/avb/gen/remote.py:136-146`），伺服器讀取時 `.copy()` 一次（`src/avb/gen/server.py:83`）。
  - 回覆：伺服器寫進回覆 segment（`src/avb/gen/server.py:135`），客戶端 `.copy()` 一次（`src/avb/gen/remote.py:161`）。
  - 672×384×3 ≈ 774 KB，一次 memcpy 約在 0.1–0.5 ms 量級 ⚠️。這兩次 copy 是必要的：伺服器的 V2 會保留幀，客戶端下一次又會覆寫 segment。
- **F3：raw 與 JPEG 路徑**
  - raw 解碼時多一次 `.copy()`（`src/avb/gen/protocol.py:67`）。
  - JPEG 每次都要做 cvtColor 加 imencode/imdecode（`src/avb/gen/protocol.py:49-57`、`src/avb/gen/protocol.py:68-76`），雙向各一次，品質固定 90（`src/avb/config.py:97`）。
  - control map 一律用 raw（`src/avb/gen/remote.py:152-154`），V2 restyle 路徑沒有 control map，不影響。
- **F4：shm segment 快取不會釋放**
  - 伺服器以名稱快取 attach 過的 segment（`src/avb/gen/server.py:75-79`），只在 `close()` 時釋放。
  - booth 重啟或 shm 尺寸改變時（`src/avb/gen/remote.py:102-109`），舊 segment 雖然已被客戶端 unlink，伺服器仍持有對應的映射。每次 booth 重啟漏 2 個約 774 KB 的映射：量小，但長時間展場累積起來不乾淨。
- **F5：shm 請求有理論上的 torn read**
  - 情境：客戶端逾時重建 socket 後，立刻把下一幀寫進同一個 `_req_shm`（`src/avb/gen/remote.py:139`）。這時如果伺服器還在處理上一個請求、還沒讀到 shm（例如它正卡在 warmup），伺服器會讀到新幀，甚至讀到寫一半的幀，而且 header 的 frame_id 是舊的。
  - 回覆 segment 沒有這個問題，因為客戶端只在拿到自己的回覆後才讀。
  - 機率低，但會造成 frame_id 和內容不一致。

### 2.2 幀率控制與丟幀策略（各層）

| 層 | 機制 | 位置 |
|---|---|---|
| 相機驅動 | 沒設 `CAP_PROP_BUFFERSIZE`、沒設 FOURCC；只設寬、高、fps | `src/avb/core/capture.py:208-213` |
| reader → 主執行緒 | `Queue(maxsize=2)`，live 模式滿了丟最舊 | `src/avb/booth/app.py:631-637`、`src/avb/booth/app.py:643` |
| 主執行緒 → 生成 | `GenWorker` 單槽，最新請求覆蓋舊請求 | `src/avb/booth/app.py:145-150` |
| V2 輸入 | 依 PTS 以 min(`v2_fps`, 實測 GPU 速率) 等間隔取樣 | `src/avb/gen/streamdiffusion_v2.py:249-262` |
| V2 輸入緩衝 | 超過 2×(cs+1) 才丟最舊的 | `src/avb/gen/streamdiffusion_v2.py:231-235` |
| V2 輸出 | 新 chunk 到就清掉沒播完的；每次 `generate()` pop 一張 | `src/avb/gen/streamdiffusion_v2.py:367-371`、`src/avb/gen/streamdiffusion_v2.py:236-238` |
| 顯示 | 每個相機幀觸發一次 `imshow` + `waitKeyEx(1)`，沒有獨立的顯示時鐘 | `src/avb/booth/output.py:158-172` |

- **F6：vision 和 `cap.read()` 在同一條執行緒裡串行**
  - 位置：`src/avb/booth/app.py:618-623`。
  - Queue 的丟幀只保護主執行緒，保護不到相機驅動的緩衝。
  - vision 一旦慢於相機週期，就不會再呼叫 `read()` 去拿新幀，驅動佇列（MSMF/DirectShow/V4L2 常見 2–4 格 ⚠️）會被舊幀塞滿。之後每張讀到的都是「幾格之前」的畫面，延遲是穩態增加，不是偶發。
  - PROGRESS 記錄 Mac 上 vision 約 26 ms/幀（`docs/PROGRESS.md:395`，Passthrough 全分割，⚠️ 不代表 NVIDIA 主機）。這已接近 33 ms 的上限，而且現在 cutout 主題又把分割打開了（F17）。
- **F7：相機時間戳是在 `read()` 回傳後才取的**
  - 位置：`src/avb/core/capture.py:233`，`ReconnectingSource` 又用自己的時鐘重新打一次（`src/avb/core/capture.py:298`）。
  - 時間戳裡包含 USB 傳輸、驅動排隊和 BGR→RGB 轉換的抖動，而 V2 的等間隔取樣（F9）就是根據這個時間戳在判斷。
  - 驅動緩衝累積時，時間戳會顯示「很新」，實際內容卻是舊的，延遲因此量不到。
- **F8：現場預設相機設定**
  - 1280×720@30（`config.nvidia.example.toml:10-12`），dataclass 預設是 1920×1080@30（`src/avb/config.py:31-33`）。
  - 沒有強制 MJPG。Windows 上很多 USB 相機在 YUY2 下跑不到 720p30 或 1080p30（常降到 5–10 fps ⚠️）。這是整條鏈最上游的幀率上限，程式也不會偵測或回報。
- **F9：V2 的 PTS 等間隔取樣設計正確，但緩衝上限太鬆**
  - 取樣方式：rate = min(16, gpu_fps)，對應 `src/avb/gen/streamdiffusion_v2.py:251`。
  - 緩衝上限是 `2 * (chunk_size + 1)` = 10 幀（`src/avb/gen/streamdiffusion_v2.py:231`）。以 16 fps 取樣計算，最多可以排約 625 ms 的輸入 ⚠️。
  - `_step` 一律取最舊的 `need` 張（`src/avb/gen/streamdiffusion_v2.py:313`），所以 GPU 一旦落後，就會穩定地多處理 1 個 chunk 的舊輸入，等到 gpu_fps 的 EMA 降下來、取樣率跟著降，才會慢慢收斂。
- **F10：V2 輸出節奏是 pop 驅動，不是時間驅動**
  - 每次 `generate()` 只 pop 一張（`src/avb/gen/streamdiffusion_v2.py:236-238`），新 chunk 到了就清掉剩下的（`src/avb/gen/streamdiffusion_v2.py:368`）。
  - `generate()` 的呼叫頻率等於 GenWorker 的頻率，也就是主迴圈頻率（約 30 Hz，因為 V2 `generate()` 很快，shm RTT 很小 ⚠️）。
  - 結果：1 個 chunk 的 4 張在約 4×33 ms ≈ 133 ms 內播完，接著停在最後一張，直到下一個 chunk 到（chunk 週期約 260–290 ms ⚠️），所以會停約 130–160 ms ⚠️。
  - 平均「shown fps」看起來是 13–16，但時間分佈是「連發 4 張，然後凍結」，人眼看到的就是一頓一頓。
  - `_report` 只印平均值（`src/avb/gen/streamdiffusion_v2.py:400-404`），看不出這種分佈。
- **F11：GenWorker 先 submit 再讀 `latest()`，多一個 tick 延遲**
  - 位置：`src/avb/booth/app.py:353`、`src/avb/booth/app.py:364`。
  - worker 還沒處理這一 tick 的請求，主迴圈就先取結果了，所以顯示的永遠是「上一 tick 請求」的回覆，固定多約 1 個主迴圈週期（約 33 ms ⚠️）。
  - SD1.5 同步生成時，這是刻意的管線化設計。但 V2 遠端呼叫本身只是一次 shm RTT，這個 tick 是白白付出的。

### 2.3 佇列深度、背壓、抖動

- **F12：系統沒有端到端背壓**
  - 每一層各自「丟舊留新」，沒有任何一層會把「下游忙」往上游傳。
  - 對即時互動這是對的方向。真正的問題是：在相機驅動那一層，「丟舊」根本沒有發生（F6）。
- **F13：顯示沒有固定節拍**
  - `WindowOutput.write` 在每個相機幀到達時呼叫（`src/avb/booth/app.py:528`、`src/avb/booth/output.py:158-172`）。相機的抖動、vision 的抖動、GIL 爭用都會直接變成顯示抖動。
  - `imshow` 不跟 vsync 同步，LED 控制器通常還會再加 1–2 格處理延遲 ⚠️。
  - 相機斷線時改由 `_stall_tick` 每 0.5 s 補一張（`src/avb/booth/app.py:700-715`）。

### 2.4 端到端延遲與時間戳、幀 id 對齊

- **F14：幀 id 對齊的設計正確**
  - V2 回傳「這張解碼來自哪個相機幀」（`src/avb/gen/streamdiffusion_v2.py:245-247`、`src/avb/gen/streamdiffusion_v2.py:369-371`）。
  - booth 以 frame_id 查回當時的 `Conditioned`（`src/avb/booth/app.py:340-342`、`src/avb/booth/app.py:372`），遮罩和背景因此取自同一幀（D-26）。
- **F15：chunk 例外會讓 id 永久錯位（bug）**
  - `_step` 在送進 GPU 之前就把 ids `append` 到 `_pending_ids`（`src/avb/gen/streamdiffusion_v2.py:315`）。
  - `_decode` 遇到例外時直接 `return`，不 pop（`src/avb/gen/streamdiffusion_v2.py:343-346`）。
  - 之後每次成功解碼 `popleft()` 拿到的（`src/avb/gen/streamdiffusion_v2.py:365`）都是前一個 chunk 的 ids，錯位一直持續到下一次 reset（換主題、sink refresh 或 stall）。
  - 後果：`person_on_camera` 的遮罩和相機背景比生成畫面舊約 1 個 chunk（約 250 ms ⚠️），動作中的人邊緣會錯位。
  - `video is None`（暖機）時不 pop 是刻意設計，那是正確的。
- **F16：`COND_HISTORY = 48` 可能不夠**
  - 定義在 `src/avb/booth/app.py:53`，48 幀在 30 fps 下約 1.6 s。
  - sink refresh 或 stall 期間 `keep_last=True` 會讓畫面停在舊解碼（`src/avb/gen/streamdiffusion_v2.py:389`）。如果 V2 "single" 模式又有多個 chunk 的管線深度（註解在 `src/avb/gen/streamdiffusion_v2.py:145`），被持有的 `_last_id` 可能超過 48 幀。
  - 這時 `self._conds.get(res.frame_id, ctx)` 會悄悄退回「最新請求的」conditioning（`src/avb/booth/app.py:372`），遮罩和背景就和生成畫面不同幀，也沒有任何紀錄。
- **F17：延遲量測口徑不完整**
  - 起點：`t_capture` 是 `cap.read()` 回傳之後才取的 `self.clock()`（`src/avb/booth/app.py:621-623`），不含感光、USB 和驅動緩衝（D-29 已註明）。
  - 重複計算：同一張生成圖被重複顯示時，每個 tick 都會再算一次 `latency_ms`（`src/avb/booth/app.py:532-534`）。p50 量到的是「畫面內容的平均年齡」，不是「新幀第一次上屏的延遲」，兩種意義混在一起。
  - 伺服器端資料沒有回傳：伺服器回覆只有 `latency_ms`，在 V2 是 `generate()` 本身約 0 ms（`src/avb/gen/server.py:127-132`、`src/avb/gen/streamdiffusion_v2.py:242`）。chunk 等待和 chunk 處理時間只出現在伺服器的 console（`src/avb/gen/streamdiffusion_v2.py:392-406`），booth 的 log 拼不出各段時間。

### 2.5 斷線重連與穩定性

- **F18：Lazy Pirate 加 theme 重送會讓 V2 串流重建**
  - 任何一次逾時（`src/avb/gen/remote.py:82-87`）都會把 `_theme_dirty` 設成 true（`src/avb/gen/remote.py:96-100`），下一次 `generate()` 先重送 theme（`src/avb/gen/remote.py:123-124`）。
  - 伺服器的 V2 `load_theme` 無條件 reset 加 re-prepare（`src/avb/gen/streamdiffusion_v2.py:208-212`）。所以即使伺服器根本沒重啟，只是一次 500 ms 的尖峰，也會清掉 KV cache。之後要重新累積 `chunk_size+1` 幀、重跑暖機 chunk，畫面中斷約 0.5–1 s ⚠️。
- **F19：booth 啟動時白白多做兩次 re-prepare**
  - booth 啟動時 `BoothApp.__init__` → `set_theme` → `load_theme`（`src/avb/booth/app.py:284`），`from_config` 又呼叫 `generator.warmup()`（`src/avb/booth/app.py:781`）。
  - 透過遠端，這兩個呼叫都會讓已經暖好的 V2（`src/avb/server_cli.py:87` 在 bind 前就已暖機）再 reset 一次（`src/avb/gen/streamdiffusion_v2.py:417-421`）。只影響啟動，但屬於多餘的工作。
- **F20：換主題的畫面行為**
  - `load_theme` 用 `_reset_locked()`，也就是 `keep_last=False`（`src/avb/gen/streamdiffusion_v2.py:212`、`src/avb/gen/streamdiffusion_v2.py:200-201`）。
  - 在新串流第一張解碼出來之前，`generate()` 回傳的是相機輸入本身（`src/avb/gen/streamdiffusion_v2.py:240`），booth 會把它當生成圖合成。`person_on_camera` 主題下，觀眾會看到「真人」閃現約 prepare + chunk 填滿 + 處理 ≈ 0.6–1 s ⚠️。
  - SPEC 要求換主題「不黑屏、≤1 s」（`docs/SPEC.md:28`）。現況不黑屏，但會露出原始相機畫面，而 sink refresh 那條路已經改用 `keep_last=True`（`src/avb/gen/streamdiffusion_v2.py:389`）。
- **F21：sink refresh 會在「有人走進來」時凍結畫面**
  - 縮圖變化 > 25% 連續 3 個 chunk 就 re-prepare（`src/avb/gen/streamdiffusion_v2.py:376-390`）。這通常剛好發生在有人入鏡或大幅移動時，也就是最需要流暢的時刻。
  - 每次凍結約 prepare + 5 幀填滿（約 312 ms @16 fps）+ 處理（約 270 ms），合計 ≥ 0.6 s ⚠️。最多每 4 s 一次（`src/avb/config.py:127`）。
- **F22：逾時設定和範本註解已經不一致**
  - `gen.timeout_ms` 預設 500（`src/avb/config.py:98`），`config.nvidia.example.toml:24-25` 的註解卻建議 V2 用 `timeout_ms = 8000`、`watchdog_s = 30`。
  - 那個建議來自已經移除的「同步 chunk」版本（`docs/PROGRESS.md:42`）。現在 V2 `generate()` 不阻塞，500 ms 是對的。照註解設成 8 s，反而會讓伺服器當掉時要 8 s 才發現。
- **F23：主程序、伺服器、Supervisor 三層看門狗都在**
  - booth 層：`watchdog_s` 5 s（`src/avb/booth/app.py:354-359`）。
  - V2 層：stall 3 s（`src/avb/gen/streamdiffusion_v2.py:264-281`）。
  - Supervisor 層：1 s 一次健康檢查，15 s 無回應就重啟（`src/avb/gen/supervisor.py:130-148`）。
  - 健康檢查和 generate 共用一把鎖、同一條 socket（`src/avb/gen/remote.py:53`、`src/avb/gen/remote.py:73`）。IDLE 時每 2 s 探測一次，不會和 generate 互相拖慢；MAINTENANCE 時每 0.25 s 探測一次，可接受。

### 2.6 GPU 端的格式轉換

- **F24：輸入在 CPU 上轉成 float32 再上傳**
  - `process_chunk` 先在 CPU 上把 (T,H,W,3) uint8 轉成 float32 並做 div/sub，再 `.to(device, bfloat16)`（`src/avb/gen/streamdiffusion_v2.py:518-519`）。
  - 以 5×384×672×3 計算，CPU 上要處理約 15 MB float32，上傳的資料量是 uint8 的 4 倍，而且沒有 pinned memory 和 non_blocking ⚠️。
- **F25：輸出在 CPU 上做 clip 和 astype**
  - 輸出 `np.asarray(out)` 加 `_to_uint8_video`（`src/avb/gen/streamdiffusion_v2.py:96-100`、`src/avb/gen/streamdiffusion_v2.py:547-551`），如果上游回傳的是 float，就在 CPU 上做 clip 加 astype。
  - 上游 `decode_chunk` 實際回傳的型別無法從本 repo 確認 ⚠️。
- **F26：`np.stack` 和縮圖計算放在 GPU 執行緒裡**
  - `np.stack`（`src/avb/gen/streamdiffusion_v2.py:313`）和 `_thumb` 量很小，可以忽略。
  - 但 GPU 執行緒每一圈的 CPU 工作都會和 REP 執行緒搶 GIL；伺服器又被 `limit_cpu_threads(2)` 限制（`src/avb/server_cli.py:69-71`）。

### 2.7 booth 端的重複工作（和串流節拍相關）

- **F27：同一張生成圖每 tick 都完整重做 `_finish`**
  - 主迴圈每 tick 都會對 `worker.latest()` 跑一次完整的 `_finish`（`src/avb/booth/app.py:364-372`、`src/avb/booth/app.py:374-395`）。
  - V2 的實際新幀率約 14–16 fps ⚠️、主迴圈約 30 Hz，所以大約一半的 tick 是在重做同一張：
    - 生成畫面人像分割：MediaPipe，`src/avb/booth/app.py:405-413`。這裡的時間戳是假的，每次 +33（`src/avb/booth/app.py:407`），重複的幀也會被當成「新的一幀」餵給 VIDEO 模式的追蹤器。
    - 合成。
    - safety 的 `every_n` 計數：計數單位是呼叫次數，不是唯一幀數（`src/avb/booth/safety.py:213-226`），所以實際的檢查密度會隨重複率變動。
- **F28：相機端分割仍然全開**
  - 只要有 cutout 主題，就保留相機端分割（`src/avb/booth/app.py:763-779`），三個示範主題全是 `person_on_camera`。
  - 分割結果被放大回相機解析度（`src/avb/core/vision.py:311-320`），之後才由 Conditioner 再裁一次（`src/avb/booth/conditioning.py:285`）。
  - 但 `cutout.mask = "generated"`（`src/avb/config.py:83`）時，相機遮罩只在 `full_frame` 或 safety 擋下的路徑才會用到（`src/avb/booth/app.py:402-403`）。

### 2.8 端到端延遲預算（相機感光 → LED 上屏，現場設定 672×384、V2 single、chunk=4）

依角色規範，每一段都標明是「實測」還是「估計」。本次全部都**沒有實測**，推理那一段取自 PROGRESS 的人工觀察。

| # | 段落 | 估計值 | 來源／依據 | 狀態 |
|---|---|---|---|---|
| 1 | 感光、USB 傳輸、驅動解碼（MJPG） | 30–60 ms | 一般 UVC 相機經驗值 | ⚠️ 尚未實測（估計） |
| 2 | 驅動緩衝排隊（F6） | 0–100 ms（0–3 格） | vision 是否慢於 33 ms 而定 | ⚠️ 尚未實測（估計） |
| 3 | vision（pose + 分割，640 長邊） | 15–30 ms | Mac 26 ms（`docs/PROGRESS.md:395`），NVIDIA 主機 CPU 未量 | ⚠️ 尚未實測（估計） |
| 4 | reader→主執行緒 Queue 等待 | 0–33 ms | maxsize=2，最多 1 幀在排 | ⚠️ 尚未實測（估計） |
| 5 | Conditioner 縮放加 submit | 1–2 ms | Mac 0.7 ms（`docs/PROGRESS.md:395`） | ⚠️ 尚未實測（估計） |
| 6 | GenWorker 晚一 tick（F11） | 約 33 ms | 結構性 | ⚠️ 尚未實測（估計） |
| 7 | shm 加 ZeroMQ RTT（本機） | 0.5–2 ms | 774 KB memcpy ×2 加 loopback | ⚠️ 尚未實測（估計） |
| 8 | V2 PTS 取樣對齊等待 | 0–62 ms | 16 fps 網格 | ⚠️ 尚未實測（估計） |
| 9 | chunk 填滿等待（4 張 @62.5 ms） | 平均約 94 ms，最差約 190 ms | (cs−1)/2×interval | ⚠️ 尚未實測（估計） |
| 10 | 等 GPU 處理完上一個 chunk | 0–290 ms | 輸入速率約等於 GPU 速率時接近 0；落後時可達 1 chunk 以上（F9） | ⚠️ 尚未實測（估計） |
| 11 | **V2 process_chunk（推理加 TAEHV 解碼）** | **260–290 ms / chunk** | `docs/PROGRESS.md:25` 人工觀察（顯卡型號未記錄） | ⚠️ 尚未實測（本次無法驗證） |
| 12 | "single" 模式的額外 chunk 管線深度 | 0 或 +約 270 ms/層 | 上游行為不明（`src/avb/gen/streamdiffusion_v2.py:145` 註解） | ⚠️ 尚未實測（未知） |
| 13 | 輸出 pop 時機（連發後停住，F10） | 0–100 ms（chunk 內第 j 張晚 j×33 ms） | 結構性 | ⚠️ 尚未實測（估計） |
| 14 | 生成畫面分割、合成、UI（主執行緒） | 10–25 ms | Mac 合成 2.4 ms，加一次 MediaPipe 分割 | ⚠️ 尚未實測（估計） |
| 15 | `imshow`（cvtColor、letterbox）加視窗合成 | 5–20 ms | 無 vsync 控制 | ⚠️ 尚未實測（估計） |
| 16 | 顯示器或 LED 控制器處理加掃描 | 16–50 ms | 依硬體 | ⚠️ 尚未實測（估計） |
| | **合計（典型）** | **約 550–800 ms** | | ⚠️ 尚未實測 |
| | **合計（GPU 落後或驅動積幀的最差情況）** | **>1 s** | | ⚠️ 尚未實測 |
| | SPEC 目標 | ≤150 ms（`docs/SPEC.md:27`） | | 目標值 |

- 結論：第 9、11 兩段（V2 的 chunk 本質）加起來就超過 350 ms ⚠️，**無論傳輸層怎麼調都不可能達到 150 ms**。
- 傳輸與 booth 這一側（第 1–8、13–16 段）能省下的約 100–250 ms ⚠️，值得做，但改變不了結論。
- 參考：fal.ai 的範例在 H100 上跑 512×512 @16 fps，也是 chunk 架構，沒有宣稱 150 ms 等級的延遲。

---

## 3. 建議

### 3.1 幀率、節拍、丟幀

- **R1【高】相機改成「專用抓幀執行緒，只保留最新一幀」**
  - 做法：一條執行緒不停 `grab()`/`read()`，只保留最新的一幀；vision 從那裡取。打開相機時設 `CAP_PROP_FOURCC=MJPG` 和 `CAP_PROP_BUFFERSIZE=1`（驅動不支援時記進 `unsupported`）；時間戳在 grab 回傳時就取。
  - 對應：F6、F7、F8。預期每幀省 0–100 ms，並消除 YUY2 頻寬造成的低幀率。⚠️ 尚未實測。
  - 驗收（[HUMAN]）：用「拍螢幕上的碼錶」比較改前和改後。
- **R2【高】V2 輸出改成時間驅動播放，取代每次呼叫 pop 一張**
  - 做法：chunk 解碼完時記錄 `t_out`，第 j 張在 `t_out + j × (chunk_ms / len)` 之後才可以 pop。也可以照來源 PTS 的間隔來排，這樣 4 張會平均攤在整個 chunk 週期裡。
  - 對應：F10。取捨：chunk 後段的幀平均晚約 (N−1)/2 × interval ≈ 100 ms ⚠️，換來的是去掉連發後停住的 judder。
  - 建議做成設定開關，在 A/B 中看哪個體感比較好。⚠️ 尚未實測。
- **R3【中】V2 輸入緩衝上限降到 `need`**
  - 做法：GPU 落後時，丟掉整段最舊的 chunk，保留「最新的連續 `need` 張」，不要排到 10 張。
  - 對應：F9。可以壓掉最多約 600 ms 的積壓 ⚠️。
  - 風險：輸入時間不連續可能加重殘影（D-34 的觀察），需要和現行做法 A/B 比較。⚠️ 尚未實測。
- **R4【中】讓 booth 對非阻塞的生成器少等那一個 tick**
  - 做法：生成器宣告自己是 `nonblocking`（V2 本機，或遠端加上伺服器回報的能力），主迴圈 submit 之後最多等 2–5 ms 拿這一 tick 的結果，或直接同步呼叫。
  - 對應：F11。約省 33 ms ⚠️ 尚未實測。
- **R5【中】只有「新生成幀」才重做後處理**
  - 做法：`res` 的身分（frame_id 加序號）沒變時，沿用上一張合成結果，只重畫 UI 疊加層；生成畫面分割和 safety 也只對唯一幀做。生成畫面分割的時間戳改用 V2 的來源 PTS。
  - 對應：F27。主執行緒 CPU 約省一半的分割和合成時間 ⚠️ 尚未實測，也讓 safety 的 `every_n` 回到「每 N 張唯一幀」的意義。
- **R6【低】顯示改用固定節拍**
  - 做法：顯示獨立成一條以 `display.fps` 為節拍的執行緒（或交給 Spout/TouchDesigner 做 vsync），和相機到達時間脫鉤。
  - 對應：F13。主要改善的是抖動，不是平均延遲。⚠️ 尚未實測。

### 3.2 對齊與正確性

- **R7【高】修正 chunk 例外造成的 id 錯位**
  - 做法：`_decode` 進入例外分支時，也要 `popleft` 這個 chunk 的 ids（或改成把 ids 和 chunk 一起傳進 `_decode`，由 `_decode` 自己決定何時 pop）。
  - 對應：F15。這是邏輯 bug，不需要實測也能確認。修正後的效果（遮罩不再錯位）在實機上 ⚠️ 尚未實測。
- **R8【中】conditioning 找不到時要記錄，而不是悄悄退回**
  - 做法：`_conds` 找不到 `res.frame_id` 時，log 一個 `cond_miss` 計數；`COND_HISTORY` 改由「V2 最大延遲 × 相機 fps」推算，或直接放大到 96。
  - 對應：F16。⚠️ 尚未實測（不清楚實際多常發生）。
- **R9【中】把伺服器端的時間資料帶回 booth**
  - 做法：伺服器回覆加上 `src_frame_id`、`src_ts_ms`、`chunk_ms`、`in_buf`、`out_age_ms`。booth 改成只在「新幀第一次上屏」時記 `latency_ms`，另外記 `content_age_ms`。
  - 對應：F17。讓 `make bench` 和 log 能拆出第 2.8 節的每一段。⚠️ 尚未實測。

### 3.3 重連與換主題

- **R10【高】theme 重送要有冪等判斷**
  - 做法：在 health 和每個回覆裡帶上伺服器的 `boot_id`（啟動時產生的亂數），客戶端只在 `boot_id` 改變時才重送 theme。或者讓 V2 的 `load_theme` 在 `theme_id` 和 `params_version` 都沒變時直接 no-op。
  - 對應：F18、F19。避免一次 500 ms 的尖峰就重建 V2 串流（約 0.5–1 s 的中斷 ⚠️ 尚未實測）。
- **R11【高】換主題時保留最後一張**
  - 做法：V2 換主題改用 `keep_last=True`，而且 `last is None` 時不要回傳相機輸入，改回傳上一張或標記 `skipped=True`，讓 booth 沿用 `last_frame`。
  - 對應：F20。避免 `person_on_camera` 主題在換主題時閃出真人。⚠️ 尚未實測。
- **R12【中】sink refresh 要有觀測數據**
  - 做法：記錄 sink refresh 的觸發原因和頻率；考慮「入鏡事件後延遲刷新」，或改用不中斷畫面的雙管線預熱（VRAM 夠才行）。
  - 對應：F21。⚠️ 尚未實測。
- **R13【低】修正範本裡已經過時的註解**
  - 做法：拿掉 `config.nvidia.example.toml:24-25` 裡的 `timeout_ms = 8000` 和 `watchdog_s = 30`，或註明只適用於 SD1.5 的大 chunk。
  - 對應：F22。這不需要實測。
- **R14【低】shm 細節**
  - 做法：伺服器的 segment 快取超過 2 個時，釋放最舊的（F4）。客戶端逾時重建後換一組新的 `_req_shm`，或在 header 帶序號，伺服器讀完後比對（F5）。
  - 風險很低。

### 3.4 傳輸方式：要不要換（WebRTC 或其他）

- **R15【低】現場維持 ZeroMQ 加 shm，不換 WebRTC**
  - 理由一：現場是同一台主機（`tools/run_booth.py:50` 固定用 `tcp://127.0.0.1`），shm 已經接近零拷貝（F2），傳輸那一段估計 <2 ms ⚠️。
  - 理由二：WebRTC 會多出 H.264/VP8 編解碼（就算用 NVENC/NVDEC，每邊也各要數 ms）、jitter buffer（通常 20–100 ms）、ICE/DTLS 建連，還有 aiortc 的 Python 事件迴圈開銷，而且畫質有損，對展場沒有任何好處。
  - 理由三：瓶頸在 V2 的 chunk（第 2.8 節），換傳輸層不會改變結論。
  - 所以現場**不需要 STUN/TURN**。
- **R16【中】只在「Mac 開發機連雲端或遠端 GPU」時考慮換**
  - 現況的問題：REQ/REP 在 WAN 上每 RTT 只能處理 1 幀（例如 RTT 50 ms 時上限是 20 fps，而且是同步阻塞），JPEG 走 TCP 還有 head-of-line blocking。
  - 選項 A（最小改動）：改用 DEALER/ROUTER，讓上行和下行分開：上行用 PUSH 送幀並設 `ZMQ_CONFLATE` 或很小的 HWM，下行用 SUB 收最新解碼並設 `CONFLATE`。控制訊息另開一條 REQ。這同時解掉 F1 和 F11 的鎖步問題，現場也可以用。⚠️ 尚未實測。
  - 選項 B：參考 fal.ai WMA 的做法，用 aiortc 傳 video track（雙向），控制走 DataChannel（可靠、有序，用來傳 prompt 和 status）。
    - NAT：同網段只需要 host candidate；跨網路需要 STUN（例如自架 coturn）；對稱式 NAT 或企業防火牆需要 TURN（coturn，走 TLS/443）。
    - TURN 帳密只能從環境變數讀（例如 `AVB_TURN_URL`、`AVB_TURN_USER`、`AVB_TURN_CRED`），不能寫進程式或設定檔。
    - 只在確定需要瀏覽器端或跨網路展示時才值得做。⚠️ 尚未實測。

### 3.5 GPU 端

- **R17【中】輸入改在 GPU 上轉換**
  - 做法：`process_chunk` 改成 `torch.from_numpy(frames).pin_memory().to(device, non_blocking=True)`，上傳 uint8 之後再在 GPU 上轉 bf16 並正規化；輸出盡量在 GPU 上轉成 uint8 再下載。
  - 對應：F24、F25。上傳量減為 1/4，也減少 CPU 工作。數 ms 等級，⚠️ 尚未實測。
- **R18【中】處理端到端延遲的根本問題（需要人工決策）**
  - 需要決定以下其中一項：
    - V2 用 `num_frame_per_block=1` 的最小 chunk，或試 `single-wo` 模式（看管線深度是否較淺）。
    - 解析度降到 480×（依比例），換取 chunk 時間。
    - SPEC 對 V2 路徑另外訂延遲目標（例如 ≤ 500 ms）。
  - 這是在 PROGRESS 裡請人工拍板的事項。⚠️ 尚未實測。

---

## 4. 哪些是可以不需要的（可移除或停用以提升效能）

| 項目 | 位置 | 理由 | 風險 |
|---|---|---|---|
| 相機端人像分割（`cutout.mask="generated"` 時） | `src/avb/booth/app.py:763-779`、`src/avb/core/vision.py:311-320` | 相機遮罩只用在 `full_frame` 和 safety 擋下的情況（`src/avb/booth/app.py:402-403`），平常會被生成畫面的分割取代。在 Mac 上分割是 vision 的主要成本（`docs/PROGRESS.md:395`） | safety 擋下時要退回全畫面遮罩，或退回「上一張生成畫面的遮罩」；`person_on_plate` 主題仍然需要。⚠️ 省多少尚未實測 |
| 重複幀的生成畫面分割、合成、safety 取樣 | `src/avb/booth/app.py:364-413` | 同一張生成圖每 tick 都重做（F27） | 幾乎沒有風險；UI 疊加層仍然每 tick 重畫 |
| 遠端 V2 的 booth 端 `generator.warmup()` | `src/avb/booth/app.py:781` | 伺服器在 bind 之前就已暖機（`src/avb/server_cli.py:87`）。booth 再呼叫一次只會觸發 V2 reset（F19） | SD1.5 遠端時也一樣多餘；本機生成器仍然需要暖機 |
| 「逾時就重送 theme」的無條件版本 | `src/avb/gen/remote.py:96-100`、`src/avb/gen/remote.py:123-124` | 改成看 `boot_id`（R10）就不需要 | 必須確保伺服器真的重啟時一定重送 |
| booth 往伺服器送 V2 用不到的幀 | `src/avb/booth/app.py:353` | V2 只收約 16 fps，booth 卻每 tick 送一張。shm 本機成本很低，但跨機器 JPEG 時是一半的頻寬浪費 | 在 REQ/REP 架構下，拿輸出也必須靠呼叫；要配合 R16-A 才能真正拿掉 |
| JPEG 與 raw transport（現場） | `src/avb/config.py:96`、`src/avb/gen/protocol.py:49-77` | 現場用 shm。raw 和 JPEG 只是開發和跨機器時的退路，不必移除，但現場設定應固定用 shm | 不能移除程式碼，因為 Mac 開發和 CI 用得到 |
| `config.nvidia.example.toml` 的 `timeout_ms = 8000` 註解 | `config.nvidia.example.toml:24` | 這是同步 chunk 版本留下的（F22），照做會讓失效偵測變慢 | 沒有風險 |
| V2 每 5 秒的 console 報告 | `src/avb/gen/streamdiffusion_v2.py:296-299` | 成本可以忽略，建議**保留**，它是現場唯一的 chunk 觀測點 | 不建議移除 |
| TemporalStabilizer、DIS、ControlNet 圖 | `src/avb/booth/app.py:245`、`src/avb/booth/app.py:236` | restyle 路徑已經停用，不需要再動 | 不適用 |

---

## 5. 尚未實測的結論清單

以下每一項都是靜態推論或估計，必須在 NVIDIA 主機（[CUDA]）或用實機相機和螢幕（[HUMAN]）驗證。

1. ⚠️ 尚未實測：V2 chunk 處理 260–290 ms/chunk、顯示 13–16 fps。這是 PROGRESS 的人工觀察，沒有記錄顯卡型號和解析度。
2. ⚠️ 尚未實測：端到端延遲典型值約 550–800 ms，最差 >1 s（第 2.8 節各段都是估計）。
3. ⚠️ 尚未實測：V2 輸出是「4 張約 133 ms 內播完、停約 130–160 ms」的 judder 模式（F10，由程式結構推論）。
4. ⚠️ 尚未實測：相機驅動緩衝積幀造成 0–100 ms 的延遲（F6），取決於 NVIDIA 主機上 vision 的實際耗時。
5. ⚠️ 尚未實測：沒有設 MJPG 時，Windows USB 相機在 720p/1080p 下實際能拿到的 fps（F8）。
6. ⚠️ 尚未實測：GenWorker 晚一 tick 約 33 ms（F11）。
7. ⚠️ 尚未實測：本機 shm 加 ZeroMQ RTT <2 ms（F2）。
8. ⚠️ 尚未實測：GPU 落後時 V2 輸入積壓最多約 600 ms（F9）。
9. ⚠️ 尚未實測：一次逾時觸發 theme 重送，導致 V2 中斷 0.5–1 s（F18）。
10. ⚠️ 尚未實測：換主題時真人閃現 0.6–1 s（F20）。
11. ⚠️ 尚未實測：sink refresh 每次凍結 ≥0.6 s，以及它在「有人入鏡」時的觸發頻率（F21）。
12. ⚠️ 尚未實測：去掉重複幀後處理（R5）和相機端分割（第 4 節）能省下的 CPU 時間與 fps。
13. ⚠️ 尚未實測：uint8 上傳加 GPU 轉換（R17）能省下的時間。
14. ⚠️ 尚未實測：時間驅動播放（R2）和縮小輸入緩衝（R3）對殘影和延遲的實際影響，需要 A/B。
15. ⚠️ 尚未實測：V2 "single" 模式是否還有額外的 chunk 管線深度（第 2.8 節第 12 列）。
16. ⚠️ 尚未實測：COND_HISTORY=48 是否在 sink refresh 或 stall 時不夠用（F16）。
17. ⚠️ 尚未實測：WebRTC（aiortc）在 WAN 開發場景是否優於 pipelined ZeroMQ（R16）。現場不建議換，這個判斷是基於架構推論，不是量測。

不需要實測就能確認的程式邏輯問題：F15（chunk 例外造成 id 錯位）、F22（範本註解過時）、F19（啟動時多餘的 re-prepare）、F27（重複幀重做後處理）。
