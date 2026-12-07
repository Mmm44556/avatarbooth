# GPU 效能與擴展：靜態分析（StreamDiffusionV2 路徑）

- 分析日期：2026-12-07；分支 `feat/character-appearance`（HEAD `b544fec`）
- 方法：**只做靜態閱讀**（Read／grep／git log），沒有執行任何程式，也沒有 GPU 主機。
- 本文中的所有 FPS、延遲、毫秒數、百分比，凡不是引用 repo 內既有紀錄的，一律是推算，標「⚠️ 尚未實測」。
- 唯一在 repo 內找到的 V2 實機數字：`docs/PROGRESS.md:25`（人工回報，「上一輪」）寫 chunk 4 in → 4 out、260–290 ms/chunk、顯示 13–16 fps。**這筆沒有記錄 GPU 型號、解析度、步數與量測時長**，不符合基準紀錄要求，只能當參考，不能當基準。
- 上游 `streamdiffusionv2` 套件不在這台機器上。涉及上游行為的地方都標「依上游文件／推測」。

SLO（`docs/SPEC.md:22-30`）：生成 ≥ 20 fps（目標 30）、相機到畫面 ≤ 150 ms、輸出 ≥ 30 fps、換主題 ≤ 1 s。

---

## 1. 能優化的地方（摘要清單）

1. **延遲 SLO 在結構上就達不到**：V2 以 chunk（4 幀）為單位，要湊滿一個 chunk 才能開始算。光等幀（16 fps 取樣下約 190–250 ms）就超過 150 ms，再加上 chunk 運算時間，延遲至少約 0.45 s（⚠️ 尚未實測）。這要在產品層面決定，不是調參數能解決的。
2. **輸出節奏是「爆發後停住」**：一個 chunk 解出 4 幀，booth 以約 30 次/秒逐張取出，約 133 ms 播完，接著停在最後一張，直到下個 chunk 出來（約 140 ms）。平均 fps 看起來還可以，但畫面會一頓一頓。
3. **TTFF（新訪客入場到第一張生成畫面）偏長**：IDLE 期間 V2 完全不跑，入場後要經過「0.5 s 狀態機 → 湊 5 幀 → 首 chunk → single 模式可能先回 None → 場景和 sink 不同，再 re-prepare 一次」。
4. **sink refresh 會丟掉整個剛解出的 chunk**，再加上一次 prepare，GPU 時間直接浪費。
5. **CPU↔GPU 拷貝與同步點全部串行**：在 CPU 上把 uint8 轉成 float32，從 pageable 記憶體同步上傳（資料量是 uint8 的 4 倍）；解碼結果回到 CPU 後才轉成 uint8。完全沒有 pinned memory、non_blocking 或 stream 重疊。
6. **GPU 閒置**：輸入取樣速率被回授鎖在「實測 GPU 速率」，buffer 沒有任何餘裕；GPU 執行緒用 3 ms 輪詢等待。
7. **暖機不足**：`warmup()` 只跑到第一個 chunk 出來。穩態 chunk（4 幀）的形狀從沒暖機過，跑完還會重設串流。
8. **booth 重複做同一張圖的 CPU 工作**：沒有新生成結果時，主迴圈每幀仍重跑生成畫面分割、合成與安全檢查。
9. **多卡 pipeline 平行目前完全不支援**：程式碼與設定驗證都只接受 `single`／`single-wo`。
10. **bench 量不到 V2**：generation sweep 只接 SD1.5；V2 的 `generate()` 不會阻塞，量到的「生成延遲」沒有意義。既沒有 TTFF、GPU 使用率、V2 顯存，也沒有多次取中位數。
11. **相機讀取與 MediaPipe 在同一條執行緒**：沒有限制驅動 buffer，時間戳是在讀取時打的，不是擷取時。這會讓 V2 的 PTS 取樣網格失準，同時增加延遲。

---

## 2. 發現

### 2.1 V2 後端本身（`src/avb/gen/streamdiffusion_v2.py`）

**F1. chunk 化使延遲有一個結構性下限**
- `_need()` 第一個 chunk 要 `chunk_size + 1` 幀，之後每個 chunk 要 `chunk_size` 幀：`src/avb/gen/streamdiffusion_v2.py:182-183`。
- 只有湊滿才送進 GPU：`src/avb/gen/streamdiffusion_v2.py:312-319`。
- 取樣速率 = min(`v2_fps`=16, 實測 GPU 速率)：`src/avb/gen/streamdiffusion_v2.py:251`。預設值在 `src/avb/config.py:122`。
- 依上游文件（D-34，`docs/DECISIONS.md:283`）：chunk = `4 * num_frame_per_block`。推測這是 Wan VAE 在時間軸上 4× 壓縮造成的，所以低於 4 幀做不到。
- 推算：chunk 中第一幀要等其餘 3 幀，約 3/14.5 s ≈ 207 ms；加上 chunk 運算 260–290 ms（PROGRESS 數字）和顯示，相機到畫面的延遲 ≥ 約 0.5 s。如果 single 模式會落後幾個 chunk（程式註解 `src/avb/gen/streamdiffusion_v2.py:145`「"single" mode lags a few chunks」），還要再加 n × chunk_ms。⚠️ 尚未實測。

**F2. 輸出沒有節奏控制：爆發後停住**
- 每次 `generate()` 從 `_out` 取一張：`src/avb/gen/streamdiffusion_v2.py:236-238`。呼叫頻率等於 booth 主迴圈（約 30 Hz）。
- 新 chunk 一到就清掉沒播完的幀：`src/avb/gen/streamdiffusion_v2.py:367-371`。
- 推算：4 幀約 133 ms 播完，接著約 140 ms 顯示同一張。人眼看到的是「快轉加卡住」，`shown` 平均 fps 也會被高估。⚠️ 尚未實測。

**F3. sink refresh 丟棄剛算好的 chunk，而且容易被每位新訪客觸發**
- `_decode` 在寫入輸出之前先檢查 sink，一觸發 refresh 就 `return`，這個 chunk 的 GPU 結果全部作廢：`src/avb/gen/streamdiffusion_v2.py:358-359`。
- 觸發條件：縮圖有超過 25% 的像素改變，連續 3 個 chunk，且距上次 prepare 超過 4 s：`src/avb/gen/streamdiffusion_v2.py:384-389`。
- sink 縮圖是 prepare 後第一個 chunk 的最後一幀：`src/avb/gen/streamdiffusion_v2.py:378-379`。如果 IDLE 時串流沒重設，上一位訪客的 sink 會一直留著。新訪客入場後，大約 3 個 chunk（約 0.8 s）就會 re-prepare 一次，此時距上次 prepare 通常早已超過 4 s。re-prepare 本身的耗時（上游 `prepare()`）不明（推測涉及 text encoder 與 KV cache 重建）。
- refresh 時 `_reset_locked` 會把 `_buf` 清空：`src/avb/gen/streamdiffusion_v2.py:196`。已經收集的輸入幀也一起丟掉。

**F4. CPU 前處理與上傳：沒有 pinned memory，在 CPU 上做 float32 轉換**
- `torch.from_numpy(frames).to(float32).div_().sub_()` 在 CPU 上做，接著 `.to(device, bfloat16)` 從 pageable 記憶體同步上傳：`src/avb/gen/streamdiffusion_v2.py:518-519`。
- 上傳的是 float32，資料量是 uint8 的 4 倍。例如 672×384×3×5 幀：uint8 約 3.9 MB，float32 約 15.5 MB。
- server 程序有 `torch.set_num_threads(2)`（`src/avb/core/threads.py:28`，在 `src/avb/server_cli.py:71` 呼叫），所以這些 CPU 運算只能用 2 個執行緒。
- 推算每個 chunk 多花幾 ms，相對於約 275 ms/chunk 占比不大。⚠️ 尚未實測。

**F5. 解碼輸出的回傳與轉換在 CPU 上做**
- `self.inner.decode_chunk(denoised)` 之後接著 `np.asarray(out)`、`_to_uint8_video`：`src/avb/gen/streamdiffusion_v2.py:547-551`。外層又做一次 `_to_uint8_video(np.asarray(decoded))`：`src/avb/gen/streamdiffusion_v2.py:342`，已經是 uint8 時這次是 no-op。
- 推測：上游 `decode_chunk` 回傳 CPU 上的 float 陣列（如果回傳 CUDA tensor，`np.asarray` 會失敗）。也就是說，float 在上游就搬回 CPU（隱含一次 device sync），再由我們在 CPU 上 clip、×255、astype。依上游推測。

**F6. 每個 chunk 完全串行，沒有任何重疊**
- GPU 執行緒依序做「上傳 → encode → denoise → decode → 搬回 CPU → CPU 後處理 → `_thumb`」：`src/avb/gen/streamdiffusion_v2.py:337-349`。
- 期間 GPU 在 CPU 前後處理時閒置；下一個 chunk 的上傳也不能和本 chunk 的 denoise 重疊。

**F7. 輸入取樣回授沒留餘裕，GPU 執行緒用輪詢等待**
- `_gpu_fps` 用 `len(chunk)/dt` 做 EMA，其中 `dt` 只算 GPU 運算時間：`src/avb/gen/streamdiffusion_v2.py:356-357`。取樣網格因此被鎖在「剛好等於吞吐量」。buffer 填滿的時間約等於運算時間，任何抖動（相機掉幀、主迴圈慢）都會讓 GPU 空等。
- 沒有幀時 `self._stop.wait(0.003)` 輪詢：`src/avb/gen/streamdiffusion_v2.py:332-334`。平均多約 1.5 ms 延遲，也有喚醒成本。

**F8. 暖機只到第一個 chunk 出來，跑完還重設**
- 迴圈條件是 `not self.stats["chunks_out"]`，一有輸出就停：`src/avb/gen/streamdiffusion_v2.py:411`。
- 暖機的 chunk 是 5 幀的第一個 chunk 形狀；穩態的 4 幀 chunk 與「非 `_first`」分支（`src/avb/gen/streamdiffusion_v2.py:520-526`）都沒有被暖機。推測：如果上游有 `torch.compile`／cuDNN autotune／lazy allocation，第一個穩態 chunk 會在開放後才付出冷啟動成本。
- 暖機最後 `_reset_locked()` 並排 re-prepare：`src/avb/gen/streamdiffusion_v2.py:417-421`。第一位訪客會再經歷一次「prepare 後首 chunk」路徑。

**F9. chunk 失敗時 `_pending_ids` 會錯位（影響遮罩對齊與延遲量測）**
- `_step` 先 `self._pending_ids.append(...)`（`src/avb/gen/streamdiffusion_v2.py:315`），但 `_decode` 在例外時直接 `return`，沒有 pop：`src/avb/gen/streamdiffusion_v2.py:343-346`。
- 之後每個輸出都 `popleft()` 到比實際更舊的 id（`src/avb/gen/streamdiffusion_v2.py:365`）。booth 會拿到較舊相機幀的遮罩與背景（`src/avb/booth/app.py:372`），bench 的 `latency_ms`（`src/avb/booth/app.py:532-534`）也會被系統性高估，直到下一次 reset。

**F10. V2 沒有 OOM 降級**
- `DegradingGenerator` 只包 `streamdiffusion`（SD1.5）：`src/avb/gen/factory.py:19-22`。V2 的 OOM 只會累加 `chunk_errors`（`src/avb/gen/streamdiffusion_v2.py:343-346`），再由 stall 觸發 reset 與 re-prepare（`src/avb/gen/streamdiffusion_v2.py:270-281`）。結果是每 3 s 重來一次的無窮迴圈，不會改用較低解析度。
- 預設 `GenConfig` 是 512×896（`src/avb/config.py:94-95`），比 nvidia 範本的 672×384（`config.nvidia.example.toml:19-20`）多約 1.78 倍像素。`docs/PROGRESS.md:91` 也提過 512×896 可能 OOM。

**F11. V2 的 `health()` 沒有顯存數字**
- `src/avb/gen/streamdiffusion_v2.py:424-449` 沒有 `vram_peak_mb`。SD1.5 後端有（`src/avb/gen/streamdiffusion_backend.py:472-473`）。bench 讀 `health.get("vram_peak_mb")`（`tools/bench.py:293`），V2 時永遠是 None。整個 repo 也沒有任何 GPU 使用率（NVML／`nvidia-smi`）取樣。

### 2.2 伺服器／傳輸（`server.py`、`remote.py`、`shm.py`、`protocol.py`）

**F12. 單執行緒 REP 與 lockstep REQ：V2 下不是瓶頸，但會吃到相機掉幀**
- server 一次處理一個請求：`src/avb/gen/server.py:55-60`。client 同時只有一個請求在途：`src/avb/gen/remote.py:73-94`。V2 的 `generate()` 不阻塞，RTT 主要是 shm 拷貝加 ZMQ。
- 推算 672×384 的 RTT 約數 ms。⚠️ 尚未實測；`tools/bench.py:48-86` 的 remote_roundtrip 可以量，但它只用 Passthrough。
- 每個請求 server 都會 `.copy()` 整張圖（`src/avb/gen/server.py:83`），即使 V2 依網格只保留約一半（`src/avb/gen/streamdiffusion_v2.py:224-226`）。在生成解析度下代價很小。
- `warmup` 請求會在 REP 迴圈內同步阻塞最多 120 s（`src/avb/gen/server.py:104-106`、`src/avb/gen/streamdiffusion_v2.py:410`）。

**F13. 重複暖機**
- server 在 bind 前已經 `gen.warmup()`：`src/avb/server_cli.py:87`。booth 的 `from_config` 又對 RemoteGenerator 呼叫一次 `generator.warmup()`：`src/avb/booth/app.py:781`。
- 對 V2 來說，第二次因為 `chunks_out > 0`，迴圈直接跳過，但仍會再 `_reset_locked()`，再排一次 re-prepare（`src/avb/gen/streamdiffusion_v2.py:417-421`）。
- 預設 `timeout_ms = 500`（`src/avb/config.py:98`）。如果沒照文件改成 8000（`docs/CUDA_SETUP.md:119`），任何超過 0.5 s 的 server 操作都會讓 client 判定斷線並重送主題（`src/avb/gen/remote.py:96-100`、`122-124`），而重送主題又會觸發 V2 re-prepare（`src/avb/gen/streamdiffusion_v2.py:208-212`）。

### 2.3 booth 端（`app.py`、`capture.py`、`threads.py`）

**F14. 沒有新生成結果時，主迴圈仍重算整條後處理**
- 每個主迴圈幀都呼叫 `self.worker.latest()`，對結果做 `_finish`：`src/avb/booth/app.py:364-372`。V2 停住期間（F2）是同一張圖，仍會重跑：
  - 生成畫面分割（MediaPipe，`src/avb/booth/app.py:405-413`；只要有 cutout 主題就啟用，`src/avb/booth/app.py:764-772`）；
  - `person_on_camera` 合成：兩次放大到輸出尺寸，再加一次全尺寸 alpha resize（`src/avb/booth/compositor.py:222-237`）；
  - 安全分類器計數（`src/avb/booth/safety.py:219`，以主迴圈幀計，不是以新生成幀計）。
- server 端 V2 結果約 14 fps，主迴圈 30 fps。推算約一半的 `_finish` 工作是重複的。⚠️ 尚未實測。

**F15. 相機讀取與 vision 共用一條執行緒，驅動 buffer 沒有限制**
- reader 執行緒先 `for ... in self.source` 再 `self.vision.process`：`src/avb/booth/app.py:618-623`。
- `WebcamSource` 沒有設定 `CAP_PROP_BUFFERSIZE`（`src/avb/core/capture.py:205-213`），時間戳是在 `read()` 之後才取（`src/avb/core/capture.py:230-233`）。
- 推測（依驅動而定）：MediaPipe 跟不上 30 fps 時，讀到的是驅動 buffer 裡的舊幀，延遲因此增加；時間戳仍是等間隔，V2 的 PTS 網格（`src/avb/gen/streamdiffusion_v2.py:249-262`）以為輸入連續，實際內容卻有跳格，正是 PROGRESS 提到的殘影成因之一。
- reader → 主迴圈的佇列 maxsize=2，live 模式丟最舊的幀（`src/avb/booth/app.py:632-637`、`643`）；GenWorker 也是 latest-wins（`src/avb/booth/app.py:145-150`）。兩層丟幀都會在 V2 輸入中製造時間間隙。

**F16. CPU 執行緒上限**
- `limit_cpu_threads(2)` 在 booth（`src/avb/cli.py:65`）與 server（`src/avb/server_cli.py:71`）都會呼叫。這是為了避免兩個 Python 把 CPU 吃滿（D-34，合理）。
- 但它用 `os.environ.setdefault`（`src/avb/core/threads.py:18`），已經存在的環境變數不會被覆寫；而且如果在 numpy／BLAS 初始化之後才設定，OMP 這類變數不會生效（推測，依 BLAS 實作）。
- `torch.set_num_interop_threads(min(n, 1) if n == 1 else 1)`（`src/avb/core/threads.py:29`）不管 n 是多少都等於 1，寫法容易誤導，但不影響效能。

### 2.4 多卡 pipeline 平行

**F17. 程式碼與設定都只支援單卡**
- 後端只接受 `single`／`single-wo`：`src/avb/gen/streamdiffusion_v2.py:126-127`；設定驗證同樣只接受這兩個值：`src/avb/config.py:227-228`。
- 管線建構只傳 `mode`／`height`／`width`／`fps`／`step`／`seed`／`use_taehv`（`src/avb/gen/streamdiffusion_v2.py:476-485`），沒有 `gpu_ids`／`num_gpus`／`schedule_block`。
- 依上游 README：`pipe` 模式透過 `./run_v2v.sh pipe` 加 `NPROC_PER_NODE`（torchrun 多程序）啟動，或用 `run_video_to_video(mode="pipe", gpu_ids=[...], num_gpus=N)`。推測這兩條都是以影片檔為輸入的離線／示範介面，不是本專案用的逐 chunk `encode_chunk/denoise_chunk/decode_chunk` 串流 API。要整合，得讓 rank 0 持有 ZMQ、其他 rank 跟隨，或者上游要先提供 pipe 模式的串流 API。
- 論文數字（4×H100：1.3B 64.52 fps、14B 58.28 fps）是在 NVLink 資料中心卡上量的。本專案目標硬體是單張 RTX 4090／5090（CLAUDE.md）。消費級 4090 沒有 NVLink，推測 P2P 也受限，stage 之間的 activation 要經過 PCIe 與主機記憶體，加速比不能直接套用。⚠️ 尚未實測。
- pipeline 平行提升的是**吞吐量**，**不會**降低每個 chunk 的延遲（多一層 stage 交接反而可能更高）。所以它對 F1 的 150 ms SLO 沒有幫助，只對 ≥ 20 fps 有幫助。

### 2.5 量測與 bench 方法

**F18. `bench_generation` 量不到 V2**
- 只有 SD1.5 的 maker：`tools/bench.py:424-457`、`466-476`。
- 就算把 V2 接進去，`generate()` 也是非阻塞的（`src/avb/gen/streamdiffusion_v2.py:216-247`），`tools/bench.py:379-384` 量到的「fps」會是加 lock 和 resize 的時間（數千 fps），沒有意義。
- 輸入是同一張靜態圖（`tools/bench.py:375-381`），時間戳 `i*33` 沒有節奏控制。V2 網格會丟掉約一半的幀，sink refresh 也永遠不會觸發，量不到真實行為。

**F19. `bench_pipeline` 對 V2 的問題**
- 暖機只有 30 幀（1 s，`tools/bench.py:250`），涵蓋不了 V2 的「prepare 後首 chunk 加 sink refresh」。
- `wall` 用比例估算（`tools/bench.py:281-282`），不是實際的穩態時段。
- `gen_latency_ms` 在 remote 時是 RTT（`src/avb/gen/remote.py:164`），不是 GPU chunk 時間。報表欄位「生成器本身（worker）」（`tools/bench.py:314-316`）對 V2 會誤導。
- 相機預設 1920×1080（`tools/bench.py:246`、`506`），nvidia 範本是 1280×720（`config.nvidia.example.toml:10-11`）；生成解析度會用 `GenConfig` 預設的 512×896，而不是範本的 672×384（overrides 沒帶 config 檔，`tools/bench.py:259-272`）。
- 合成影片 `crossing.avi` 偵測不到人（`tools/bench.py:112-114` 註解），V2 看到的內容不能代表現場。
- 只跑一次，沒有 3 次取中位數；沒有 TTFF、GPU 使用率、V2 顯存（F11）。
- `--gen-acceleration` 預設 `tensorrt`（`tools/bench.py:515`），和實際設定的 `xformers`（`config.nvidia.example.toml:22`）不同。

**F20. soak 不涵蓋 V2 特性**
- `tools/soak.py:82-98` 同樣不讀 config 檔，所以用 512×896。每 20 s 換一次主題（`tools/soak.py:71`），會觸發 V2 re-prepare，這對量測記憶體成長有用，但沒有記錄 `stall_resets`、`sink_refreshes`、`chunk_errors`。

**F21. 文件與實作不一致**
- D-34 仍描述 `gen.v2_delay_s` 播出延遲（`docs/DECISIONS.md:284`），但這已移除（`src/avb/config.py:312-314`）。
- `docs/CUDA_SETUP.md:101` 寫「單張 4090 上 1.3B 大約 512² 二十多 fps（論文數字）」，repo 內沒有出處或實測佐證。

---

## 3. 建議

> 以下所有效益估計都是「⚠️ 尚未實測」。只要可能，請先用 R5 的 bench 量出基線再改。

**R1【高】先在產品層面決定 SLO 的取捨（F1）。** ⚠️ 尚未實測
V2 的 chunk 結構讓 ≤ 150 ms 幾乎不可能達成。可選方向：
- (a) 對 V2 接受約 0.5 s 的延遲，SPEC 另訂 V2 的延遲目標；
- (b) 要低延遲的互動（手勢、拍照倒數）改走 SD1.5 逐幀路徑；
- (c) 等上游提供更小的 block。

請交給 inference-engineer 與產品負責人決定，並寫入 DECISIONS。

**R2【高】在 IDLE→LIVE 前預先 prepare，降低 TTFF 與入場後的 refresh（F3、F8）。** ⚠️ 尚未實測
- 進入 IDLE（或 IDLE 持續 N 秒）時通知 generator 重設串流並 re-prepare。這樣 prepare 成本落在沒人看的時段，sink 也從新的場景開始。
- 可以加一個 `prepare_stream()` 協定訊息；或由 booth 在 `State.IDLE` 轉換時呼叫 `load_theme(同主題)`，但要注意 `load_theme` 會丟掉 `_last`。
- 預期效果：每位訪客少一次 re-prepare 與一次丟棄 chunk（F3）。

**R3【高】輸出改用時間節奏控制，取代逐次 pop（F2）。** ⚠️ 尚未實測
- `_decode` 在每一幀加上「預定顯示時間」，間隔為 `chunk_ms / len(video)`，或用輸入 PTS 的間距。`generate()` 只取「預定時間 ≤ now」的最新一幀。
- 代價是平均多約半個 chunk（約 140 ms）的延遲，換來均勻的 ~14 fps，而不是「4 幀爆發後停 140 ms」。
- 這和 PROGRESS 中「不要播放延遲」的決定衝突，請用 A/B 目視確認，不要直接改預設值。

**R4【高】修正 `_pending_ids` 在例外時的錯位（F9）。** 不需實測即可確認的邏輯缺陷
- `_decode` 的 except 分支要 pop 對應的 ids，或在 `_pending_ids` 裡存 epoch／序號來比對。否則遮罩對齊和 bench 延遲都會錯。

**R5【高】建立 V2 專用的 bench（F11、F18、F19），先有基線再談優化。** 需要 GPU 主機
- 直接驅動 `StreamDiffusionV2Generator`（或經 server），輸入用以相機速率送出、有真人動作的影片（`fixtures/real/`，需同意紀錄），解析度和步數讀 `config.toml`。
- 量測項目：
  - `last_chunk_ms` p50／p95；
  - 輸出 fps，且只計新幀；
  - 輸出幀間隔的抖動（F2）；
  - TTFF：分「冷啟動」「prepare 後」「IDLE→LIVE」三種；
  - 端到端延遲（修好 R4 之後）；
  - `torch.cuda.max_memory_allocated`（補進 V2 `health()`）；
  - 用 NVML 或 `nvidia-smi dmon -s u` 每 100 ms 取樣 GPU 使用率；
  - `sink_refreshes`／`stall_resets`／`chunk_errors`。
- 暖機 ≥ 10 個 chunk；穩態至少 60 s；跑 3 次取中位數。
- 每筆紀錄附 GPU 型號與數量、模型（1.3B）、解析度、步數、模式、是否 taehv、量測時長。
- 分段計時 `encode_chunk`／`denoise_chunk`／`decode_chunk`（用 `torch.cuda.Event` 或在每段前後 `synchronize`，只在 bench 模式啟用），才能判斷瓶頸在哪個階段。

**R6【中】前處理改成「uint8 上 GPU 後再轉換」，並使用 pinned memory 與 non_blocking（F4）。** ⚠️ 尚未實測
- 先 `torch.from_numpy(frames).pin_memory().to(device, non_blocking=True)`，然後在 GPU 上 `.to(bf16).div_(127.5).sub_(1)`。上傳量是原本的 1/4，也不再受 2 個 CPU 執行緒限制。
- 推算每個 chunk 省數 ms，占 chunk 時間 < 5%。

**R7【中】後處理在 GPU 上轉成 uint8（F5）。** 依上游推測，⚠️ 尚未實測
- 如果上游 `decode_chunk` 可以回傳 tensor（或有 `output_type` 參數），就在 GPU 上 clamp、×255、轉 uint8 後再 `.cpu()`，回傳資料量是 1/4。
- 需要先在 GPU 主機上確認上游的回傳型別。

**R8【中】GPU 執行緒改用 Condition 喚醒，並保留一個 chunk 的輸入餘裕（F7）。** ⚠️ 尚未實測
- `generate()` 放入幀後 `notify`，取代 3 ms 輪詢。
- 取樣網格速率設為 `min(fps, gpu_fps × 1.05)` 之類的值，buffer 上限維持在約 2 個 chunk（已有，`src/avb/gen/streamdiffusion_v2.py:231`），讓 GPU 不必等幀。要注意這會增加丟幀，可能加重殘影，必須 A/B 比較。

**R9【中】暖機至少跑 3 個 chunk，涵蓋 5 幀與 4 幀兩種形狀（F8）；移除 booth 端對 remote 的重複暖機（F13）。** ⚠️ 尚未實測

**R10【中】booth 只在有新生成幀時重算 `_finish`（F14）。** ⚠️ 尚未實測
- 以 `res.frame_id` 或物件身分快取上一次的 `(mask, composed)`。同一張圖時直接重用合成結果，只重畫 UI。
- 推算主迴圈 CPU 可省下大約一半的分割與合成成本，同時降低 booth 程序和 V2 server 搶 CPU 的程度。

**R11【中】相機改由獨立執行緒抓取「最新幀」，並設定 `CAP_PROP_BUFFERSIZE=1`；時間戳在 grab 時記錄（F15）。** 依驅動推測，⚠️ 尚未實測
- MediaPipe 改從「最新幀」取資料。V2 收到的 PTS 會反映真實擷取時間，網格取樣才準。

**R12【中】V2 加入 OOM 的明確處理（F10）。** ⚠️ 尚未實測
- 遇到 OOM 時不要無限 re-prepare：要嘛報 MAINTENANCE 並附清楚訊息，要嘛降到預先設定的較低解析度（需要重建 pipeline）。
- bench 與 soak 應帶上和現場相同的 `config.toml`（R5、F19、F20）。

**R13【低】多卡 pipeline 平行：目前不建議投入（F17）。** ⚠️ 尚未實測
- 理由：(1) 對延遲 SLO 沒有幫助；(2) 目標硬體是單張消費級卡；(3) 上游 pipe 模式推測沒有本專案需要的串流 API；(4) 消費級多卡沒有 NVLink，論文數字不能套用。
- 如果 R5 量出單卡 < 20 fps 而產品又必須用 V2，先試成本低的手段：`v2_steps=1`、降低解析度（如 512×288／480p 級距）、確認 taehv 已啟用。真的要多卡，再評估「1 卡跑 V2，另 1 卡跑 MediaPipe（GPU delegate）／安全分類器（onnxruntime-gpu）」的功能分工，這比 pipeline 平行容易整合。
- 成本與「每 FPS 成本」要等 R5 有實測 FPS 後，再依雲端定價（附來源與查詢日期）計算。本文不提供定價數字。

**R14【低】在 V2 server 確認安全分類器不跟 V2 搶同一張 GPU。** ⚠️ 尚未實測
- 如果 booth 程序裝了 `onnxruntime-gpu` 且和 V2 用同一張卡，每 `every_n` 幀就會有一次 kernel 與 V2 交錯。範本 `every_n = 8`（`config.nvidia.example.toml:48`）可以接受，但應納入 R5 量測。

**R15【低】更新文件：D-34 移除 `v2_delay_s` 描述；`CUDA_SETUP.md:101` 的 4090 fps 加上出處或改成「待實測」（F21）。**

**R16【低】`limit_cpu_threads` 要在 numpy 與 cv2 import 之前呼叫，並把 interop 的寫法改清楚（F16）。** ⚠️ 尚未實測（效果依 BLAS 實作而定）

---

## 4. 哪些是可以不需要的

| 項目 | 位置 | 理由 | 風險 |
|---|---|---|---|
| booth 對 remote generator 的 `warmup()` | `src/avb/booth/app.py:781` | server 在 bind 前已經暖機（`src/avb/server_cli.py:87`）；對 V2 只會多一次 reset 與 re-prepare | booth 直接接本機 generator（非 remote）時仍需要，所以只在 `remote://` 時略過 |
| sink refresh 時丟棄剛解出的 chunk | `src/avb/gen/streamdiffusion_v2.py:358-359` | 這個 chunk 已經算好，可以先放進 `_out` 再 reset（reset 時用 `keep_last=True`） | 這幀可能帶有舊 sink 的殘影，但只多顯示約 4 幀 |
| 輸出端 `_resize(shown, ...)` | `src/avb/gen/streamdiffusion_v2.py:241` | booth 送入的就是生成解析度（`src/avb/booth/conditioning.py:284`），通常是 no-op | 幾乎沒有；保留 shape 檢查即可 |
| 重複的 `_to_uint8_video` | `src/avb/gen/streamdiffusion_v2.py:342` | `_LiveV2.process_chunk` 已經回傳 uint8（`:551`） | 測試用的 fake pipeline 可能回傳 float，需要保留或在 fake 端轉換 |
| 同一張生成圖的重複 `_finish`（分割、合成、安全檢查計數） | `src/avb/booth/app.py:364-372`、`405-413` | 沒有新幀時結果相同 | 拍照或 UI 狀態變化時要確保仍會重新合成（UI 是在 `_finish` 之後畫的，不受影響） |
| GPU 執行緒每 5 s 印一行統計 | `src/avb/gen/streamdiffusion_v2.py:297-299` | 會拿 lock，並寫 stdout 到 supervisor 的 pipe | 成本極低；營運需要觀察時保留。可以改成只在 `--verbose` 時輸出 |
| 生成畫面分割（`cutout.mask = "generated"`） | `src/avb/booth/app.py:768-772` | 多跑一次 MediaPipe（CPU） | 停用後「泡泡人」光暈會回來（`docs/PROGRESS.md:16`）；建議改做 R10 快取，而不是移除 |
| 量測期間的 sink refresh | `src/avb/config.py:126` | 想量純 GPU 吞吐量時可以設 `v2_refresh_changed = 0` 排除干擾 | 這只是量測設定，現場關掉會讓殘影變嚴重 |
| 多卡相關設定 | — | 目前沒有，也不建議加（R13） | — |

---

## 5. 尚未實測的結論清單

以下都是靜態推論，必須在 GPU 主機上用 R5 的方法驗證。每筆都要附 GPU 型號與數量、模型、解析度、步數、block scheduler、量測時長、3 次中位數。

1. ⚠️ 尚未實測：V2 的相機到畫面延遲下限約 0.45–0.6 s（chunk=4、約 14.5 fps 取樣、約 275 ms/chunk），無法達到 150 ms SLO。
2. ⚠️ 尚未實測：輸出呈現「約 133 ms 播 4 幀，接著停約 140 ms」的爆發停頓節奏；改成時間節奏控制後，延遲約多 140 ms，但更順。
3. ⚠️ 尚未實測：每位新訪客入場後約 0.8 s 會觸發一次 sink refresh，丟掉一個 chunk 並 re-prepare；入場前預先 prepare 可以消除。
4. ⚠️ 尚未實測：在 GPU 上做 uint8→bf16 轉換加 pinned memory，每個 chunk 省數 ms（< 5%）。
5. ⚠️ 尚未實測（依上游推測）：上游 `decode_chunk` 回傳的是 CPU 上的 float，回傳與轉換的成本可以在 GPU 端縮成 1/4 的資料量。
6. ⚠️ 尚未實測：輸入取樣回授沒有餘裕，GPU 使用率明顯低於 100%（需要 NVML 取樣確認）。
7. ⚠️ 尚未實測：只暖機到首個 chunk，第一個穩態 4 幀 chunk 可能有冷啟動尖峰。
8. ⚠️ 尚未實測：booth 主迴圈約一半的分割與合成工作是重複的；快取後 CPU 負載會明顯下降。
9. ⚠️ 尚未實測（依驅動推測）：相機驅動 buffer 加上同執行緒的 MediaPipe 會增加延遲，並讓 V2 輸入出現時間跳格。
10. ⚠️ 尚未實測：預設 512×896 在 24 GB 卡上可能 OOM，且會陷入每 3 s 一次的 reset 迴圈。
11. ⚠️ 尚未實測：多卡 pipeline 平行在消費級多卡（無 NVLink）上的加速比遠低於論文的 4×H100 數字，而且不改善延遲。
12. ⚠️ 尚未實測：`docs/PROGRESS.md:25` 的 260–290 ms/chunk、13–16 fps 是人工回報，缺少 GPU 型號、解析度與步數，不能當基準。
13. ⚠️ 尚未實測：`v2_steps = 1` 或降低解析度能讓單卡達到 ≥ 20 fps（論文顯示步數會影響 fps，但沒有 4090 加直式解析度的數據）。
14. 未計算：每小時成本與「每 FPS 成本」要等有實測 FPS 之後，再依附來源與查詢日期的雲端定價計算。
