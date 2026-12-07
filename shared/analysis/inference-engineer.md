# StreamDiffusionV2 整合：推理工程師靜態分析

- 分析日期：2026-12-07
- 分析方式：只讀原始碼與文件，**沒有執行任何程式、沒有 GPU 主機**。
- 上游 `streamdiffusionv2` 套件不在這台機器上。凡是涉及上游行為的內容，都標「依上游文件/推測」。
- 所有效能、畫質結論都標「⚠️ 尚未實測」。
- 分析範圍：`src/avb/gen/streamdiffusion_v2.py`（以下簡稱 `v2.py`）、`factory.py`、`server.py`、`remote.py`、`degrade.py`、`supervisor.py`、`base.py`、`src/avb/config.py`、`src/avb/server_cli.py`、`src/avb/booth/app.py`（GenWorker / warmup）、`config.nvidia.example.toml`、`requirements-nvidia.txt`、`scripts/setup_nvidia.sh`、`tools/doctor.py`、`docs/CUDA_SETUP.md`、`docs/DECISIONS.md`，另參考 git log -15。

---

## 1. 能優化的地方（摘要清單）

1. **輸出節奏**：`generate()` 每次被呼叫就吐出一張解碼幀，所以畫面播放速率跟著 booth 的請求頻率（約 30 Hz）走，而不是模型的產出速率。可能出現「連播幾張、再停住」的頓挫。
2. **chunk 推理失敗後的狀態**：失敗後串流照常往下跑，但 KV cache 可能已經寫壞一半；而且 `_pending_ids` 會從此錯位一格，遮罩會對到錯的相機幀。
3. **前處理 dtype / 搬運**：uint8 先在 CPU 上轉成 float32，再傳上 GPU 轉 bf16。CPU 執行緒又被限制為 2，這段可以改成在 GPU 上轉換。
4. **沒有 `torch.inference_mode()` 保護**：是否關閉梯度完全取決於上游。
5. **V2 沒有 OOM 降級**：`DegradingGenerator` 只包 SD1.5 後端。V2 OOM 時只會一直觸發 stall reset。
6. **noise_scale 設定順序**：先設 `noise_scale`、再呼叫 `prepare()`。如果上游的 `prepare()` 會把 noise_scale 重設回預設值，主題的 strength 就失效了。
7. **解析度驗證不足**：只檢查是 8 的倍數。Wan 的 VAE（8 倍）加 patch（2）實際需要 16 的倍數。
8. **啟動時間預算不一致**：模型載入可等 600 s、warmup 可等 120 s，supervisor 的啟動上限也是 600 s，加起來可能超過上限，造成重啟循環。warmup 失敗時也沒有任何回報。
9. **sink refresh 的成本**：每次都完整重跑 `prepare()`（含文字編碼），而且觸發 refresh 的那個 chunk 解碼結果直接丟掉。
10. **V2 環境無法重現**：版本沒有鎖定、沒有安裝腳本，`numpy` 的版本範圍和 pyproject 衝突。對 Blackwell 的 torch 版本與 flash-attn 也沒有說明。
11. **文件和程式碼不一致**：D-34 仍寫著已移除的 `v2_delay_s`，授權表仍寫「暫不進 runtime」。
12. **輸出格式沒有驗證**：`decode_chunk` 的輸出假設是 `(T,H,W,3)`、數值在 0..1 或 uint8；格式不符時會靜默產生錯誤畫面。

---

## 2. 發現

### 2.1 模型載入與 checkpoint

- **F1：沒有明確指定模型大小與 Wan 基底路徑。**
  - `src/avb/gen/streamdiffusion_v2.py:476-485` 只傳入 `checkpoint_folder / mode / height / width / fps / step / seed / use_taehv`。
  - `docs/CUDA_SETUP.md` 會把 Wan2.1-T2V-1.3B 下載到 `models/streamdiffusionv2/Wan2.1-T2V-1.3B`，但程式完全沒有把這個路徑傳給上游。
  - 上游是怎麼找到 Wan 基底與 text encoder 的（例如寫死在相對路徑 `wan_models/...`，或寫在 checkpoint 內的 config）：依上游文件/推測，目前無法確認。
  - 1.3B 或 14B 的選擇同樣交給上游推斷。在單張 4090/5090 上做即時推理，1.3B 是合理選擇；但設定檔裡看不出用的是哪一個。
  - `tools/doctor.py:132-151` 只檢查 checkpoint 資料夾存在，沒有檢查 Wan 基底和 `taew2_1.pth`。
- **F2：載入逾時。**
  - GPU 執行緒最多等 600 s 讓模型載入，見 `src/avb/gen/streamdiffusion_v2.py:173-175`。
  - `serve()` 接著呼叫 `gen.warmup()`，最多再等 120 s，見 `src/avb/server_cli.py:87` 與 `src/avb/gen/streamdiffusion_v2.py:410`。
  - 之後才印出 READY（`src/avb/server_cli.py:96`）。
  - Supervisor 的 `startup_s` 預設是 600 s（`src/avb/gen/supervisor.py:39`），`server_cli.supervise()` 沒有覆寫（`src/avb/server_cli.py:122-127`）。
  - 冷啟動（第一次從 HF cache 讀取、或 torch.compile）如果超過 600 s，supervisor 會無限重啟。⚠️ 尚未實測，不清楚實際載入時間。
- **F3：載入失敗時的錯誤處理是好的。** 載入或 prepare 的例外會轉成 `GenerationError`（`v2.py:290-293`、`176-177`），import 失敗也會包裝成可讀訊息（`v2.py:468-474`）。

### 2.2 去噪步數、模式、seed

- **F4：** `v2_steps` 的範圍限制在 1..4（`src/avb/config.py:229-230`），預設 2（`src/avb/config.py:121`），經 `step=` 傳入上游（`v2.py:482`）。
  - 主題的 `ThemeParams.steps`（`src/avb/gen/base.py:51`）對 V2 沒有作用；主題的 `seed`（`base.py:50`）也沒有作用，V2 固定 `seed=42`（`v2.py:58`）。`factory.py:80-92` 沒有傳 seed。
- **F5：** `mode` 只允許 `single` 和 `single-wo`（`v2.py:126-127`、`config.py:227-228`）。`single-wo` 的確切語意（推測為「不使用某種串流批次或 overlap」）依上游文件/推測。

### 2.3 解析度

- **F6：** `GenConfig` 預設 512×896（`src/avb/config.py:94-95`），範例設定是 672×384（`config.nvidia.example.toml:19-20`）。
  - 驗證只檢查 8 的倍數（`src/avb/config.py:258-260`），比例錯誤時的建議值也只取整到 8（`src/avb/config.py:262-267`）。
  - Wan 2.1 的 latent 是 8 倍空間壓縮，DiT patch 是 (1,2,2)。依上游文件/推測，寬高需要是 16 的倍數。如果使用者填入 8 的倍數但不是 16 的倍數（例如 520），錯誤會延到上游載入或第一個 chunk 才出現。
- **F7：** 文件引用的論文數字是 4090、1.3B、512² 約二十多 fps、480p 約十多 fps（`docs/CUDA_SETUP.md:101`）。
  - 預設的 512×896 約 459k 像素，大約是 832×480（約 399k）的 1.15 倍。在 4090 上很可能達不到 16 fps（`v2_fps` 預設 16，`config.py:122`）。
  - 范例的 672×384（約 258k）比較接近即時可行的範圍。⚠️ 尚未實測。
- **F8：** `generate()` 會把輸入 resize 到 `cfg.width×height`（`v2.py:226`），再把輸出 resize 回輸入大小（`v2.py:241`）。booth 的 Conditioner 本來就輸出 `gen.width×gen.height`（`src/avb/booth/app.py:233-235`），所以這兩次 resize 正常情況下不做事（`v2.py:90-91` 會短路），沒有效能問題。

### 2.4 dtype 與前處理

- **F9：CPU 端做 float32 轉換。**
  - `v2.py:518` 在 CPU 上把 `(T,H,W,3)` uint8 轉成 float32 並正規化到 [-1,1]，`v2.py:519` 再 permute 並 `.to(device, bfloat16)`。
  - 以第一個 chunk 為例：T=5、512×896×3，約 6.9M 個元素、28 MB 的 float32，都在 CPU 上計算，然後以 float32 透過 PCIe 傳送（是 uint8 的 4 倍）。
  - `server_cli` 把 torch 的 CPU 執行緒限制為 2（`src/avb/server_cli.py:69-71`、`src/avb/core/threads.py:26-29`），這段會更慢。⚠️ 尚未實測，量級估計是每個 chunk 數 ms 到十數 ms。
- **F10：寫死 `torch.bfloat16`**（`v2.py:519`）。沒有讀取上游模型的 dtype；如果上游的 VAE 或 TAEHV 用 fp16，可能多一次轉型或 dtype 不符（依上游文件/推測）。RTX 40/50 都支援 bf16，所以不會出現錯誤。
- **F11：沒有任何 `torch.inference_mode()` / `torch.no_grad()`**（`v2.py:513-551`）。如果上游的 `encode_chunk / denoise_chunk / decode_chunk` 沒有自行包裝，會保留 autograd 圖，浪費顯存（依上游文件/推測）。
- **F12：輸出格式靠假設。**
  - `np.asarray(out)`（`v2.py:548`）假設上游回傳 numpy 或 CPU 資料。如果回傳 CUDA tensor，會直接拋例外。
  - `_to_uint8_video`（`v2.py:96-100`）假設數值範圍是 0..1、排列是 `(T,H,W,C)`。如果上游回傳 [-1,1] 或 `(T,C,H,W)`，不會報錯，只會出現顏色或形狀錯誤的畫面。
  - 測試全部使用假管線（`tests/test_streamdiffusion_v2.py`），只有 `test_cuda_v2_installed_or_skip`（第 418 行）可能碰到真的上游。

### 2.5 prepare / warmup / KV cache 重建

- **F13：noise_scale 的設定順序。** `_apply_theme` 先 `set_noise_scale(theme.strength)`（`v2.py:187-189`），再 `prepare(prompt)`（`v2.py:190`）。`_LiveV2.prepare` 在上游 `prepare()` 之後才讀回 `inner.noise_scale`（`v2.py:507-510`）。如果上游 `prepare()` 內部會重設 noise_scale，主題的 strength 就被覆蓋了（依上游文件/推測）。
- **F14：chunk 索引。**
  - 第一個 chunk：`current_end = frame_seq_length * (1 + chunk_size//4)`（`v2.py:520-523`）。這和第一個 chunk 送入 `1 + chunk_size` 幀（`v2.py:182-183`）、Wan 因果 VAE 的「1 + 4k 幀 → 1 + k latent」一致。
  - 之後的 chunk：`current_start = current_end = self._current_end`（`v2.py:524-526`），註解說明依賴 `denoise_chunk` 在內部推進。這表示上游的內部狀態是唯一的事實來源，wrapper 的 `_current_end` 其實沒有用（依上游文件/推測）。
  - 長時間運行時，位置索引是否會一直增長、超出 RoPE 或 KV cache 的上限，取決於上游有沒有 rolling window。目前只有 sink refresh 會間接把它歸零。
- **F15：warmup。**
  - `warmup()`（`v2.py:408-422`）會餵黑幀，直到 `chunks_out > 0` 或 120 s 到期。
  - 到期時**不報錯、也不回報**，會直接返回。之後 `server_cli` 就印 READY，這和註解「clients never see a cold first frame」（`server_cli.py:87`）的目的不符。
  - warmup 結束後會 reset 並重新 prepare，避免黑幀變成 sink（`v2.py:417-421`），這是正確的做法。
  - `stats["chunks_out"]` 從不歸零，所以第二次呼叫 `warmup()` 不會真的熱身，只會多做一次 reset 和 prepare。
  - remote 架構下，booth 會再呼叫一次 `generator.warmup()`（`src/avb/booth/app.py:781` → `src/avb/gen/remote.py:167-168`），伺服器因此多 prepare 一次。如果那次 prepare 比 `timeout_ms` 慢，不會造成問題，因為 prepare 是在 GPU 執行緒上非同步進行。
- **F16：sink refresh。**
  - 判斷方式（`v2.py:376-390`）：取 32×18 灰階縮圖，計算差異超過 24 灰階的像素比例；比例大於 `refresh_changed`（0.25）連續 3 個 chunk，且距上次 prepare 超過 `refresh_min_s`（4 s），就重新 prepare。
  - 觸發 refresh 的那個 chunk，**已經解碼的結果直接丟掉**（`v2.py:358-359` 在放入 `_out` 之前就 return）。
  - refresh 會完整重跑 `prepare(prompt)`，文字編碼也會重做。依上游文件/推測，T5 編碼有一定成本。
  - 重建後需要再累積 `1 + chunk_size` 幀，`single` 模式還會再延遲幾個 chunk，這段期間 `keep_last` 讓畫面停住。⚠️ 尚未實測停住的時間。
  - LED 牆的反光、場地燈光變化、多人進出，都可能讓 refresh 頻繁觸發。
- **F17：主題切換**（`v2.py:208-212`）會清除 `_last`，畫面會回到相機原始畫面，直到新串流產出解碼。這是設計上的選擇；但和 sink refresh 的 `keep_last=True` 不一致，切換主題時可能閃一下原始相機畫面。

### 2.6 推理正確性與錯誤處理

- **F18：chunk 失敗後 frame id 錯位，KV 狀態也未知。**
  - `_step` 會先把這個 chunk 的 ids 推進 `_pending_ids`（`v2.py:315`）。
  - `_decode` 遇到例外時直接 return（`v2.py:343-346`），沒有 `popleft()`。從此之後，每個輸出都會對到早一個 chunk 的相機幀，直到下一次 reset。`SPEC.md:118` 要求遮罩和背景必須對到同一幀，這個問題會直接造成遮罩錯位。
  - 同時，上游在 `encode / denoise` 中途失敗後，KV cache 和 `current_end` 可能已經推進一半，但 wrapper 仍然繼續餵下一個 chunk。正確性完全取決於上游。比較穩妥的做法是任何 chunk 例外都立即重新 prepare。
- **F19：V2 沒有 OOM 降級。** `factory.py:19-22` 只替 `streamdiffusion` 包上 `DegradingGenerator`。V2 的 OOM 會被 `_decode` 吞掉（`v2.py:343`），`chunk_errors` 持續累加，3 s 後 stall reset（`v2.py:270-281`），然後在相同設定下再次 OOM，形成循環。過程中沒有呼叫 `torch.cuda.empty_cache()`，也沒有把 OOM 標成 `GenerationOOM`（`base.py:19-27`）。
- **F20：輸出節奏和模型速率脫鉤。**
  - `generate()` 每次呼叫就從 `_out` 取出一張（`v2.py:236-238`）。booth 的 `GenWorker` 每收到一個新請求就呼叫一次 `generate`（`src/avb/booth/app.py:145-176`），頻率接近相機幀率。
  - 新 chunk 解碼後會清空沒播完的幀（`v2.py:367-368`）。
  - 舉例：GPU 每 300 ms 產出 4 幀時，booth 會在約 130 ms 內把 4 幀播完，然後停住 170 ms。整體幀率雖然正確，但節奏不均。⚠️ 尚未實測，`_report` 的 `shown` / `unshown` 可以拿來驗證（`v2.py:392-406`）。
- **F21：** `close()` 只等 GPU 執行緒 5 s（`v2.py:451-458`）。執行緒如果還在跑 chunk，就會和 `pipe.close()` 同時執行。這只發生在關閉時，風險低。
- **F22：** 健康狀態 `ok` 等於 `_error is None and alive`（`v2.py:431`），一次暫時性的 chunk 錯誤就會讓 health 變成 `ok=false`，直到下一個 chunk 成功。
- **F23：** GPU 執行緒在等 chunk 時，每 3 ms 輪詢一次（`v2.py:332-334`），CPU 開銷很小，但可以改成 Condition。

### 2.7 環境可重現性

- **F24：** `scripts/setup_nvidia.sh` 只安裝 SD1.5 環境（torch 2.7 / cu128，第 28 行），沒有 V2 的安裝流程。
  - V2 只在文件裡手動安裝：`uv pip install streamdiffusionv2` 沒有鎖版本（`docs/CUDA_SETUP.md:108`）。
  - 沒有指定 torch 版本，也沒有說明 Blackwell（RTX 50）需要 torch 2.11 / torchvision 0.26，或 flash-attn extra。
- **F25：numpy 衝突。** 文件要求先 `uv pip install -e .`（`docs/CUDA_SETUP.md:107`），但專案要求 `numpy>=1.26,<3`（`pyproject.toml:9`），而 D-22 記錄 V2 鎖 `numpy==1.24.4`（`docs/DECISIONS.md:165`）。兩者沒有交集，安裝順序不同可能裝出兩種結果，而且 opencv-contrib 的新 wheel 可能需要 numpy 2（依上游文件/推測）。
- **F26：文件過期。**
  - `docs/DECISIONS.md:284` 仍描述 `v2_delay_s` 預設 1 s，但這個設定已移除（`src/avb/config.py:313`，commit 9c00aa2 / fa71f1a）。
  - `docs/DECISIONS.md:312` 授權表仍寫「暫不進 runtime」，和 D-34（`docs/DECISIONS.md:281-282`）的原型例外不一致。

---

## 3. 建議

| # | 優先 | 建議 | 對應發現 | 實測狀態 |
|---|---|---|---|---|
| R1 | 【高】 | `_decode` 捕捉到例外時，在 lock 內 `_pending_ids.popleft()`（或直接 `_reset_locked(keep_last=True)`，再設 `_pending_theme = self.theme` 重新 prepare）。chunk 失敗後一律重建串流，不要在狀態不明的 KV cache 上繼續推理 | F18 | 邏輯修正，不需實測；但上游失敗後狀態是否真的壞掉 ⚠️ 尚未實測 |
| R2 | 【高】 | V2 要能處理 OOM：在 `_decode` 偵測 `is_oom`，呼叫 `torch.cuda.empty_cache()`，把錯誤標成 `GenerationOOM`；並提供 V2 專用的降級階梯（steps 2→1，然後降解析度，例如 672×384→512×288，需要重建管線） | F19 | ⚠️ 尚未實測（不清楚 V2 在 4090 上的顯存餘裕） |
| R3 | 【高】 | 輸出依時間節奏播放：`generate()` 依 `1/_gpu_fps`（或解碼幀數 ÷ chunk 耗時）決定要不要換下一張，不要每次呼叫都換。這不是加延遲，只是把同一個 chunk 的幀平均分配在下一個 chunk 到來之前 | F20 | ⚠️ 尚未實測（要看 `shown` / `unshown` 與主觀流暢度） |
| R4 | 【高】 | 啟動時間預算一致化：`server_cli.supervise()` 把 `startup_s` 設成 ≥ 600 + 120 + 緩衝，或做成可設定的參數（run_booth 已用 1800 s，`tools/run_booth.py:42`）。`warmup()` 到期但 `chunks_out == 0` 時應拋 `GenerationError`，不要靜默印出 READY | F2, F15 | 程式邏輯；實際載入時間 ⚠️ 尚未實測 |
| R5 | 【高】 | 建立可重現的 V2 環境：新增 `scripts/setup_v2.sh`，固定 `streamdiffusionv2==<版本>`、torch / torchvision（Ada 與 Blackwell 分開）、是否加 `[flash-attn]`，用 `--no-deps` 安裝本專案或放寬專案的 numpy 下限，並把版本寫入 `shared/config.yaml` 頂端；doctor 也檢查 Wan 基底資料夾與 `taew2_1.pth` | F1, F24, F25 | 需要在 GPU 主機上驗證 ⚠️ 尚未實測 |
| R6 | 【中】 | 前處理移到 GPU：`torch.from_numpy(frames).pin_memory().to(device, non_blocking=True)` 以 uint8 上傳，再在 GPU 上 `.to(bf16).div_(127.5).sub_(1)` 與 permute | F9 | ⚠️ 尚未實測（預估每個 chunk 省數 ms） |
| R7 | 【中】 | `process_chunk` 全部包在 `torch.inference_mode()` 裡 | F11 | 不影響正確性；顯存效益 ⚠️ 尚未實測 |
| R8 | 【中】 | 交換 `_apply_theme` 的順序：先 `prepare(prompt)` 再 `set_noise_scale`，並在 `_LiveV2.set_noise_scale` 同時更新 `_noise` / `_init_noise`。開發前先讀上游 `prepare()` 原始碼確認 | F13 | 上游行為依上游文件/推測；strength 的效果 ⚠️ 尚未實測 |
| R9 | 【中】 | V2 路徑的寬高驗證改成 16 的倍數；比例錯誤時的建議值也取整到 16 | F6 | 依上游文件/推測，需要在 GPU 主機上確認 |
| R10 | 【中】 | 預設解析度：V2 預設改為範例的 672×384（或直式 384×672），不要用 512×896；`v2_fps` 預設值待實測後再定 | F7 | ⚠️ 尚未實測 |
| R11 | 【中】 | 驗證輸出格式：`_LiveV2.process_chunk` 檢查 `arr.ndim==4 and arr.shape[-1]==3`，數值範圍檢查（min < 0 代表是 [-1,1]）至少在第一個 chunk 斷言一次；如果是 tensor，先 `.float().cpu()` | F12 | 依上游文件/推測 |
| R12 | 【中】 | sink refresh 成本：觸發 refresh 時保留那個 chunk 的解碼結果（先放進 `_out` 再 reset）；如果上游支援，快取 prompt embedding，refresh 只重建 KV cache，不重跑文字編碼；縮圖比較改成忽略全域亮度（先減去平均值） | F16 | ⚠️ 尚未實測（refresh 停住的時間、誤觸發率） |
| R13 | 【低】 | 主題切換也用 `keep_last=True`，避免閃出原始相機畫面 | F17 | ⚠️ 尚未實測（主觀） |
| R14 | 【低】 | 把 `seed` 從 `GenConfig` 或主題傳入 V2；或在文件註明 V2 忽略主題的 steps 和 seed | F4 | 不需實測 |
| R15 | 【低】 | 更新 `docs/DECISIONS.md:284`（移除 `v2_delay_s` 的敘述）與 `:312`（授權表的狀態改為「原型例外，D-34」） | F26 | 不需實測 |
| R16 | 【低】 | GPU 執行緒的 3 ms 輪詢改為 `threading.Condition` 等待；`warmup` 改用每次的 epoch 判斷，不要看累計的 `chunks_out` | F15, F23 | 不需實測 |

---

## 4. 哪些是可以不需要的

| 項目 | 位置 | 理由 | 風險 |
|---|---|---|---|
| booth 端的第二次 `warmup()`（remote 架構） | `src/avb/booth/app.py:781` → `src/avb/gen/remote.py:167` | 伺服器在 `server_cli.py:87` 已經熱身過；第二次只會讓 V2 多 reset 並 prepare 一次 | 本機（非 remote）V2 仍然需要這次 warmup；只能對 remote 略過 |
| `_LiveV2._current_end` 的推算（第一個 chunk 之後） | `v2.py:524-526, 544` | 之後的 chunk 都依賴上游在內部推進，wrapper 傳入的 start 和 end 相同，實際上沒有資訊 | 如果上游其實會讀這兩個值，移除後就壞了；移除前需讀上游原始碼（依上游文件/推測） |
| `generate()` 的兩次 resize | `v2.py:226, 241` | booth 已經送 `gen.width×height`，正常情況下不做事 | 保留成本幾乎是零，留著可以容錯，**不建議移除** |
| `_to_uint8_video` 的第二次呼叫 | `v2.py:342`（`_LiveV2` 在 `v2.py:551` 已經轉過） | 真管線的輸出已經是 uint8，第二次呼叫會直接返回 | 假管線或測試可能回傳 float；成本很低，可以留著 |
| 每 5 s 的 console 報告 | `v2.py:297-299` | 正式場次不需要 | 效能影響可忽略；它是目前唯一的線上診斷工具，原型階段**建議保留** |
| sink refresh（`v2_refresh_changed = 0`） | `config.py:126`、`v2.py:381-383` | 如果上游有 rolling KV window，或實測殘影不明顯，可以關掉，省下每次 refresh 的 prepare 和停住 | 關掉之後，場景大幅改變時舊內容可能長期殘留（commit 38ace10 修的就是這個問題）；⚠️ 尚未實測，不建議在沒有實測前關閉 |
| CPU 端的 float32 中間張量 | `v2.py:518` | 可以用 GPU 轉換取代（R6） | 無 |
| 授權表裡「暫不進 runtime」的舊敘述 | `docs/DECISIONS.md:312` | 與 D-34 矛盾 | 無；只是文件 |

另外，booth 端的 restyle path 已經關掉分割、ControlNet 圖與 DIS（`src/avb/booth/app.py:236, 245, 777`），`factory.py:24-29` 也正確排除了相似度過濾，這部分不需要再精簡。

---

## 5. 尚未實測的結論清單

全部結論都沒有在 GPU 上驗證。以下按需要量測的項目列出：

1. ⚠️ V2 1.3B 在 4090/5090 上，512×896、672×384、384×672 三種解析度的每 chunk 耗時、可持續 fps、顯存峰值（F7、R10）。
2. ⚠️ `v2_steps` 1 對 2 的速度與畫質差異（F4）。
3. ⚠️ CPU float32 前處理改成 GPU uint8 上傳後，每個 chunk 省下多少 ms（F9、R6）。
4. ⚠️ 不包 `inference_mode` 時的顯存差異；上游是否已經自行包裝（F11、R7）。
5. ⚠️ 冷啟動的實際時間（模型載入、prepare、第一個 chunk），是否接近或超過 supervisor 的 600 s（F2、R4）。
6. ⚠️ 輸出節奏：`shown` 對 `unshown`，以及按時間節奏播放後的主觀流暢度（F20、R3）。
7. ⚠️ sink refresh 的觸發頻率（LED 反光、燈光、多人進出）與每次停住的時間（F16、R12）。
8. ⚠️ 上游 `prepare()` 是否會重設 `noise_scale`，以及 strength 0.3、0.5、0.7 的實際視覺差異（F13、R8）。
9. ⚠️ chunk 例外之後，上游 KV cache 是否還能用（F18、R1）。
10. ⚠️ V2 在 4090 上的顯存餘裕，以及 OOM 發生的條件（F19、R2）。
11. ⚠️ 上游對寬高倍數的實際要求（8 或 16）（F6、R9）。
12. ⚠️ 上游 `decode_chunk` 回傳的型別、範圍與排列（F12、R11）。
13. ⚠️ 上游如何找到 Wan 基底與 text encoder；是 1.3B 還是 14B 由什麼決定（F1）。
14. ⚠️ 在獨立 venv 中 numpy、opencv 與 streamdiffusionv2 能否共存；Blackwell 需要 torch 2.11 時能否同時滿足 V2 的釘版（F24、F25、R5）。
15. ⚠️ 長時間運行（超過 30 分鐘、沒有 sink refresh）時，位置索引或 KV cache 是否會無限增長（F14）。
