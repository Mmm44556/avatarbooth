# 進度紀錄（PROGRESS）

新紀錄加在最上方。每筆格式：

```
## YYYY-MM-DD  T-xx 任務名稱  [x | ~ | !]
- 做了什麼：
- 量測數字：（CUDA 數字標明機器與顯卡）
- 問題與處理：
- 下一輪注意事項：
```

---

## 2026-12-08  T-35.b 對齊官方 V2 設定（不貼臉）  [~]
- 做了什麼：撤回上一版「臉貼鏡頭、身體才生成」。示範主題維持 `full_frame`。接上官方 `encode_chunk` 的動作雜訊：第一個 chunk `start_idx=0`，之後把上一幀接到前面、`start_idx=1`。主題 strength 改 0.8（官方 noise_scale，對應 timestep 700）。nvidia 範本改 832×480、`v2_use_taehv = false`、`v2_steps = 2`、`v2_fps = 16`、`v2_pace = true`。`prepare` 之後再設 noise，避免被上游重設。
- 量測數字：Mac 單元測試。現場 832×480 + 完整 VAE 的 fps 待 NVIDIA 目視。
- 下一輪注意事項：Windows `config.toml` 若仍是 672×384 或 `v2_use_taehv = true`，要改成範本的值再重開。TAEHV 關掉後可能比較慢；顯存不夠先改回 `v2_use_taehv = true`，不要改回 672×384。

## 2026-12-08  T-35.b V2 對齊官方連續播出  [~]
- 做了什麼：`gen.v2_pace` 預設改 `true`（一個 chunk 的幀按順序播完）。`gen.v2_refresh_changed` 預設改 `0`（轉頭不再把 KV cache 清掉）。三個示範主題改 `full_frame`，畫面上是整張生成圖，用來對照官方範例。`person_on_camera` 仍可用，把 `theme.toml` 的 `mode` 改回去即可。
- 量測數字：Mac 單元測試。現場連續感待 NVIDIA 主機目視。
- 下一輪注意事項：Windows 的 `config.toml` 若寫死了 `v2_pace` 或 `v2_refresh_changed`，會蓋過這次預設，要改掉或刪掉那兩行再重開。`start_idx` 仍固定 0，動作感知的 noise schedule 還沒接上。

## 2026-12-08  T-35.b 背景改回真實鏡頭  [~]
- 做了什麼：`cutout.clean_plate` 預設改回 `false`。`person_on_camera` 只把生成的人貼上，背景是同一個 `frame_id` 的相機畫面，人移動、光線變化會跟著鏡頭。空場景快照仍可用 `clean_plate = true` 打開。遮罩仍預設切生成畫面（`mask = "generated"`）。
- 量測數字：Mac 單元測試。CUDA／實機待看背景是否跟著人走。
- 下一輪注意事項：現場 `config.toml` 若寫了 `clean_plate = true` 要刪掉或改 `false` 再重開。真人輪廓和生成輪廓對不齊時，真人會從邊緣露出來。

## 2026-12-07  M9 總結（V2 整合修正，T-85..T-102）
- 來源：`shared/analysis/總報告.md`（6 個角度的靜態分析整合）。分支 `fix`。
- 完成 `[x]`：T-85（chunk 例外不錯幀）、T-86（新訪客不見上一位、換主題不閃真人）、T-87（OOM 報錯並暫停重試、暖機 3 chunk、`server.startup_s`）、T-88（`boot_id`，重連不重建串流、booth 不重複暖機）、T-89（同一張生成結果只後製一次）、T-90（背景快取不銳化、人像只放大 bbox）、T-91（不產生多類別圖、無人時暫停分割）、T-96（資源釋放、SD1.5 熱更新互斥）、T-97（`cpu_threads`）、T-100（`cond_miss`）、T-101（空場景背景）。
- 待 CUDA／人工確認 `[~]`：T-92（GPU 前處理、16 倍數）、T-93（sink refresh A/B）、T-94（`v2_pace` A/B）、T-95（相機延遲碼錶）、T-98（新 prompt 目視）、T-99（`make bench-v2` 基準）。
- BLOCKED `[!]`：T-102，見下一筆。
- **待人工決定**（總報告第六節，這輪沒有定案、預設行為不變）：
  1. V2 延遲目標：D-29 的 ≤ 150 ms 在 V2 做不到（推算 0.45–0.8 s），要為 V2 另訂目標、改走 SD1.5 做即時互動，或試更小 chunk／`single-wo`／降解析度。
  2. 遮罩策略：停用相機端分割（省 CPU）或保留並與生成遮罩取交集（邊緣更穩）。
  3. `gen.v2_pace` 預設值（流暢 vs 多約 100–140 ms）。
  4. 品牌安全：V2 沒有負面提示詞，接受「用詞＋禁用詞＋人工審核」或提高安全抽檢頻率（D-23）。
  5. 主題外觀：維持 `person_on_camera` 或部分主題改 `full_frame`。
  6. D-29 的 ≥ 20 fps 目標：CUDA_SETUP 原本引用的論文 fps 是 4×4090，需用 `make bench-v2` 實測後重估。
- **這輪沒做、留待之後**：遮罩留在推論尺寸（需改 SPEC 3 契約）；`person_on_camera` 背景改用原解析度相機幀；sink 變化判斷只看非人像區域（V2 伺服器拿不到遮罩）；V2 專用品質評估流程與 SSIM／drift／光暈指標（品質 R-02、R-03，CLIP 需先核准權重授權）；encode／denoise／decode 分段計時；Mac 連遠端 GPU 時的傳輸改造（串流 R16，低優先）。
- 環境筆記：這台 Mac 的 Desktop 會即時把 `.venv` 的 `.pth` 檔標成隱藏，`uv run` 後子程序測試 import 不到 `avb`；本輪以 `.venv/bin` 直接執行並設 `PYTHONPATH=src` 跑 `make check` 的四個步驟。`test_passthrough_pipeline_reaches_30fps` 等時間敏感測試在機器負載高（load ≈ 4）時偶發失敗，原本的程式碼也一樣。

## 2026-12-07  T-102 需要上游原始碼或 GPU 才能做的項目  [!]
- BLOCKED：
  - M7 strength／時間步對應與 `start_idx`：research-advisor 依上游 master 指出 `start_idx=0` 關掉了運動感知雜訊控制、時間步停在預設 700 而主題 strength 0.7 對應的 noise 不一致；inference-engineer 指出 noise_scale 在 `prepare()` 前設定可能被覆蓋。都取決於**已安裝版本**的 `prepare`／`encode_chunk` 原始碼，這台 Mac 沒有上游套件。
  - M10 OOM 降級階梯（steps → 1、`single` → `single-wo`、降解析度）：需要重建管線，參數要在 GPU 上量顯存餘裕。T-87 已先做到 OOM 明確報錯與暫停重試。
  - H8 V2 環境可重現（鎖版本的安裝腳本、Ada／Blackwell 的 torch、flash-attn、numpy 1.24 與專案 ≥ 1.26 的衝突）：版本必須在 NVIDIA 主機上實際裝起來確認。
  - M14 CLIP 等品質指標：新增權重前要先確認授權可商用並記入 DECISIONS（LOOP 規則）。
- 試過什麼：靜態閱讀本專案的呼叫點與 6 份分析；上游行為只能推測。
- 需要什麼：NVIDIA 主機上的 V2 環境（讀已安裝的 `streamdiffusionv2` 原始碼、跑 `make bench-v2`）；CLIP 權重的授權決定。

## 2026-12-07  T-101 空場景背景只在確定沒人時更新  [x]
- 做了什麼：`VisionResult.detections`：這一幀整張畫面偵測到的姿態數，包括互動區外與尚未確認（進場遲滯 5 幀內）的人（SPEC 3 已補）。空場景背景只在「沒有已確認的人、也沒有任何偵測」連續 `cutout.plate_empty_frames` 幀之後才拍與更新，原本只要沒有已確認的人就拍，剛入鏡、尚未確認或站在互動區外的人可能被拍進背景，之後一直以半透明殘影出現。來源：總報告 M15、品質 F-11。
- 量測數字：Mac 單元測試通過。
- 問題與處理：預設 5 幀而不是總報告舉例的 1 s：未確認的人已經由 `detections` 擋掉，等待幀數只是防偵測漏抓；`enter_exit` 情境開場只有 6 幀空場景，既有驗收（開場要拍得到背景）不變。
- 下一輪注意事項：`[HUMAN]` 現場若仍看到背景裡有人的殘影，調大 `cutout.plate_empty_frames`（例如 30）。

## 2026-12-07  T-100 條件找不到時記錄、條件歷史依生成器決定  [x]
- 做了什麼：生成結果對應的來源幀已不在 `_conds` 時，改用最新一幀的條件並在該幀 log 記 `cond_miss`、累計 `BoothApp.cond_misses`（原本是靜默退回，遮罩與背景可能差了 V2 的延遲而沒人知道）。條件歷史只在 V2 restyle 路徑保留 48 幀，其他逐幀生成器保留 4 幀（少存約 44 份生成解析度影像與遮罩）。SPEC 4.4 已更新。來源：總報告第四節【低】、串流 R8、架構 R-12。
- 量測數字：Mac 單元測試通過。
- 下一輪注意事項：`[CUDA]` 現場 log 的 `cond_miss` 若常出現，代表 V2 延遲超過 48 幀，需加大 `COND_HISTORY`。

## 2026-12-07  T-99 V2 專用 bench  [~]
- 做了什麼：`tools/bench_v2.py`（`make bench-v2`）。依 PTS 以相機速率把影片送進 V2（本機 `streamdiffusionv2`、`remote://` 伺服器，或 `--fake` 假管線），只計「新的」生成幀：TTFF、新幀 fps、幀間隔 p50/p95、最長定格、內容延遲（來源相機幀送出 → 對應的生成幀出現）、chunk ms p50/p95（health 每 0.5 s 取樣）、sink refresh／stall reset／chunk 錯誤／OOM 次數；有 `nvidia-smi` 時每 200 ms 取樣 GPU 使用率與顯存。每次 run 前 `reset_stream`（像新訪客），預設 3 次 × 60 s 取中位數，報告附 GPU 型號、解析度、步數、模式、taehv、pace 與 refresh 設定。輸出 `reports/bench_v2.json`。來源：總報告 H5、C14。
- 量測數字：Mac `--fake`（270 ms/chunk 假管線，dry run，不是 GPU 數字）：新幀 11.1 fps、幀間隔 p50 35 ms／p95 198 ms（「4 幀連發後停住」）、內容延遲 p50 ≈ 720 ms。⚠️ 真實 V2 數字尚未實測。
- 問題與處理：沒有加 `encode/denoise/decode` 分段計時：需要改上游呼叫點並在 GPU 上 `synchronize`，留給 NVIDIA 主機時再加。
- 下一輪注意事項：`[CUDA]` 在 NVIDIA 主機跑 `make bench-v2`（或 `--generator remote://127.0.0.1:5555` 對著現場伺服器），把中位數寫回 PROGRESS，據此重估 D-29 目標，並 A/B `gen.v2_pace`、`v2_steps`、`v2_mode`、解析度。

## 2026-12-07  T-98 V2 主題與文件  [~]
- 做了什麼：三個示範主題（都是 `person_on_camera`，背景用真實相機）的 prompt 只描述人物與光線：拿掉球場、人群、燈光等背景描述（生成的背景最後會被丟掉，描述背景只會逼模型大幅改寫，還可能畫出被當成人貼上的觀眾），拿掉「no logos and no crest」這類否定詞（V2 沒有負面提示詞，否定詞反而可能誘發標誌），改成「plain … jersey, soft natural light」。`negative_prompt` 保留給 SD1.5 路徑。V2 第一次載入主題時印一次提醒：negative_prompt／seed／steps／guidance_scale 不會被使用。文件：D-23 補「V2 路徑沒有負面提示詞那一層」；D-34 的播出段落改成現況（移除 `v2_delay_s` 敘述）並註明 V2 達不到 D-29 的 150 ms；授權表 V2 列改為「原型例外（D-34）」；CUDA_SETUP 的 fps 註明是論文 4×4090 數字、單卡待實測；nvidia 範本拿掉舊的 `timeout_ms = 8000`／`watchdog_s = 30` 建議。來源：總報告 M8、C11、C12、C15。
- 量測數字：Mac 單元測試通過。新 prompt 的畫面效果 ⚠️ 尚未實測。
- 問題與處理：主題的 `description`（UI 文字，例如「under floodlights」）沒改，屬於文案。D-29 的 ≥ 20 fps／≤ 150 ms 目標是否為 V2 另訂，列入待人工決定。
- 下一輪注意事項：`[HUMAN][CUDA]` 目視新 prompt：人物是否還有球場光感、背景人形是否減少、分割輪廓是否變好；有需要再微調用詞。

## 2026-12-07  T-97 CPU 執行緒上限可設定  [x]
- 做了什麼：`cpu_threads`（booth）與 `server.cpu_threads`（生成伺服器），預設都是 2，維持 D-34 的現狀；設 0 就不限制（例如 booth 單獨在一台機器）。`limit_cpu_threads` 的 torch interop 寫法簡化成固定 1。來源：總報告 M13、D9。
- 量測數字：Mac 單元測試通過。效能影響 ⚠️ 尚未實測。
- 問題與處理：效能分析擔心環境變數在 numpy／cv2 import 之後才設定；實際檢查兩個 CLI 在呼叫 `limit_cpu_threads` 前都還沒 import numpy／cv2，順序是對的，只在 docstring 註明。
- 下一輪注意事項：`[CUDA]` 同機跑 booth＋V2 時 A/B `cpu_threads = 0/2/4`，看 booth 的 composite／output 階段與 V2 chunk 時間。

## 2026-12-07  T-96 資源釋放與 SD1.5 熱更新競態  [x]
- 做了什麼：`BoothApp.close()` 對每個物件個別保護，一個 close 丟例外時其他仍會關閉並印出錯誤。`from_config` 用 `ExitStack`：建構中途失敗（例如沒有顯示器、模型缺檔）時，已開啟的 safety、相機（自己開的才關）、分割器、vision、生成器、輸出、分享伺服器都會被關掉。SD1.5 後端新增 `_run_lock`：熱更新 `update_stream_params`、`img2img` 與舊管線釋放互斥，主執行緒換主題不會在一幀推理中途改參數。V2 `close()` 等 GPU 執行緒最多 30 s，仍在跑 chunk 時不釋放管線（避免在使用中釋放造成程序崩潰）。來源：總報告 M12。
- 量測數字：Mac 單元測試通過。
- 下一輪注意事項：無。

## 2026-12-07  T-95 相機只保留最新幀  [~]
- 做了什麼：`WebcamSource(latest_only=True)`：獨立的 `avb-cam` 執行緒不停抓幀，只保留最新一張，時間戳在抓到時記錄；`read()` 等到有新幀就回傳最新的，被覆蓋的幀數記在 `overwritten`；抓幀失敗時 `read()` 丟 `CaptureError`，`ReconnectingSource` 照常重連。同時把驅動緩衝設成 1（不支援記入 `unsupported`）。`camera.fourcc`（例如 MJPG）在設定解析度前套用。`camera.latest_only` 預設 true（`open_source` 現場路徑）；直接建構 `WebcamSource` 時預設 false，既有測試不受影響。來源：總報告 M6、C10。
- 量測數字：Mac 單元測試通過（假相機：忙碌的消費者拿到最新幀）。實際省下的延遲 ⚠️ 尚未實測（依相機與驅動，推算 0–100 ms）。
- 下一輪注意事項：`[HUMAN]` 拍螢幕上的碼錶比較 `camera.latest_only = true/false` 的延遲；1080p 相機掉幀時試 `camera.fourcc = "MJPG"`。

## 2026-12-07  T-94 V2 輸出節奏開關  [~]
- 做了什麼：`gen.v2_pace`（預設 false，行為與現在相同：新解碼立即顯示、每次呼叫換下一張）。開啟時，一個 chunk 的幀依「chunk 間隔 ÷ 幀數」（EMA，限 5–250 ms）平均顯示，新 chunk 到了仍丟掉沒播完的舊幀，所以最多晚一個 chunk。範本加了註解。來源：總報告 M1、D1（6 份都指出「4 幀連發後停住」）。
- 量測數字：Mac 單元測試通過。體感與實際延遲代價 ⚠️ 尚未實測（推算約多 100–140 ms）。
- 問題與處理：預設不開：PROGRESS 先前記錄過播放緩衝（`v2_delay_s`）因「跟手太慢」被拿掉，這個開關只是最多一個 chunk 的節拍器，不是秒級緩衝。是否改預設屬於第六節的人工決策。
- 下一輪注意事項：`[HUMAN][CUDA]` A/B `gen.v2_pace = true/false`，看流暢度與跟手感；T-99 bench 的幀間隔 p95 可量化。

## 2026-12-07  T-93 sink refresh 改良  [~]
- 做了什麼：觸發 sink refresh 的那個 chunk 的解碼不再丟掉，重新 prepare 期間照常顯示（原本會停在更舊的一張）。場景變化判斷先扣掉兩張縮圖的整體亮度差，上限 ±40 灰階（`EXPOSURE_COMP`）：自動曝光或人靠近造成的整體明暗變化不算新場景，真正不同的場景（例如整張由暗變亮 220 灰階）仍會觸發，T-35.b 的既有驗收不變。health 新增 `last_sink_refresh_s_ago`（觸發次數原本就有 `sink_refreshes`）。來源：總報告 M2、C9、D2。
- 量測數字：Mac 單元測試通過。誤觸發率與定格時間 ⚠️ 尚未實測。
- 問題與處理：「只看非人像區域」需要把遮罩傳進生成器，V2 伺服器拿不到 booth 的遮罩，這輪沒做。總報告 D2 的矛盾（上游 master 有自適應 sink，但 PROGRESS 實機觀察到只有 prepare 會清 sink）沒有在這裡解決：refresh 機制保留。
- 下一輪注意事項：`[CUDA]` 先讀已安裝版本的上游原始碼確認 `adapt_sink_threshold` 是否生效，再 A/B `gen.v2_refresh_changed = 0` 與 0.25（看殘影與 `sink_refreshes`）。

## 2026-12-07  T-92 V2 GPU 前處理與等待  [~]
- 做了什麼：`_LiveV2` 的輸入改成 uint8 從 pinned memory `non_blocking` 上傳（資料量是 float32 的 1/4），在 GPU 上轉 float、正規化到 [-1, 1] 再轉 bf16，數值與原本相同（先 float32 再 bf16）。`prepare` 與每個 chunk 包在 `torch.no_grad()`。GPU 執行緒不再每 3 ms 輪詢：`generate()` 湊滿一個 chunk、`load_theme`、`reset_stream`、暖機、`close` 都會喚醒它，閒置時最多等 50 ms。真實管線建立前檢查寬高是 16 的倍數，錯誤訊息附建議值。來源：總報告 M3、M9 前半。
- 量測數字：Mac 單元測試通過（喚醒、尺寸檢查）。上傳與轉換在 CUDA 上 ⚠️ 尚未實測（這台 Mac 沒有 torch）。
- 問題與處理：沒有用總報告建議的 `torch.inference_mode()`：第一個 chunk 內配置的 KV cache 會變成 inference tensor，之後在 mode 外由 `prepare()` 原地更新時 PyTorch 會報錯；`no_grad` 沒有這個限制。16 倍數是依上游架構推論（Wan VAE 8 倍＋patch 2），只檢查真實管線，假 pipeline 測試不受影響。
- 下一輪注意事項：`[CUDA]` 在 NVIDIA 主機跑 `make test-cuda` 與 V2 bench（T-99）確認每 chunk 時間沒變差、輸出畫面與改動前一致；確認 16 倍數限制正確。

## 2026-12-07  T-91 vision 省工  [x]
- 做了什麼：`MediaPipeSegmenter(category_mask=...)`、`Vision.from_config(seg_classes=...)`：booth 建立時關掉多類別分割圖（booth 沒有任何讀取者），不再產生並放大到全解析度。`Vision` 與 `from_config` 的預設仍輸出 `seg_classes`（SPEC 3 欄位與 T-11／T-82 驗收不變）。`Vision.segment_enabled`：booth 在 IDLE 且沒有任何已確認的人時暫停分割（回傳快取的全 1 遮罩），有人被確認就恢復（早於 IDLE→LIVE 的 0.5 s），恢復時遮罩 EMA 重新開始。來源：總報告 M5（「遮罩留在推論尺寸」會改變 `VisionResult.person_mask` 的全解析度契約與既有驗收，這輪沒做）。
- 量測數字：Mac 單元測試通過。省下的 CPU ⚠️ 尚未實測（展場無人時段分割完全不跑）。
- 下一輪注意事項：若要讓遮罩留在推論尺寸，需先改 SPEC 3 契約並同步 conditioning／compositor。

## 2026-12-07  T-90 person_on_camera 合成省工  [x]
- 做了什麼：相機背景（翻轉＋放大到輸出解析度）依來源影像快取，空場景背景不變時不再每幀重算；相機背景改成單純 cubic 放大、不做 unsharp（銳化是給生成圖的，對相機畫面只會放大雜訊）。人像層與 alpha 只計算人物 bbox 範圍：`Upscaler.roi` 與 `upscale_roi` 用和 `cv2.resize` 相同的像素中心對應做 `warpAffine`，結果與「整張放大再裁切」相差 ≤ 2 灰階。自訂 upscaler 沒有 `roi` 時退回整張放大。來源：總報告 M4、C13。
- 量測數字：Mac 單元測試通過。省下的時間 ⚠️ 尚未實測（1080p 輸出時人像整張放大與背景重算原本每幀都做）。
- 問題與處理：「背景改用原解析度相機幀」（品質 R-13）需要保存全解析度的空場景背景，牽涉記憶體與隱私（只在記憶體），這輪沒做，留給 `[HUMAN]` 目視判斷背景是否太糊後再決定。
- 下一輪注意事項：`[HUMAN]` 現場目視背景少了銳化後的觀感。

## 2026-12-07  T-89 booth 只對新的生成幀做後製  [x]
- 做了什麼：`BoothApp._finish` 依（來源幀 id、生成圖稀疏取樣的指紋、主題與版本、空場景背景）判斷是不是同一張生成結果；相同就直接重用上一次的合成輸出（唯讀），不再重跑安全送件、生成圖分割、時間穩定與合成，log 帶 `gen_reused` 並重放當時的安全紀錄。進入 IDLE 時清掉快取。safety 的 `hold_frames`／`every_n` 單位因此變成「唯一的生成幀」（D-36）。來源：總報告 H4、C5（4 份分析共同指出）。
- 量測數字：Mac 單元測試：每個解碼重複 3 個 tick 的假生成器，合成與安全檢查次數 = 唯一解碼數。實際省下的 CPU ⚠️ 尚未實測（推算 V2 現場約省一半的分割與合成）。
- 問題與處理：remote 每次回傳新的陣列，所以不能用物件身分判斷，改用約 24×24 點的取樣指紋。
- 下一輪注意事項：`[CUDA]` 現場看 booth log 的 `gen_reused` 比例與 `stages_ms.composite`。

## 2026-12-07  T-88 remote 重連不重建 V2 串流；booth 不重複暖機遠端生成器  [x]
- 做了什麼：`GenServer` 每個回覆帶 `boot_id`（啟動時產生）。`RemoteGenerator` 只在 `boot_id` 改變時（伺服器真的重啟）立刻重送主題；一次逾時但伺服器仍在跑時不再重送。舊伺服器沒有 `boot_id` 時維持原本「失敗後重送」。V2 收到與目前相同的主題時不重建串流。booth 對 `remote://` 不再呼叫 `warmup()`（伺服器在 bind 前已暖機，第二次只會讓 V2 多 reset 一次）。來源：總報告 H9、C8。
- 量測數字：Mac 單元測試通過（in-process 伺服器模擬慢回覆與重啟）。
- 問題與處理：重送主題放在偵測到新 `boot_id` 的同一次呼叫裡，重啟後第一個回覆之後主題就已恢復（既有的重連測試要求 health 立刻是原主題）。
- 下一輪注意事項：`[CUDA]` 現場觀察 V2 server log：短暫逾時後不應再出現多一次 prepare。

## 2026-12-07  T-87 V2 OOM 明確報錯、啟動與暖機時間一致  [x]
- 做了什麼：V2 在 prepare 或 chunk 遇到 OOM 時：清空 CUDA cache、`generate()` 丟 `GenerationOOM`（booth 進 MAINTENANCE）、health 帶訊息與 `oom_retry_in_s`，暫停 `gen.v2_oom_retry_s`（預設 30 s）後才重新 prepare；prepare 成功就清除錯誤，booth 自動回到 IDLE。換主題或 `reset_stream` 會立即重試。原本是每 `v2_stall_s`（3 s）stall reset 一次，無限循環。暖機改成跑滿 3 個 chunk（涵蓋首 chunk 與之後的形狀），逾時沒有任何輸出就丟 `GenerationError`，伺服器不會在暖機失敗時照樣印 READY。`server.startup_s`（預設 900 s）傳給 supervisor，涵蓋 V2 載入 600 s＋暖機 120 s。來源：總報告 H6、H7、M11 前半。
- 量測數字：Mac 單元測試通過（假 pipeline 模擬 OOM 與永遠不出圖）。
- 問題與處理：OOM 降級階梯（降 steps、改 single-wo、降解析度）需要重建管線且參數要實測，列在 T-102。
- 下一輪注意事項：`[CUDA]` 實機 OOM 時 MAINTENANCE 畫面與 30 s 後恢復；暖機 3 個 chunk 的實際耗時。

## 2026-12-07  T-86 換人／換主題不殘留上一位的畫面  [x]
- 做了什麼：`GenResult.pending`：V2 還沒有解碼時回傳 pending（image 只是輸入），booth 收到 pending 沿用上一張輸出、不顯示原始相機。V2 換主題改用 `keep_last=True`（D-21：換主題不閃回真人）。新增可選的 `reset_stream()`（V2、RemoteGenerator；伺服器協定 `reset`）；booth 每次進入 IDLE 呼叫它並清掉 `GenWorker` 的最後結果與 `last_frame`，IDLE→LIVE 再清一次 worker（避免 IDLE 期間仍在途的舊請求結果）。SPEC 3 已補欄位說明。來源：總報告 H2、H3、D4。
- 量測數字：Mac 單元測試通過（V2 假 pipeline、remote、booth 情境 enter_exit）。
- 問題與處理：重設放在「進入 IDLE」而不是「IDLE→LIVE」，prepare 的成本落在沒人看的時段（D4 的合併裁決）。`tests/test_app.py::test_passthrough_pipeline_reaches_30fps` 在這台 Mac 負載高時（load ≈ 4）原本的程式碼也會失敗，是既有的時間敏感測試，沒有修改。
- 下一輪注意事項：`[CUDA]` 實機確認新訪客入場時第一張是待機畫面而不是上一位的生成；若 IDLE 期間 prepare 拖到入場後，再考慮 IDLE 持續數秒後才 reset。

## 2026-12-07  T-85 V2 chunk 例外時幀 id 不錯位  [x]
- 做了什麼：`_decode` 丟例外時，在 lock 內取出這個 chunk 剛推入的幀 id（同 epoch 才取）。`video is None` 分支不變，因為那是管線延遲，幀會在後面的 chunk 輸出，id 要留著對齊。來源：shared/analysis/總報告.md H1（6 份分析中 3 份指出）。
- 量測數字：Mac 單元測試通過；修正前新測試失敗（第 2 個 chunk 失敗後，第 3 個 chunk 的輸出被標成第 2 個 chunk 的來源幀）。
- 問題與處理：沒有採用「失敗後整條重建」的做法：上游失敗後 KV cache 是否真的壞掉要實機確認，持續失敗本來就會被 stall 偵測重建。
- 下一輪注意事項：`[CUDA]` 確認上游 chunk 失敗後下一個 chunk 的輸出是否仍正常。

## 2026-12-07  T-35.b 去掉「泡泡人」光暈  [~]
- 做了什麼：person_on_camera 時人物外圍一圈淡色光暈＝相機遮罩比 AI 畫出來的人大，差的那圈露出生成背景。新增 `[cutout]`：`mask = "generated"`（預設）對**生成畫面**做人像分割，遮罩跟著 AI 畫的輪廓；`clean_plate = true` 背景改用場景沒人時的相機畫面（只在記憶體，不存檔，每 15 個空幀更新），真人不會從邊緣露出來。沒有空場景畫面前退回即時相機。
- 量測數字：Mac 測試通過（fake segmenter）。CUDA／實機待測。
- 下一輪注意事項：多一次 MediaPipe 分割（生成解析度，較小）。空場景畫面取自開場或沒人時；相機自動曝光會讓有人時亮度不同，建議 `[camera] manual_exposure = true`。相機被移動就要讓場景空一下重新取。只在 `follow_people` 關閉（V2 預設）時使用空場景背景。

## 2026-12-07  T-35.b 只生成人物（背景用現實／自訂）＋修 V2 殘影＋拿掉底部隊名條  [~]
- 做了什麼：
  - 殘影：V2 把 prepare 後最前面 3 幀永久當 attention sink（上游 `num_sink_tokens: 3`），只有 prepare 會清。我們熱身用黑幀且沒重新 prepare → sink 是黑幀＋開場內容，舊畫面一直混進來。改為熱身後重新 prepare；場景與 sink 幀差異（縮圖變化像素比例 > `v2_refresh_changed` 0.25）連續 3 個 chunk 時自動重新 prepare（最多每 `v2_refresh_min_s` 4 s 一次，期間畫面停在最後一張）。
  - 只生成人物：新主題模式 `person_on_camera`（生成人像貼回現實相機背景），`person_on_plate` 用自訂 background(_landscape).png。V2 路徑在有 cutout 主題時保留人像分割。V2 結果帶來源相機幀 id，booth 保留最近 48 幀 Conditioned，遮罩與背景取自同一幀，人移動時切邊不會錯位。三個示範主題改為 `person_on_camera`。
  - UI：示範主題的 overlay 拿掉底部隊名條（只留上方角框）。
- 量測數字：Mac 測試通過；GPU 上的 V2 數據（上一輪）：chunk 4 in → 4 out、260–290 ms/chunk、顯示 13–16 fps。
- 下一輪注意事項：人像分割會回到 CPU 負載（MediaPipe selfie）。現實背景是生成解析度的相機畫面放大，會比原相機糊；要清楚可再改成用原解析度相機幀。伺服器 log 的 `sink refreshes` 次數過多（站著不動也一直刷新）就調高 `v2_refresh_changed`。

## 2026-12-07  T-35.b V2 不再跟著人裁切放大  [~]
- 做了什麼：生成輸入原本是「所有人 bbox＋15% 邊界」的虛擬攝影機；人靠近時只框到頭肩，畫面放很大，且裁切框隨人移動。新增 `conditioning.follow_people`（auto/on/off），auto 在 V2 restyle 路徑固定用整個相機畫面。
- 量測數字：Mac 單元測試通過；CUDA 目視待測。
- 下一輪注意事項：固定全畫面後畫面大小取決於相機視角與站位；要更廣可換廣角鏡頭或站遠。要恢復跟拍設 `follow_people = "on"`。

## 2026-12-07  T-35.b 殘影：V2 輸入時間連續＋HUD 輸入小窗  [~]
- 做了什麼：(A) HUD 開啟時右上角顯示送進生成器的畫面（只顯示不存檔、照片不含），分辨逆光剪影與生成問題。(B) V2 改由 GPU 執行緒跑 chunk、`generate()` 不阻塞；相機幀依 PTS 以 min(v2_fps, 實測 GPU 速率) 等間隔取樣、chunk 取連續幀。同步版本在 chunk 執行期間 booth 會丟幀，送進 V2 的是「連續幾幀＋一大段跳格」，推測是殘影主因。沒有播放延遲：新解碼立即顯示、舊幀丟棄。
- 量測數字：Mac fake pipeline 測試通過；CUDA 待測。
- 下一輪注意事項：NVIDIA 上按 H 看右上小窗：小窗裡人就是暗的 → 逆光／曝光問題（`[camera] manual_exposure`、補光）；小窗正常但輸出暗糊 → 試 strength 0.85、`v2_use_taehv = false`、832×480。health 的 `gpu_fps` 是實際送進模型的速率。

## 2026-12-07  T-35.b 移除 V2 延遲播放  [~]
- 做了什麼：拿掉 `gen.v2_delay_s` 與背景 GPU 執行緒、hold 緩衝、播放節奏、PTS 降頻、取最新幀等延遲相關邏輯。V2 回到在 `generate()` 內同步跑 chunk，解碼幀立即顯示；新 chunk 解碼後丟掉上一個 chunk 未播完的幀。保留卡死偵測（`v2_stall_s`）、health 統計、warm-up 幀不播。設定檔仍有 `v2_delay_s` 時啟動會明確提示刪除。
- 量測數字：Mac fake pipeline 測試通過；CUDA 待測。
- 問題與處理：殘影仍在，延遲不是原因。下一步看 V2 本身（noise_scale／strength、KV cache）或 booth 合成。
- 下一輪注意事項：同步模式下一次 generate 要等一個 chunk，`[gen] timeout_ms` 要大於 chunk 時間（建議 3000～8000），否則 booth 會判定伺服器逾時。

## 2026-12-07  T-35.b booth 吃滿 CPU：安全分類器執行緒  [~]
- 做了什麼：`OnnxNsfwChecker` 的 ORT session 限 2 條 intra-op、1 條 inter-op、關閉 spinning（ORT 不看 OMP_NUM_THREADS，預設用全部核心且推論間空轉）。啟動時印出實際 provider（CUDA EP 載不到時會靜默退回 CPU）。
- 量測數字：Mac passthrough 1920×1080 booth 本身（不含真 vision）約 13 ms/幀，非吃滿 CPU 的主因。Windows 實測待做。
- 下一輪注意事項：Windows 啟動時看 `avb: safety classifier on ...`；若是 CPUExecutionProvider，裝 onnxruntime-gpu 與 cuDNN，或調高 `safety.every_n`。仍吃滿就用 `--hud` / `--log` 看 stages_ms，分辨是 vision（MediaPipe）還是 V2 server。

## 2026-12-07  T-35.b 橫式螢幕滿版  [~]
- 做了什麼：16:9 螢幕上 9:16 內容左右大黑邊，且 1280×720 相機在直式下只用中間一條（人被切在邊緣）。`config.nvidia.example.toml` 改成 display 1920×1080、gen 672×384。主題加選用的 `background_landscape.png`／`overlay_landscape.png`，compositor 在寬 > 高時使用；`tools/make_demo_themes.py` 產生三個示範主題的橫式素材（直式素材位元不變）。
- 量測數字：Mac passthrough 1920×1080 目視：滿版、底部隊名條與角框完整。`test_nvidia_example_config_is_valid` 改為檢查生成與顯示同方向，原本的失敗已修。
- 下一輪注意事項：Windows 上 `config.toml` 不會被 setup 覆蓋，要手動改 `[gen] width = 672, height = 384` 與 `[display] width = 1920, height = 1080`。上 9:16 LED 牆時改回 384×672／1080×1920。Wan 原生是 832×480 橫式，GPU 有餘裕可試。

## 2026-12-07  T-35.b V2 畫面停在第一次生成（卡死）＋降延遲  [~]
- 做了什麼：V2 不再無聲卡住。GPU 執行緒整圈包 try/except，不會死掉；已餵 chunk 卻 `gen.v2_stall_s`（3 s）沒輸出（例外、一直回 None、執行緒死）→ `generate()` 拋 `GenerationError` 並重設串流（re-prepare）。booth `GenWorker` 也攔非 GenerationError（之前會讓 worker 死掉、`latest()` 永遠同一張、看門狗不觸發）。`health()` 加 `chunks_in/out`、`none_chunks`、`chunk_errors`、`dropped_in`、`stall_resets`、`gpu_fps`、`last_output_age_s`。
- 效能：相機依 PTS 降頻到 `gen.v2_fps`（16），30 fps 相機約省一半 GPU 工作；GPU 落後時只取最新幀（舊輸入丟掉，不排隊，輸入緩衝上限從 hold+4·cs 降到 2·(cs+1)）；播放速度跟實測 GPU 速率，佇列超過 hold+cs 時加速 25% 追上；`v2_delay_s` 預設 1.0 → 0.5；warm-up 的黑幀不再播給客人看。
- 量測數字：Mac fake pipeline 測試通過；CUDA 實測待 NVIDIA。
- 下一輪注意事項：NVIDIA 上看 health：`stall_resets` 一直增加且 `none_chunks` 大 → 上游 `denoise_chunk` 一直回 None，試 `v2_mode = "single-wo"`；`chunk_errors` 大 → 看 `error`。跨機器 `transport = "raw"` 512×896 每幀約 1.4 MB 雙向，30 fps 接近 1 GbE 上限，跨機器請用 jpeg。`test_nvidia_example_config_is_valid` 還期待 512×896，但範例已改 384×672（34e2116），之前就失敗了。

## 2026-12-07  T-84 撤回角色圖路徑（D-35）  [x]
- 做了什麼：移除 D-33 `appearance=character` / `character.png` img2img 起點。生成一律用鏡頭畫面。示範主題改 `controls = []`、拿掉 pose ControlNet 表。`character.png` 刪除（真實球員照片，D-05）。SD1.5 StreamDiffusion 後端保留。
- 量測數字：Mac 上 theme / compositor / app（不含 slow）通過。`pytest -m "not slow"` 其餘失敗與本任務無關：MediaPipe 權重未下載、`config.nvidia.example.toml` 已是 384×672、`test_rss_is_sampled` 取樣 frame 61 vs 60。
- 下一輪注意事項：Windows `git pull` 後重開 A/B。V2 不吃 ControlNet，風格只看 prompt + `strength`。`config.toml` 的 `v2_delay_s` 若還是 2.0 請改 1.0。

## 2026-12-07  T-35.b V2 預設延遲改 1 s  [~]
- 做了什麼：`gen.v2_delay_s` 預設 2 → 1。實機 2 秒跟手太慢；1 秒仍走 GPU 執行緒，避免同步卡住。
- 量測數字：無（設定值）。
- 下一輪注意事項：Windows `config.toml` 若已寫 `v2_delay_s = 2.0` 要改成 `1.0` 並重開 A。

## 2026-12-07  T-35.b V2 restyle path：少跑視覺與限制執行緒  [~]
- 做了什麼：`restyle_path_enabled`（V2 本機或 `[server] generator = streamdiffusionv2`）。Booth 不載分割模型、不畫 pose map、DIS 關閉；推論長邊上限 640。`limit_cpu_threads(2)` 在 `avb` / `avb-server` 啟動時執行。nvidia 範本改 384×672、相機 720p、`safety.every_n = 8`。
- 量測數字：Mac 單元測試（pose-only 全 1 遮罩、DIS off identity、OMP env）。Windows CPU/RAM 待實機。
- 問題與處理：B 的 CPU 來自 MediaPipe+光流；A 的 RAM 是 WDDM 鏡顯存，要降 RAM 仍須改 `gen` 解析度（本機 `config.toml` 不進 git）。
- 下一輪注意事項：Windows `git pull` 後重開 A 與 B。若 `config.toml` 仍是 512×896，A RAM 不會降，請改 384×672。

## 2026-12-07  T-35.b V2 延遲緩衝 underrun 會定住角色  [~]
- 做了什麼：`delay_s>0` 時一旦開始播出，佇列低於 hold 仍繼續 pop。GPU 慢於 16 fps 時不再卡在第一張 restyle。
- 量測數字：Mac fake pipeline（單 chunk 亮度遞增，hold 以下仍會換幀）。
- 問題與處理：原本 `len(_out) > hold` 當硬下限，4090 上 512×896 產能低於播放速率就整段定格。
- 下一輪注意事項：NVIDIA `git pull` 後只重開 A。

## 2026-12-07  T-35.b V2 播出延遲（GPU 執行緒）  [~]
- 做了什麼：`gen.v2_delay_s` 預設 2 秒。>0 時獨立 GPU 執行緒消化 chunk，`generate()` 只進佇列並以 `delay_s × fps` 幀緩衝再播（約 16 fps 步進）。輸入過長丟最舊幀；輸出過長時 worker 背壓。`v2_delay_s = 0` 維持同步路徑。D-34 已補這條。
- 量測數字：Mac 上 fake pipeline（慢 chunk 不擋 generate；hold 滿才出 restyle）。CUDA fps / 實機延遲待 NVIDIA。
- 問題與處理：Windows 沒有 triton 仍然較慢；延遲換的是 GPU 利用率與「準備中」誤判，不是模型本身變快。
- 下一輪注意事項：NVIDIA 上 `git pull` 後重開 **A**（設定在載模時讀）。`config.toml` 可加 `v2_delay_s = 2.0`（預設已是 2）。看 HUD fps 與動作是否晚約 2 秒。

## 2026-12-07  T-35.b StreamDiffusionV2 轉接器  [~]
- 做了什麼：`StreamDiffusionV2Generator`（`src/avb/gen/streamdiffusion_v2.py`）。booth 仍是逐幀；V2 以 chunk 跑，未滿 chunk 沿用上一張解碼。`create_generator("streamdiffusionv2")`，不包相似度過濾。`theme.strength` 對到 `noise_scale`。pose ControlNet 不送進 V2。D-34：僅內部原型，CausVid 商用疑慮仍在。
- 量測數字：Mac 上 fake pipeline 單元測試。CUDA fps / flicker 待 NVIDIA（Linux）裝獨立 venv 後量。
- 問題與處理：V2 與 SD1.5 extra 的 numpy/diffusers 衝突，不進 `uv.lock`。第一個 chunk 有數幀延遲。官方解析度是 512² / 832×480，直式 512×896 可能 OOM。
- 下一輪注意事項：NVIDIA 上照 `docs/CUDA_SETUP.md` 的 V2 節裝權重，`run_booth.py --server-generator streamdiffusionv2 -- --hud`。把 fps、延遲、臉是否可辨寫回 PROGRESS。

## 2026-12-07  T-84 角色圖當 img2img 起點  [ ]
- 做了什麼：主題 `generation.appearance = "character"`（D-33）。`BoothApp._gen_init` 把 `character.png` cover 縮放到生成解析度當 `GenRequest.image`；Conditioning 的鏡頭裁切仍給 pose／遮罩／時間穩定。Canny 與 character 互斥。示範主題維持 camera。
- 量測數字：Mac 上 `ruff` + `check_licenses` 通過；`pytest -m "not slow"` 373 passed（`test_bench_pipeline` 因本機沒下載 MediaPipe 權重失敗，與本任務無關）。CUDA 目視待 NVIDIA。
- 問題與處理：這不是 Animate Anyone。角色圖靜止 + pose ControlNet，姿態對齊有上限。合成仍用鏡頭人像遮罩，體型差太多時邊緣會不齊。
- 下一輪注意事項：Windows 測之前把自創 `character.png` 放進主題資料夾，`appearance = "character"`，`controls = ["pose"]`。NVIDIA 修正已在 main（`37318e4`），這條在 `feat/character-appearance`。

## 待人工處理
- [ ] 開發機：專案在 iCloud 同步的 Desktop，會干擾 `.venv`（見 T-11 紀錄）。建議移到非同步資料夾，並升級 uv（目前 0.6.8）
- [ ] NVIDIA 主機（Windows）：`git clone` 後執行 `powershell -ExecutionPolicy Bypass -File scripts\setup_nvidia.ps1`，doctor 顯示 READY 後執行 `uv run --no-sync python tools/run_booth.py`（詳見 `docs/CUDA_SETUP.md`）。接著跑 `uv run --no-sync pytest -q -m cuda` 與下方「待 CUDA 量測」各項
- [ ] T-14：錄製真人 fixtures。工具已完成：照 `fixtures/README.md` 取得同意書，執行 `tools/record_fixture.py`
- [ ] 主題美術：自創隊伍、背景圖、疊加框

## 待人工決定
- T-22 裁切框抖動的驗收是用「相鄰幀位移標準差」計算，這會把真實的鏡頭移動也算進去。approach 情境在 bbox 雜訊 σ=3 px 時降幅 66%（雜訊已經完全去除，剩下是跟隨走近的人的必要運動；σ≥5 px 時 ≥ 70%）。其他 3 個情境都 ≥ 78%。如果要求每個情境在 σ=3 px 都 ≥ 70%，代價是裁切框延遲更大（走近的人可能被切到）。建議維持現狀，或把指標改成「相對於無雜訊路徑的抖動」。
- OpenCV wheel 內含 FFmpeg（LGPL-2.1，動態函式庫）。一般可以商用，但散布產品時要附 LGPL 聲明與取得原始碼的方式；已列入 `docs/COMPLIANCE.md` 第 5 節，請法務確認。
- T-81 記憶體量法：驗收的「記憶體成長」改用實際佔用量（macOS phys_footprint）判定，不用 RSS，理由見 T-81 紀錄與 D-30。若仍要求用 RSS 計算，Mac 上幾乎不可能達標（freed 頁面不會立刻從 RSS 扣除），只能在 Linux / Windows 實機量。
- NVIDIA 主機上 cuda-python、TensorRT 的授權條款（D-20、D-32），以及在場地使用條款中寫入 OpenRAIL 使用限制（D-06 前提 2）。
- D-09 拍照分享方式
- **StreamDiffusionV2 商用**：T-35.b 原型已接（D-34），法務仍需對 CausVid CC-BY-NC-SA 拍板後才能上正式現場。
- T-33「切換 ≤ 1 s」：只改 prompt、強度、權重時是熱更新，很快。換 LoRA 或 ControlNet 組合要重建管線，實機預計要數秒，期間舊主題照常輸出。若要求新主題 1 s 內生效，可以把常用主題預先載入顯存（會佔更多 VRAM）。請決定驗收以「輸出不中斷」或「新主題生效」計。

## 待人工確認（[HUMAN]）
- T-81：在 NVIDIA 主機上用 `avb-server --supervise` 連續跑 4 小時（`tools/soak.py --minutes 240 --generator remote://…`），記錄記憶體成長、顯存，以及崩潰後恢復的時間
- T-70：用實機生成結果（球衣主題）調整 `safety.threshold`。模型偏嚴格，露肩或大面積皮膚也可能被擋；被擋太多時再調高
- T-12：真人 fixture 上的 MediaPipe 推論（等 T-14）
- T-52：真人錄影的端到端（`tests/test_app.py::test_cli_headless_on_real_fixtures`，等 T-14）
- T-51：TouchDesigner 能收到畫面。Windows 用 `uv pip install SpoutGL`，再執行 `avb --output spout`；macOS 用 `uv pip install syphon-python`，再執行 `--output syphon`；NDI 需要先安裝 NDI Runtime 和 `ndi-python`，再執行 `--output ndi`。實機視窗輸出（全螢幕、第二螢幕、旋轉）也要看過一次

## 待 CUDA 量測
（loop 在 Mac 上完成、但需要 NVIDIA 驗證的項目列在這裡）
- T-80：`uv run --no-sync python tools/bench.py --stages pipeline --pipeline-generator streamdiffusion`（預設就是 D-06 核准的模型），把印出的表格貼進 PROGRESS。檢查生成 ≥ 20 fps、延遲 p50 ≤ 150 ms、輸出 ≥ 30 fps；不符合時依報告列出的瓶頸拆出優化任務
- T-70：安裝 `onnxruntime-gpu`（取代 onnxruntime）後，量 NSFW 分類器每次檢查的延遲。若 < 10 ms，即時模式可以改成每幀同步檢查（D-27）
- T-31：先照 `docs/CUDA_SETUP.md` 安裝，再跑 `make test-cuda`（img2img 輸出合理、同 seed 可重現）
- T-42：`tests/test_temporal.py::test_cuda_real_generation_flicker_reduced_40pct`（真實生成的 flicker 降低 ≥ 40%），結果寫入 PROGRESS
- T-34：`AVB_BENCH_MODEL=<候選模型> AVB_BENCH_CONTROLNETS=<openpose 模型>,<canny 模型> make bench`，把 `reports/bench_gen.json` 印出的表格貼進 PROGRESS；`make test-cuda` 跑 ≥ 20 fps 驗收
- T-33：`tests/test_controlnet.py` 的 cuda 測試（換主題不中斷且 ≤ 1 s；有 ControlNet 時姿態誤差較低，後者另需 T-14 真人錄影）。也要實測換 LoRA 背景重建時，兩條管線同時佔用的顯存
- T-32：`avb-server --generator streamdiffusion --trt` 啟動兩次，看第二次沒有重建引擎（`models/trt/<模型>_<寬>x<高>/` 的檔案時間不變）；`tests/test_similarity.py` 的兩個 cuda 測試（暖機後第一幀 < 3 倍平均；靜止場景略過比例 > 50%）

---

## 2026-12-07  Loop 總結（LOOP_DONE）
- **狀態**：PLAN 中所有非 [HUMAN] 任務都已是 `[x]` 或 `[~]`。唯一剩下的 `[ ]` 是 T-54 [HUMAN] 實機整合。
- **已完成**：
  - 核心：相機、vision、追蹤、遮罩、conditioning。
  - 生成：Passthrough、StreamDiffusion 後端、ControlNet、TensorRT 快取、相似度過濾、遠端伺服器。
  - 時間穩定與合成；主題系統；狀態機與 UI；拍照（同意、保存期限）；輸出（視窗、檔案、Spout / Syphon / NDI）。
  - 內容安全；合規文件；benchmark；穩定性與 soak。
  - D-06 主線落地，以及 NVIDIA 主機一鍵安裝。
- **Mac 實測**：Passthrough、相機 1080p 時輸出 30 fps，延遲 p50 64 ms；30 分鐘記憶體成長 0.79%；生成程序崩潰後約 1.5 秒回到 IDLE。
- **`[~]` 的原因**：都在等 NVIDIA 實機量測（「待 CUDA 量測」）或真人錄影 T-14（「待人工確認」）。
- **下一步（人工）**：
  1. 在 NVIDIA 電腦上 `git clone`，執行 `scripts\setup_nvidia.ps1`。
  2. 執行 `uv run --no-sync python tools/run_booth.py`，看到真實生成畫面。
  3. 跑 `pytest -m cuda` 與 bench，把數字貼回 PROGRESS。
  4. 處理「待人工決定」的各項：D-09 分享方式、法務確認、主題美術、T-14 錄影。

## 2026-12-07  T-83 D-06 核准後的 NVIDIA 主機就緒  [~]
- 做了什麼：
  - **D-06 主線核准（2026-12-06 人工）**：SD1.5、LCM-LoRA、ControlNet v1.1 openpose / canny、TAESD 設為 `GenConfig` 預設（manifest id）；depth 維持關閉。
    - manifest 鎖定 HF revision，每個檔案都有 sha256 / git-blob sha1。
    - SD1.5 只抓 safetensors 全精度檔，不抓 `.ckpt` / `.bin` / fp16 variant。
    - 下載時就把 `safety_checker` 從 model_index.json 移除（內容安全由 T-70 負責）。
  - **模型解析**：`core/models.resolve_model_ref`。StreamDiffusion 後端建管線時，把基底模型、LoRA、VAE、ControlNet 的 manifest id 換成 `models/hf/<id>`；未下載時回報 GenerationError，訊息附上 `fetch_models.py --generation`。`create_generator` 新增 `models_dir`。
  - **`fetch_models.py`**：
    - 新增 HF 快照下載：逐檔下載，驗證大小與雜湊。
    - `--generation` 才會下載生成權重，約 7.3 GB。
    - `--verify` 重新驗證雜湊。
  - **NVIDIA 主機**：
    - 安裝腳本：`scripts/setup_nvidia.ps1` / `.sh`。
    - `requirements-nvidia.txt`：排除 insightface、diffusers-ipadapter、controlnet-aux。
    - 範例設定：`config.nvidia.example.toml`。
    - 環境檢查：`tools/doctor.py`。
    - 啟動器：`tools/run_booth.py`，以 supervisor 執行 server，再用 `remote://` 啟動 booth。
    - `docs/CUDA_SETUP.md` 改寫成 Windows 快速開始。
  - CUDA 測試改用 `approved_config()`，也就是核准的本地模型。
  - D-06 狀態改為已核准；新增 D-31、D-32；COMPLIANCE 第 5 節更新；T-30 標為 `[x]`。
- 量測數字：Mac 上 `run_booth.py --server-generator passthrough` 可正常啟動與結束，不留殘餘程序；doctor 在 Mac 上正確列出缺少的生成權重與修正指令。
- 問題與處理：
  - Daydream 分支的依賴含 insightface（D-04 禁用），所以用 `--no-deps` 安裝，再加上自己整理的依賴清單。
  - 它的 install-tensorrt 會呼叫 uv venv 裡沒有的 `python -m pip`，所以 TensorRT 改由腳本用 `uv pip` 安裝。
- 下一輪注意事項：`[CUDA][HUMAN]` 在 NVIDIA 主機上跑安裝腳本、doctor、`pytest -m cuda`，看到真實生成畫面後，再把 T-83 標為 `[x]`。第一次執行時要留意 diffusers 分支載入本地 SD1.5 資料夾是否正常（沒有 fp16 variant，會用全精度檔再轉 fp16）。

## 2026-12-07  T-82 vision 在 1080p 相機輸入下的效能  [~]
- 做了什麼：
  - MediaPipe 推論改在長邊 960 的縮小影像上做（`vision.infer_max_side`，0 表示不縮小）；landmark 本來就是正規化座標，直接套回原尺寸。
  - 分割在獨立執行緒中和 pose 並行；遮罩最後才放大到原尺寸。
  - 互動區遮罩改用快取。
- 量測數字（M4，Passthrough，相機 1920×1080@30）：
  - vision p50 從 40.6 ms 降到 **20.9 ms**；主執行緒合計 30.4 ms。
  - **輸出 30.0 fps** ✅（原本 24.2）。
  - 端到端延遲 p50 從 93 ms 降到 64 ms。
  - 30 分鐘 soak 也維持 30.0 fps。
- 驗收：
  - 用解析度無關的假模型比較縮小前後：landmark 誤差 < 2 px，IoU ≥ 0.97。
  - 真 MediaPipe 在合成影像上的軟遮罩，平均絕對差 < 0.01。
  - 既有的 vision 測試全部通過。
  - 真人 fixture 上的 IoU ≥ 0.97 測試已寫好，需要 T-14 錄影（[HUMAN]），所以標成 `[~]`。
- 問題與處理：合成影像上真 MediaPipe 的 IoU 意義不大（邊界的小碎片會主導結果），改用軟遮罩差異來檢查；IoU 留給真人錄影。
- 下一輪注意事項：T-14 錄影完成後，跑 `tests/test_vision_perf.py` 的 real fixture 測試。

## 2026-12-06  T-81 穩定性  [~]
- 做了什麼：
  - **生成程序 watchdog**：`avb-server --supervise`（`gen/supervisor.py`）。子程序結束，或 `--hang-s` 內沒有回應健康檢查，就殺掉並重啟，重啟間隔退避。
  - **booth 端偵測**：
    - 即時模式下單次生成超過 `gen.watchdog_s`（5 秒）就進 MAINTENANCE。
    - worker 的錯誤會保留到主迴圈取走為止。
    - IDLE 時每 2 秒檢查一次生成器健康；MAINTENANCE 時每秒最多檢查 4 次。
    - RemoteGenerator 加上執行緒鎖。
  - **顯存不足降級**：`gen/degrade.py`，三級降級並重試同一幀。StreamDiffusion 後端新增 `load_theme_low_memory`，先釋放舊管線再建新的。
  - **相機斷線**：`ReconnectingSource` 自動重連。斷線期間每 0.5 秒輸出一張待機畫面，加上「相機重新連線中」。結束程式時會中斷重連。
  - **記憶體**：每 30 幀在 log 記錄一次 RSS（psutil）；新增長時間測試工具 `tools/soak.py`，測試中每 20 秒換一次主題。
  - 新增 `NullOutput`，以及 `BoothApp.request_theme_step`（可從其他執行緒安全地要求換主題）。
- 量測數字（M4）：
  - 崩潰恢復（Passthrough server 被 SIGKILL，1.5 秒後重啟）：崩潰 → MAINTENANCE 約 0.5 秒（等於 client 的逾時）→ IDLE 約 1.5 秒，驗收要求 10 秒內。
  - `avb-server --supervise` 手動測試：殺掉子程序後 0.5 秒重啟；收到 SIGTERM 後不留殘餘程序。
  - 30 分鐘 soak（Passthrough、相機 1920×1080@30、真 MediaPipe、每 20 秒換主題，共 89 次）：54000 幀、30.0 fps。
    - 實際佔用記憶體（phys_footprint）從 271.3 MB 到 273.4 MB，**成長 0.79%**，驗收 < 5% ✅。
    - 同一次的 RSS 從 1023 MB 到 1380 MB（+34.9%），原因見下方。
- 問題與處理：
  - server 重啟快於 client 逾時時，ZeroMQ 會自動重連，請求照樣成功，崩潰完全不會被看到，畫面只停頓一下。這是可以接受的行為，測試改用 1.5 秒重啟延遲，確定走到恢復流程。
  - 原本 worker 下一次成功會立刻清掉錯誤，主迴圈可能讀不到。已改成錯誤保留到主迴圈取走為止。
  - 原本只在生成時才會碰到生成器，待機時 server 崩潰不會被發現。已加上待機健康檢查。
  - **第一次 30 分鐘 soak 用 RSS 判定，成長 27%，沒過。** 拆解過程：
    - tracemalloc：Python 物件持平（57 → 49 MB）。
    - 只跑 vision：持平。
    - 分別把 temporal、compositor、UI、生成換成空實作：每一種都還是成長，表示不是哪個元件在洩漏。
    - `vmmap`：RSS 1.4 GB 裡約 790 MB 是 MALLOC_MEDIUM 已釋放、標成 reusable（MADV_FREE）的頁面，physical footprint 只有約 270 MB。
    - 結論：macOS 在系統需要之前，不會從 RSS 扣掉這些頁面。改用 `mem_mb()` 判定（macOS 用 phys_footprint，Windows 用 private bytes，Linux 用 RSS），RSS 照樣記錄在 log 與報告裡（D-30）。5% 門檻沒有改。
    - 已加上測試：配置 256 MB 時 mem_mb 上升，釋放後回落。
- 下一輪注意事項：實機連續 4 小時（[HUMAN][CUDA]）用 `tools/soak.py --minutes 240 --generator remote://...`；真實 StreamDiffusion server 重啟要載入模型，要實測從崩潰到回到 IDLE 的時間。

## 2026-12-06  T-80 全流程 benchmark  [~]
- 做了什麼：
  - `tools/bench.py` 新增 pipeline 階段（`make bench` 預設包含），寫出 `reports/bench_pipeline.json` 與表格：
    - 600 幀，`LoopSource` 以 30 fps 送幀並放大到相機解析度。
    - 即時模式，`force_live`，`null` 輸出。
    - 報告內容：各階段 p50/p95、生成器本身耗時、端到端延遲、輸出與生成 fps、丟幀數、顯存峰值、SPEC 1 目標與瓶頸。
    - 參數：`--pipeline-generator` 可選 passthrough、streamdiffusion、remote://；streamdiffusion 沿用 `--gen-*` 參數。
  - `BoothApp` 每幀 log 新增 `latency_ms`（來源交出 → 該幀的生成結果輸出）。
  - 新增 `NullOutput`（`--output null`）；`from_config` 可指定 source。
- 量測數字（M4，Passthrough，相機 1920×1080@30 → 生成 512×896 → 輸出 1080×1920）：

  | 階段 | p50 ms | p95 ms |
  |---|---|---|
  | vision（獨立執行緒） | 40.6 | 43.4 |
  | conditioning | 1.3 | 2.0 |
  | temporal | 6.6 | 8.5 |
  | composite | 1.8 | 5.3 |
  | 主執行緒合計（含 vision） | 51.2 | 56.8 |
  | 端到端延遲 | 93.1 | 100.9 |

  輸出 24.2 fps，**未達 30 fps**。瓶頸是 vision：1080p 輸入時 40 ms，T-52 用 640×360 量時是 26 ms。
- 問題與處理：拆出優化任務 T-82（vision 在縮小的影像上推論）。
- 下一輪注意事項：CUDA 數字要在 NVIDIA 主機上跑（見「待 CUDA 量測」）。

## 2026-12-06  T-71 合規檢查清單  [x]
- 做了什麼：
  - 新增 `docs/COMPLIANCE.md`，章節依序為：
    1. 影像處理與保存期限總表
    2. 現場告示範本與畫面同意文字（中英）
    3. 每個主題的品牌與肖像人工檢查清單
    4. 內容安全
    5. 第三方授權重點（FFmpeg LGPL、TensorRT、NDI、D-06、V2）
    6. 模型授權清單（自動產生）
    7. 上線前檢查表
  - `tools/check_licenses.py` 新增：
    - `--models-md`：印出模型授權表。
    - `--embed`：把表寫進文件的標記區塊。
    - 一般執行時會檢查文件中的表與 manifest 是否一致。
  - 修正過期的 `config.example.toml`：原本主題寫 "default"（不存在），生成尺寸 512×512 會被比例檢查擋下；並加上 `[photo]`、`[safety]` 範例。這項修正和 T-70 一起 commit。
- 驗收：
  - `tests/test_compliance.py` 涵蓋：表格列出每個 manifest 項目，含授權、檔案、核准狀態；`|` 有跳脫；embed 可重複執行；manifest 變更後未重新產生會讓檢查失敗；CLI 能寫入文件。
  - 真實文件已同步、必要章節齊全，同意文字與 `ui.py` 中英文一致。
- 下一輪注意事項：修改 manifest 後要執行 `uv run python tools/check_licenses.py --embed`；修改畫面文字時同步更新 COMPLIANCE 2.2。

## 2026-12-06  T-70 內容安全  [x]
- 做了什麼：
  - `booth/safety.py`：
    - `SafetyGate` 有兩種模式：inline 每幀檢查；背景模式由 worker 檢查最新一幀。
    - 判定不安全後，之後 `hold_frames` 幀繼續擋，避免分數在門檻附近跳動時閃出畫面。
    - 一律 fail closed（分類器出錯當作不安全）。
    - `OnnxNsfwChecker` 的前處理等同 ViTImageProcessor；`create_gate` 依設定建立 gate。
  - `BoothApp` 在時間混合之前把關：不安全的幀改用相機裁切圖，走正常合成路徑（會套主題調色），並清空時間混合的歷史。
  - log 記錄 `safety` / `safety_score` / `stages_ms.safety`；HUD 會顯示 BLOCKED。
  - 新增設定 `[safety]`（checker / model / threshold / hold_frames / every_n）。
  - manifest 新增 `nsfw-vit-int8`，`fetch_models.py` 會下載。
  - 新增依賴 onnxruntime。它的 3.10 wheel 只到 1.23，所以依 Python 版本分別設上下限。
  - 授權政策 allow 加上 "3-Clause BSD License"（protobuf 的 classifier 寫法，等同 BSD-3）。
- 量測數字（M4）：
  - 分類器 int8 在 CPU 上 73 ms / 次；CoreML 292 ms（較慢，不使用）。
  - 無害圖分數：灰圖 0.147；3 個主題預覽圖 0.011–0.014；合成人形 0.029–0.039。門檻 0.6。
- 驗收：不安全影像用合成替身（洋紅色整張圖）加上腳本化的檢查器，repo 裡沒有任何不當影像。`tests/test_safety.py` 驗證了：
  - 被擋的幀與 hold 幀都有 log。
  - 替身圖從未進入時間混合，也沒有出現在任何輸出幀。
  - 替換畫面正是相機裁切圖。
  - 檢查期間沒有呼叫任何寫檔：攔截了 open 寫入模式、cv2.imwrite、Path.write_bytes、PhotoStore.save。
  - 背景模式不阻塞主迴圈；fail closed；config 驗證。
  - 真分類器在無害圖上的分數低於門檻（slow 測試，模型存在時執行）。
- 問題與處理：T-03 的 `test_real_manifest_is_complete` 原本假設可下載的權重都在 `mediapipe/`，這不是 T-03 的驗收條件，而是「生成權重在 D-06 核准前不可下載」的防護。改成：可下載的項目必須 `approved=true`，且資料夾限定 `mediapipe/`、`safety/`，原本的防護意圖不變。
- 下一輪注意事項：門檻要用實機生成結果調整（模型卡說它在生成圖上偏嚴格）；在 NVIDIA 主機量 onnxruntime-gpu 的延遲，夠快的話即時模式也改成每幀同步檢查。

## 2026-12-06  T-62 品質評估面板  [x]
- 做了什麼：
  - `tools/eval_panel.py`：對一段影片產出三欄並排影片（輸入裁切 ｜ 原始生成 ｜ 時間穩定後），以及 `index.html`（平均值表、各指標逐幀 SVG 折線）和 `metrics.json`。輸出放在 `reports/eval/…`（git-ignored）。
  - vision：合成 fixture 自動使用真值；真人影片使用 MediaPipe。
  - `booth/metrics.py` 新增 `face_geometry` / `identity_proxy`：從 MediaPipe 臉部 478 點算 5 個不受平移、旋轉、縮放影響的比例（眼距 / 臉寬、鼻長 / 臉高、嘴寬 / 臉寬、眼到嘴 / 臉高、臉寬 / 臉高），取相對差異的平均。這是代理指標，不是人臉辨識，不用 InsightFace。輸入、原始生成、處理後三路各用一個 Face Landmarker（VIDEO 模式有狀態）。
- 測試：
  - 指標已知值：
    - 臉部比例 [0.5, 0.25, 0.375, 0.4, 0.8]。
    - 相似變換後差異 0；眼距 +20% 時 identity_proxy = 0.04。
    - 整體差 10 時 flicker 和 warp_error 都是 10。
  - 合成 fixture 跑 30 幀：網頁、JSON、影片都產出（幀數、三欄尺寸正確）；幾何假人沒有臉，所以 identity 為空。
  - CLI。
  - `make check` 320 passed、9 skipped。
- 問題與處理：
  - 直式 9:16 裁切套在橫式 640×360 的合成影片上只有 202 px 寬，前段兩人都在裁切框外，遮罩是空的。這是合成影片和直式輸出不匹配，不是 bug；測試改用和影片相同的橫式生成尺寸。
  - 沒有加雜訊時，Passthrough 本身幾乎不閃，穩定後的 flicker 不一定更低；flicker 降幅的驗收屬於 T-42（有加雜訊）。
- 人工事項：真人錄影（T-14）到位後，用面板比較各主題的 strength 等參數；identity_proxy 要搭配人工評估。

## 2026-12-06  T-61 分享模式  [x]
- 做了什麼：
  - `booth/share.py` 的 `ShareServer`：標準庫 `ThreadingHTTPServer`。
    - 只提供兩種網址：`/p/<token>`（照片頁 + 下載連結）和 `/p/<token>.jpg`。
    - 其餘路徑、未知 token、過期照片一律回 404；不列目錄，路徑用正規表示式嚴格比對，不可能跳脫到其他檔案。
    - 回應標頭：`no-store`、`no-referrer`、`nosniff`、`X-Frame-Options: DENY`，頁面設 `noindex`。
    - 不記錄存取 log，避免 token 外洩。
    - 本機區網 IP 用 UDP connect 取得路由，不會送出任何封包；也可以用 `photo.share_host` 指定。
  - QR code 用 OpenCV 內建的 `QRCodeEncoder`，不新增依賴。
  - SHARE 畫面：
    - lan_qr：顯示 QR code 和「N 小時內有效」。
    - display_only：顯示「僅顯示，不會儲存」。
  - 新增 config：`photo.share_bind`、`share_port`（8765）、`share_host`。只有 `share_mode = "lan_qr"` 時才會建立伺服器；BoothApp 關閉時一併停止。
- 測試（真的 HTTP 伺服器，綁 127.0.0.1）：
  - 有效連結回傳頁面與 JPEG，標頭正確。
  - 7 種非法或猜測路徑都回 404；照片過期（假時鐘）後，頁面和圖片立刻回 404，不用等清除程序。
  - QR 解碼結果等於連結；畫面上的 QR 可以解碼；display_only 畫面沒有 QR。
  - app 走完 lan_qr 流程，SHARE 畫面的 QR 指向剛存的照片。
  - `make check` 315 passed、9 skipped。
- 問題與處理：commit 前的 `make check | tail` 把失敗的結束碼吃掉了，T-53 的 SHARE 文字測試（舊預期只有標題）沒擋下來。已補上 commit 修正預期（新增的第二行是 T-61 的設計），之後改用結束碼判斷是否通過。
- 注意（D-09 待人工決定）：這是區網上的 HTTP，token 讓連結無法被猜到，但同一網路上看到連結的人在到期前都能開啟。若要對外分享（雲端、簡訊、email），需要人工決定方式與隱私條款。

## 2026-12-06  T-60 拍照流程  [x]
- 做了什麼：
  - `booth/photo.py` 的 `PhotoStore`。
    - 檔名是 `<到期 unix 秒>_<token>.jpg`：到期時間就在檔名裡，清除不需要索引檔，重開機也能照常清除。
    - token 是 128 bit 隨機值，之後也作為分享連結的金鑰，所以不寫進 log。
    - 先寫 `.part` 再原子性改名，避免提供寫到一半的檔案。
    - `save(frame, consent=True)` 若沒有明確同意會直接拒絕；`get(token)` 只回傳未過期的照片（比對時用 constant-time compare）；`purge()` 刪除過期檔和殘留的 `.part`。
  - 整合進 `BoothApp`。
    - 狀態機出現 CONSENT→COUNTDOWN（同意）時才記下同意；拒絕、逾時、離開或進入 MAINTENANCE 都會清除。
    - 擷取的是當幀不含 UI 的合成圖，存檔後立刻清除同意紀錄。
    - 啟動時和每 60 s 清除一次過期照片。
    - log 只記錄 `photo: saved | display_only` 和到期時間，不記錄 token。
  - `share_mode = "display_only"`（預設，因為 D-09 未定）：拍照只在 SHARE 畫面顯示，**永遠不存**。`lan_qr` 才建立 PhotoStore。
- 測試：
  - 攔截檔案系統（`open`、`os.open`、`cv2.imwrite`、`Path.write_bytes`、`Path.replace`）：逾時、拒絕、沒有要求拍照三種情況都沒有任何寫入，連 photos 資料夾都不會建立。
  - 同意後只寫入 photos 資料夾、只有一張；內容等於不含 UI 的擷取圖（JPEG 誤差 < 3）；到期 = 拍攝時間 + 24 h。
  - display_only 模式即使同意也不寫入。
  - 假時鐘：剛好 24 h 到期、逐張清除。
  - app 會自動清除前次留下的過期照片；token 隨機且無法猜測。
  - `make check` 310 passed、9 skipped。
- 下一輪注意事項：T-61 的區網網頁用 `PhotoStore.get(token)`；SHARE 畫面顯示 QR code（`last_photo.token`）。

## 2026-12-06  T-53 UI 疊加層與 HUD  [x]
- 做了什麼：
  - `booth/ui.py` 的 `UIOverlay`：依狀態顯示 UI。
    - IDLE：標題與提示。
    - LIVE：主題名稱與手勢提示（`ui.hints`）。
    - CONSENT：用途、保存時數、剩餘秒數。
    - COUNTDOWN：大數字。
    - CAPTURE：閃光。
    - SHARE：「拍好了」。
    - MAINTENANCE：「準備中」。
  - 文字圖層依內容快取，每幀只混合有內容的列（1080×1920 不到 5 ms）。
  - 中文用 Pillow 搭配 CJK 字型：`ui.font`，否則依序找 `assets/fonts/`、系統字型（macOS STHeiti / PingFang、Linux Noto CJK、Windows 微軟正黑體）。不隨專案附字型；找不到字型就自動改顯示英文，不會出現方框亂碼。
  - HUD：操作人員用 H 鍵切換。內容來自上一幀的 log 紀錄，所以數字和 JSON log 完全相同（當前幀寫出前耗時還不完整）；閃光幀也會畫。
  - 整合進 `BoothApp`：UI 只畫在送往螢幕輸出的複本上。`last_frame` 和拍照擷取（改成在當幀合成完成後擷取）都不含 UI。headless 預設不畫 UI。
  - 新增 config `[ui]`：language（zh-TW / en）、font、hints；Pillow 改列為直接依賴（MIT-CMU，已在允許清單）。
- 測試：
  - 同一段流程分別開、關 UI 跑兩次：擷取圖和沒有 UI 的那一幀逐位元相同；螢幕在那一幀是閃光；有 UI 的狀態，螢幕畫面都和原圖不同。
  - HUD 每一幀的文字 = `hud_lines(上一幀 log)`，第 0 幀沒有 HUD。
  - H 鍵切換；各狀態文字（保存時數、倒數 3 / 2 / 1）；圖層快取與速度；字型與語言退回。
  - `make check` 302 passed、9 skipped。
- 量測：中文 UI 已實際算繪 1080×1920 並目視確認可讀。
- 下一輪注意事項：T-54 是 [HUMAN]，跳過；下一個是 M6 拍照（T-60）。

## 2026-12-06  T-52 Headless 端到端  [x]
- 做了什麼：
  - `booth/app.py` 的 `BoothApp`：source → vision → 狀態機 → conditioning → 生成 → 時間穩定 → 合成 → 輸出，每幀寫一行 JSON log。
    - 每行內容：frame_id、時間戳、狀態、人數、主題、各階段耗時、生成延遲、是否略過，以及轉移與 Action。
    - log 只有數字；拍照擷取只留在記憶體（`last_capture`），存檔是 T-60。
  - 執行緒：
    - 讀取 + MediaPipe 在獨立執行緒，透過大小 2 的佇列交給主執行緒，所以第 t+1 幀的 vision 和第 t 幀的其他工作同時進行。
    - `--sync`：佇列阻塞、不丟幀、生成同步執行，結果可重現。
    - 即時模式：佇列滿時丟最舊的幀；生成交給 `GenWorker`，只保留最新請求。合成時用「那個請求」的 conditioning（遮罩、輸入），遮罩一定對得上生成圖。
  - 依 Action 執行：換主題（generator.load_theme、compositor、conditioner controls、穩定器 reset）、拍照擷取、重置時間穩定。
  - 主題的 tint 只交給合成器處理，送給生成器時歸零，避免 Passthrough 調色兩次。
  - IDLE 顯示主題的空場景（`Compositor.compose_empty`，有快取），不跑生成；MAINTENANCE 顯示黑畫面（文字是 T-53），並定期用 health() 探測，恢復後回到 IDLE。
  - CLI：`avb --source … --generator passthrough --output file:out.mp4 --headless --sync` 可以跑了。新增 `--log`（headless 預設 `reports/avb_log.jsonl`）和 `--max-frames`。結束時印出摘要 JSON（幀數、fps、各階段平均、狀態歷史）。
  - `tools/fixture_vision.py`：用合成 fixture 的真值框和遮罩取代 MediaPipe（MediaPipe 偵測不到幾何假人），測試才能跑到 LIVE、拍照、維護等流程。
  - `make bench` 新增 `e2e` 階段。
- 量測（M4，Passthrough，真 MediaPipe，1080×1920 輸出、512×896 生成，每幀強制走生成路徑）：**37.8 fps**。各階段平均：vision 26.0 ms（在獨立執行緒）、temporal 6.5、composite 2.4、generate 1.3、output（mp4 編碼）3.5、conditioning 0.7 ms。瓶頸是 vision 的分割模型。
- 測試：
  - 3 個合成情境：輸入幀數 = 輸出幀數 = log 行數；每行都有各階段耗時，LIVE 幀包含生成相關階段。
  - 人走光後回 IDLE，IDLE 不生成。
  - 腳本化手勢走完拍照流程，硬碟上只有 log 和輸出影片。
  - 生成器當掉 → MAINTENANCE → 恢復，輸出不中斷。
  - 按鍵換主題，生成器收到的 tint 都是 0。
  - 即時模式非同步生成，生成幀號 ≤ 當前幀。
  - CLI 搭配真 MediaPipe（slow）；Passthrough 管線 ≥ 30 fps（slow）；真人 fixture 等 T-14。
  - `make check` 296 passed、9 skipped。
- 下一輪注意事項：
  - T-53 的 UI 疊加層只能加在送給 output 的那份畫面；`last_frame` 和 `last_capture` 必須保持沒有 UI。
  - 真實生成時 vision（26 ms）可能不再是瓶頸，要看 T-34 的數字。如果要再快，可以把分割改用 `mp-selfie-segmenter`，或降低解析度。

## 2026-12-06  T-51 輸出  [~]
- 做了什麼：`booth/output.py`。
  - `WindowOutput`：用 OpenCV 視窗，沒有引入 pygame，見 D-25。
    - 支援全螢幕、F 鍵切換、`display.rotate`。
    - 按鍵對應：P 拍照、Y / N 同意與拒絕、← / → 換主題、H 切換 HUD、Q / Esc 離開。方向鍵同時對應 Windows、Linux、macOS 三種碼。
    - 第二螢幕的位置用選配套件 screeninfo（MIT）查詢。
    - 後端可以注入，測試不需要螢幕。
  - `FileOutput`：mp4（mp4v）、avi（MJPG）、PNG 序列（`file:dir/`）。依時間戳放進固定幀率的位置：缺幀時重複上一幀，太早到的幀丟掉，所以輸出影片的時間軸和輸入一致；會記錄重複與丟棄的數量。
  - `SpoutOutput`（SpoutGL）、`SyphonOutput`（syphon-python，Metal）、`NdiOutput`（ndi-python）：API 都是照各 repo 的原始碼和範例寫的。選配套件採延遲 import，沒有安裝時給出清楚錯誤，不進 uv.lock。
  - `open_output(spec)`：對應 SPEC 4.15 的 `--output`；headless 模式拒絕使用視窗輸出。
  - 輸出模組不做鏡像（鏡像在合成器，D-24），只做最後的旋轉。
- 測試：
  - mp4 / avi 各 45 幀：幀數、時間戳（i·1000/fps，誤差 ±1 ms）、每格是正確的那一幀。
  - PNG 缺幀補幀與太早到的幀丟棄（無損，逐格精確比對）。
  - 旋轉方向；假視窗：按鍵、全螢幕切換、BGR 與旋轉、位置。
  - Spout / Syphon / NDI 用假模組驗證呼叫順序與格式；缺套件時的錯誤訊息；factory。
  - `make check` 286 passed、8 skipped。
- `[HUMAN]`：TouchDesigner 接收、實機視窗，已列入「待人工確認」。

## 2026-12-06  T-50 狀態機  [x]
- 做了什麼：
  - `booth/state.py` 的 `BoothStateMachine`，純邏輯，時間來自幀時間戳（headless 用影片 PTS）。
  - 輸入：VisionResult（人與手勢）、生成器是否健康、按鍵（photo / yes / no / next / prev）。
  - 輸出：`Transition` 紀錄，以及 `Action`：換主題、拍照擷取、重置時間穩定、重啟生成器。
  - 手勢的意義依狀態而定：
    - LIVE：比框（TakePhoto）= 拍照；舉左手 = 上一個主題，舉右手 = 下一個主題。
    - CONSENT：舉手 = 同意。**沒有「拒絕手勢」**：不明確的動作絕不能算成同意，拒絕只能用 no 鍵、離開或逾時。
  - MAINTENANCE 要連續健康 `state.maintenance_recover_s`（新設定，預設 1 s）才回 IDLE，避免生成器時好時壞時來回跳。進入時只要求重啟一次。
  - `auto_rotate_themes`：新訪客進入 LIVE 時發出 NEXT_THEME。
- 測試：SPEC 4.13 的每一條轉移都有測試。
  - 進入 0.5 s（中間斷掉會重新計時）；離開 2 s（有人回來會取消）。
  - 用手勢或按鍵拍照；用手勢或按鍵同意；用按鍵拒絕；8 s 逾時（再比一次框不算同意）。
  - 倒數 3 s → CAPTURE 一幀，只擷取一次 → SHARE 10 s → LIVE。
  - 從 6 個狀態分別進入 MAINTENANCE，包含時好時壞的情況，以及恢復。
  - 主題切換的手勢與按鍵；IDLE 時忽略手勢；自動輪播。
  - 最後再驗證全部情境的轉移聯集涵蓋 SPEC 列出的每一條。
  - `make check` 277 passed、8 skipped。
- 下一輪注意事項：T-52 管線要依照 Action 呼叫 ThemeLibrary.next_id、Compositor.set_theme、TemporalStabilizer.reset，並在 CAPTURE 時擷取不含 UI 的合成圖（拍照存檔是 T-60）。

## 2026-12-06  T-43 放大  [x]
- 做了什麼：
  - `booth/upscale.py` 的 `Upscaler(method, sharpen, sigma)`：先在原解析度做 unsharp mask，再用 cubic 放大。可選 linear / lanczos；縮小時自動用 INTER_AREA。可以直接當作 `Compositor(upscale=...)` 的放大函式。
  - AI 放大：沒有接入。要先在 DECISIONS 確認授權，而且只在生成主機有餘裕時使用。
  - `make bench` 新增 `upscale` 階段。
  - **config 預設的生成解析度從 512×512 改成 512×896**（9:16，配合預設輸出 1080×1920），並新增驗證：生成解析度的長寬比必須和輸出內容一致（誤差 2% 內，會考慮 display.rotate），否則報錯並建議正確尺寸。原本的預設值會讓畫面被拉伸變形。
  - 修正 Passthrough 模擬延遲：macOS 的 timer coalescing 會讓單次長 sleep 多睡約 25%（實測 33 ms 變 41 ms，T-34 記錄的偶發失敗就是這個原因）。改成每次最多睡 4 ms，最大超時 0.02 ms。測試容差沒有更動。
- 量測（M4，512×896 → 1080×1920）：預設 p50 1.05 ms、p95 1.5 ms；lanczos 1.9 ms；不銳化 0.7 ms。驗收門檻 < 5 ms。
- 測試：3 種方法 × 3 種尺寸的輸出大小；銳化增加細節且不改變平均色；平坦圖不產生振鈴；耗時 < 5 ms；可以接進合成器；長寬比驗證（含旋轉的 LED 牆）；bench 的 upscale 階段。`make check` 258 passed、8 skipped。
- 下一輪注意事項：M5 從 T-50 狀態機開始。

## 2026-12-06  T-42 時間穩定  [~]
- 做了什麼：
  - `booth/temporal.py` 的 `TemporalStabilizer`：`out = a·gen + (1−a)·warp(out_prev)`。光流用 DIS（FAST preset），在半解析度的相機輸入上計算反向光流再放大。相機輸入就是生成輸入，所以和生成圖在同一個座標系。
  - 每個像素的混合權重 a：
    - 靜止且對齊可信時用 `alpha_static` = 0.25。
    - 光流越大，或光度誤差越大（相機影像 vs 對齊後的上一幀，**取 RGB 最大值**），a 越接近 1。
    - 剛露出或剛重置的像素，a 至少是 1/(n+1)（n = 一致歷史的幀數），也就是先做累積平均。
  - 指標放在 `booth/metrics.py`：
    - `flicker`：相機靜止像素（光流 < 0.5 px）上相鄰兩幀的平均差。
    - `warp_error`：人像遮罩內，前一幀依光流對齊後和這一幀的誤差。
    - `ghost_extent`：拖影長度。只計算物體前幾幀覆蓋、這一幀沒覆蓋的區域中，輸出和乾淨幀差異 > 30 的像素，到真值位置的最大距離。
- 量測（合成 fixture，Passthrough 加雜訊：逐像素 σ=8 加上每幀整體色偏 σ=4，90 幀）：

  | 情境 | flicker 原始 → 處理後 | 降幅 | 拖影 |
  |---|---|---|---|
  | crossing | 10.0 → 2.8 | 72% | 0 px |
  | approach | 10.1 → 2.1 | 79% | 0 px |
  | three_people | 10.0 → 2.7 | 73% | 0 px |
  | enter_exit | 10.0 → 2.2 | 78% | 0 px |

  每幀耗時：512×896 p50 7.7 ms（M4），其中光流 3.4 ms。
- 問題與處理：
  - 第一版最大拖影 8.6 px：紅衣和綠草的灰階相近，光度檢查抓不到錯誤的光流。改用 RGB 最大差異。
  - 還剩 1 px 的殘影：剛露出的像素只有一幀歷史，那一幀剛好是 Passthrough 卡通邊緣閃爍的幀。加上 1/(n+1) 的累積平均規則後消失。
  - approach 情境有一個像素「離人 6 px、和乾淨幀差 48」。查證後發現相機在那裡連續 4 幀完全靜止，是乾淨參考幀本身因為人靠近，自適應閾值多長出一圈卡通邊緣，屬於生成器閃爍，不是移動物體的拖影；穩定器壓住它是正確行為。所以 `ghost_extent` 定義成只算「物體曾經在的區域」。不限區域的數字也列出來供參考：approach 6.0 px、three_people 4.5 px，都來自 Passthrough 邊緣光暈。另外有反向測試：不用光流的簡單混合會被量到 ≥ 20 px 拖影。
- 下一輪注意事項：
  - 管線（T-52）在換主題或裁切框大跳動時要呼叫 `reset()`。
  - 相似度過濾略過的幀（重複上一張生成圖），可以照常送進穩定器。
  - 如果效能吃緊，可以改用 DIS ULTRAFAST，或整個 alpha 都在半解析度計算。

## 2026-12-06  T-41 合成器  [x]
- 做了什麼：
  - `booth/compositor.py` 的 `Compositor(out_w, out_h, mirror, upscale)`。`set_theme` 會把背景（cover 縮放加置中裁切）和疊加框先縮放到輸出解析度並快取；`compose(gen, mask)` 輸出整張畫面。
  - 輸入的生成圖和 `Conditioned.mask` 都是生成座標，所以遮罩不需要另外換算座標。
  - person_on_plate 流程：
    1. 用 signed distance 做羽化，過渡帶寬度剛好是 `feather_px` 個輸出像素，中心對齊遮罩 0.5 等值線。
    2. 只在人像框內調色與加邊緣光。
    3. 放大後混合到背景板。
  - full_frame：整張生成圖調色、放大，不使用背景板。
  - 疊加框只在有內容的列上混合，alpha=0 的位置逐位元不變。
  - 鏡像只做一次，而且只翻轉相機衍生的圖層（生成圖、遮罩）。背景與疊加框永遠不翻，文字才看得懂。決策見 D-24。
  - 放大函式可以注入，預設 cubic，T-43 再換成調好的版本。
  - `gen/passthrough.grade` 改成單一 3×3 色彩矩陣（`cv2.transform`）：數學上相同，只有捨入差異，512×896 從 5.2 ms 降到 0.3 ms 以下。
- 量測（Mac M4，生成 512×896 → 輸出 1080×1920，一個人）：full_frame p50 2.0 ms；person_on_plate p50 4.8–5.4 ms。最初版本是 8–16 ms，主要瓶頸是 grade 5 ms、整張浮點混合、整張距離轉換。
- 測試：
  - 合成 fixture（crossing，ground truth 遮罩）：背景區最大誤差 < 2/255，人像內部等於生成圖。
  - 羽化寬度 0 / 6 / 12 / 24 px 實測誤差 ≤ 2 px，並且以邊緣為中心。
  - 鏡像：對稱主題下，鏡像輸出 = 不鏡像輸出左右翻轉；人只翻到另一側一次，兩種模式都測。
  - 疊加框和背景不翻轉；疊加框透明區逐位元不變、半透明正確。
  - 調色與邊緣光只影響人像。
  - cover 縮放置中；錯誤處理；3 個示範主題都能在 1080×1920 合成。
  - `make check` 237 passed、7 skipped。
- 下一輪注意事項：
  - 生成結果要和「同一個請求」的遮罩配對（遠端延遲時不能拿最新一幀的遮罩），由 T-52 管線處理。
  - Passthrough 也會依 ThemeParams.tint 調色，接進管線時要避免調兩次：送給生成器的 tint_strength 設為 0，或只在合成器調色。

## 2026-12-06  T-40 主題系統  [x]
- 做了什麼：
  - `booth/theme.py`：`theme.toml` 的 schema 檢查。
    - 未知欄位、型別錯誤、範圍錯誤、缺少必填欄位，錯誤訊息都會指出檔案路徑和 `generation.strength` 這類點分欄位名。
    - 也會檢查 ControlNet 種類、LoRA 檔案是否存在、版面圖片（`person_on_plate` 一定要有背景；疊加框一定要有 alpha 通道）。
    - 輸出 `Theme`（包含 `ThemeParams`、`Look`、背景 / 疊加框 / 縮圖）。
  - 負面提示詞一律以品牌安全詞開頭（logo、text、watermark、brand、sponsor、emblem、crest 等），主題自己的負面詞接在後面。
  - 禁用詞：`themes/_blocklist.txt`，由人工維護，先放了常見運動品牌、贊助商、聯賽、球會、球員，含中文。
    - 掃描主題資料夾中的 toml / txt / md 內容和所有檔名。
    - 比對不分大小寫，空白、`-`、`_`、`.` 視為相同。
    - 英文詞只比對完整單字（pumpkin 不會中 puma）；中文用子字串比對。
  - `ThemeLibrary`：載入全部主題、`next_id` 左右切換、`poll()` 熱重載（依 mtime；修改禁用詞表也會觸發）。改壞時保留舊版並記錄錯誤，直到檔案再次修改才重試。每次重載 `params_version` +1。
  - 3 個自創示範主題：
    - Nebula Comets FC（紫夜，person_on_plate）
    - Jade Tide FC（青白，person_on_plate）
    - Ember Foxes FC（橘黑，full_frame，pose + canny）
    - 圖片由 `tools/make_demo_themes.py` 用幾何圖形畫成：漸層天空、看台、透視球場、記分板疊加框、虛構盾形徽章。程式結果可重現，每個主題約 180–200 KB。
  - `config.theme` 預設改成 `nebula_comets`，原本的 `default` 資料夾不存在。
- 測試：16 種驗證錯誤逐一確認訊息；版面檔案規則；禁用詞比對（大小寫、分隔符、中文、不誤判）；toml、其他文字檔、檔名命中時都會失敗；熱重載（修改、改壞、修好、新增）；示範主題合法且不含禁用詞；圖片可重現。`make check` 225 passed、7 skipped。
- 人工事項：禁用詞表只是起點；圖片內容（例如徽章長得像真實隊徽）無法自動檢查，仍需依 SPEC 7 做主題審核。
- 下一輪注意事項：T-41 合成器使用 `Theme.mode`、`look.feather_px`、`look.rim_light`、`background`、`overlay`；鏡像最後才做。

## 2026-12-06  T-35 StreamDiffusionV2 實驗（拆分；T-35.a 完成）  [~]
- 做了什麼：查證 StreamDiffusionV2 的授權與介面（clone @6961a5c、HF API、CausVid LICENSE），結果記在 D-22。
- 發現：
  - 程式碼和權重都標 Apache-2.0，基底 Wan2.1-1.3B 也是 Apache-2.0。
  - 但 Causal DiT 衍生自 CausVid，而 CausVid 是 CC-BY-NC-SA 4.0。授權不明，依規則不進 runtime。
- 拆分：T-35.a `[x]`；T-35.b `[!]`（需要人工的授權決定、T-42 的 flicker / warp_error、Linux CUDA 主機）。
- 沒有新增程式碼，也沒有新增依賴。
- 下一輪注意事項：接著做 M4（T-40 主題系統）。

## 2026-12-06  T-34 生成效能量測  [~]
- 做了什麼：
  - `tools/bench.py` 加入 `generation` 階段：掃描解析度（512×512、512×896、384×672）× 步數（1–4）× ControlNet 數（0–2）。每組暖機 10 幀後量 100 幀，記錄 fps、p50 / p95、顯存峰值。
  - 輸出 `reports/bench_gen.json`，並印出 Markdown 表格（可直接貼進 PROGRESS），標出最佳組合與是否達到 20 fps。
  - 某一組失敗（例如顯存不足）時記錄錯誤並繼續掃描。
  - 量測時不開相似度過濾，量的是生成器本身的吞吐量。
  - 參數：`--gen-model` / `--gen-controlnets` / `--gen-acceleration`（預設 tensorrt），或 `AVB_BENCH_*` 環境變數，沒有預設模型（D-06）。`--stages` 可以只跑部分階段。
  - 沒有 CUDA 時用 Passthrough 做 dry run（標 `dry_run: true`），只驗證報告格式。
- 量測（Mac M4，dry run，Passthrough，數字沒有參考價值）：512² 約 610–630 fps、512×896 約 460–490 fps。
- 測試：掃描的行數與錯誤記錄、fps 隨步數下降、最佳組合判定、表格格式、main 只跑生成階段並寫出兩個 JSON。cuda 測試：有任一組 ≥ 20 fps。`make check` 202 passed、7 skipped。
- 未達標時的預備方案（量測後依瓶頸選用）：
  1. TensorRT（T-32）加上 TAESD。
  2. 1–2 步搭配 LCM 或 TCD。
  3. 生成 384×672，再由 T-43 放大。
  4. 相似度過濾提高實際輸出 fps。
  5. ControlNet 只留 pose。
  6. 生成和相機 / 合成放在不同程序（T-21 已支援）。
- 問題與處理：
  - T-31 的「換 LoRA 會重建」測試在 T-33 改成背景重建後，偶爾會在重建完成前就檢查。改成先 `wait_ready()` 再檢查，驗收條件不變。
  - 有一次 `test_generator` 的 Passthrough 延遲誤差 8 ms，超過容差 5 ms，連跑 3 次都沒再出現。已在 T-43 查明原因並修正：macOS 的 timer coalescing。

## 2026-12-06  T-33 ControlNet 與 LoRA  [~]
- 做了什麼：
  - 後端支援多個 ControlNet（pose / canny / depth，可疊加），使用 Daydream 分支的 `passthrough` 前處理器：控制圖由 T-22 的 Conditioner 產生，每幀用 `update_control_image(i, …)` 餵入。該幀缺少控制圖（例如沒有人）時，送全黑圖，等於不引導。
  - 模型 id 來源：config `gen.controlnet_pose` / `controlnet_canny` / `controlnet_depth`，或主題的 `ControlNetSpec.model`。預設全部是空字串（D-06 未核准），沒設定時報錯並提示 D-06。
  - 換主題分兩種：
    - 熱更新：prompt、strength、seed、guidance、ControlNet 權重，用 `update_stream_params`。
    - 結構改變（LoRA 組合或 ControlNet 組合）：背景執行緒建好新管線再交換，期間舊管線照常出圖。較新的 `load_theme` 會作廢還在建置中的舊請求；建置失敗時保留舊主題，並在 health 回報錯誤。也可以用 `gen.swap_mode = "blocking"`，在顯存放不下兩條管線時使用。
  - 舊管線換下後會釋放 ControlNet，並呼叫 `torch.cuda.empty_cache()`。
  - `booth/metrics.py`：`pose_error`。在輸入和生成圖上各跑一次姿態偵測，依軀幹中心配對人物，計算可見關鍵點距離，以軀幹長度正規化；輸出圖中找不到的人計入 missing。
  - depth：只保留介面（`DepthEstimator` Protocol、`gen.controlnet_depth`），沒有接任何模型，授權見 D-21。
- 測試（Mac，fake wrapper）：ControlNet 參數與 passthrough 前處理器；控制圖順序、縮放、缺圖補黑；模型來源與錯誤；權重熱更新不重建；背景重建期間舊管線持續出圖、完成後交換並釋放；較新請求作廢舊建置；失敗時保留舊主題；blocking 模式；一個執行緒持續生成，同時連續換 3 個主題：0 例外、0 黑幀、每次 ≤ 1 s。`pose_error` 用合成關鍵點驗證。`make check` 199 passed、6 skipped。
- 待 CUDA：真實模型換主題 ≤ 1 s。需要重建時（換 LoRA）實機很可能超過 1 s，但期間輸出不中斷，驗收的「切換」以輸出不中斷計。若要求新主題 1 s 內生效，就要預先載入，記入待人工決定。ControlNet 對姿態一致性的改善要等 T-14 真人錄影。
- 下一輪注意事項：T-40 主題系統的 `controls` 要轉成 `ControlNetSpec`；Conditioner 的 controls 要和主題一致。

## 2026-12-06  T-32 TensorRT、暖機、相似度過濾  [~]
- 做了什麼：
  - `gen/similarity.py`：`SimilarityFilteredGenerator`，可以包住任何 Generator。輸入圖與 pose 控制圖都幾乎沒變時，不生成，直接回傳上一張（`skipped=True`）。連續略過 `max_skip` 幀後強制生成一張；換主題後重新開始。health 回報 skip_ratio。
  - 差異量測：64×64 灰階縮圖切成 8×8 區塊，取區塊平均差異的最大值。第一版用整張平均，結果 crossing 情境走動中的人被背景稀釋，有 67% 的幀被略過，所以改成區塊最大值。
  - config `gen.acceleration`（xformers / tensorrt / none）、`gen.similarity_filter`、`similarity_threshold`（1.0 灰階）、`similarity_max_skip`（10）。`avb-server --trt` 等於 acceleration=tensorrt。
  - TensorRT 引擎快取目錄依模型與解析度分開：`models/trt/<模型>_<寬>x<高>`（`engine_dir()`），由 Daydream 分支的 build-if-missing 機制在第一次啟動時建置。
  - factory：本機後端（passthrough / streamdiffusion）預設包上過濾器；remote 不包，由伺服器端過濾，避免兩邊重複判斷。
  - 暖機沿用 T-31 的 `warmup()`（`warmup_frames=10`）。
- 測試（Mac）：靜止場景加感測器雜訊（σ=2.5）略過 > 50%；crossing 情境走動段略過 < 10%；max_skip 的節奏、略過時回傳上一張圖；pose 改變會阻止略過；換主題強制生成；結果可重現；engine_dir 命名；factory 包裝規則。`make check` 188 passed、4 skipped。
- 待 CUDA：引擎快取（第二次啟動檔案時間不變、啟動時間少於一半）、暖機後第一幀 < 3 倍平均、真實後端在靜止場景的略過比例。
- 下一輪注意事項：門檻 1.0 是在合成影像上調的，真相機的雜訊與自動曝光閃動要在 T-14 錄影上再確認。

## 2026-12-06  T-31 StreamDiffusion img2img 後端  [~]
- 做了什麼：
  - `gen/streamdiffusion_backend.py`：`StreamDiffusionGenerator`，包裝 Daydream 分支的 `StreamDiffusionWrapper`。API 是 clone 原始碼後照 `wrapper.py` 讀出來的，沒有執行：建構參數、`prepare`、`update_stream_params`、`img2img`、`output_type="np"`。
  - `strength_to_t_index()`：把 strength 換成 t_index_list，和上游範例一致（0.36 / 2 步 → [32, 45]）。strength 很低又要很多步時，自動往前挪到放得下，不會報錯。
  - 換主題：prompt / strength / seed / guidance 用 `update_stream_params` 熱更新；LoRA 改變時重建（背景重建再交換是 T-33）。
  - 固定 seed、可設定步數；IP-Adapter 永遠關閉（FaceID 依賴 InsightFace，D-04）；safety checker 關閉，改由 T-70 處理。
  - 延遲 import：`torch` / `streamdiffusion` 只在建構時載入；沒有 CUDA 或沒有安裝時，丟出清楚的 `GenerationError`。
  - factory 的 `streamdiffusion` 使用 `gen.base_model` / `lcm_lora` / `vae_model`，三者預設都是空字串：D-06 核准前不設預設模型，空值時明確報錯。
  - `docs/CUDA_SETUP.md`：生成主機安裝步驟（鎖 commit `4c90d9e`）。
- 測試（Mac）：import 不會載入 torch；t_index 對應的實例與性質（遞增、不重複、在範圍內）；用 FakeWrapper（照分支的方法簽名）驗證傳入參數（不開 ipadapter / controlnet、LoRA 字典、負面提示詞）、輸出 float → uint8 與縮放、熱更新和重建的分界、錯誤轉成 GenerationError 並讓 health 回 ok:false。`make check` 180 passed、2 skipped。
- 待 CUDA：`test_cuda_img2img_reasonable_and_reproducible`（512² 輸出不是全黑、不是雜訊；同 seed 結果相同，fp16 容差 3）。預設用候選模型 SD1.5 跑（開發測試用途，可用 `AVB_CUDA_TEST_MODEL` 覆寫）。
- 發現：Daydream 分支的範例設定裡有 IP-Adapter-FaceID（insightface_model_name）的註解區塊，以及非商用的 kohaku-v2.1。已在 CUDA_SETUP.md 註明禁止使用。
- 下一輪注意事項：T-32 / T-33 / T-34 / T-35 的驗收全部是 `[CUDA]`。Mac 上能做的是程式骨架加上 fake 測試，價值有限，而且 API 可能和實機不同。依 LOOP 規則還是依序做，但標 `[~]`，並集中列入「待 CUDA 量測」。

## 2026-12-06  T-30 [HUMAN] 基底模型選定（比較表）  [~]
- 做了什麼：D-06 草案比較表寫進 `docs/DECISIONS.md`。涵蓋 3 個 StreamDiffusion repo、13 組基底 / 加速模型、11 組 ControlNet / 前處理 / depth / VAE，以及明確不可用清單、主題 LoRA 規則、建議方案。每一項都列來源連結、授權名稱、能否商用、營收門檻或條件。
- 資料來源：Hugging Face API 的 `cardData.license`、各 repo 的 LICENSE.md / README（2026-12-06 讀取），GitHub API（repo 授權、最後更新時間）。
- 重要發現：
  - **StreamDiffusion 範例的預設模型 `KBlueLeaf/kohaku-v2.1` 是 CC-BY-NC-ND-4.0（非商用）**，T-31 不得沿用。
  - SD-Turbo / SDXL-Turbo 的 LICENSE.md 目前是 Stability AI Community License（2024-07-05）：年營收 < US$1M 可以商用，但要註冊並標示 "Powered by Stability AI"。SDXL-Turbo 的 HF 標籤還寫著 `sai-nc-community`，標籤和授權檔不一致。
  - SD2.1 的 ControlNet（thibaud）授權寫「依前處理器授權」；thibaud 的 SDXL openpose ControlNet 寫「依 OpenPose 授權」，CMU OpenPose 是非商用 → 不可用。
  - Depth Anything V2 只有 Small 是 Apache-2.0，Base / Large 是 CC-BY-NC-4.0。Hyper-SD 模型卡沒有標授權。
  - 原版 StreamDiffusion 2024-12 後就沒更新；livepeer 分支已封存；daydreamlive/StreamDiffusion（Apache-2.0）仍在維護。
- 建議：v1 主線用 SD1.5 + LCM/TCD-LoRA + ControlNet v1.1 + TAESD（沒有營收門檻、全部可商用）；SDXL + xinsir ControlNet 當畫質比較組，等 T-34 實測。
- 驗收：比較表完成，每一項都標明能否商用、有無營收門檻 ✅。`[HUMAN]` 核准結果寫入 D-06：**待人工**。
- 下一輪注意事項：T-31 可以先用候選模型開發（PLAN 允許，但不得設為預設），不過 T-31 的實際驗收需要 CUDA。在 Mac 上，T-31 能做的是延遲 import 和介面骨架，`[CUDA]` 部分要標 `[~]`。

## 2026-12-06  T-22 Conditioning  [x]
- 做了什麼：`booth/conditioning.py`
  - 裁切框：所有人 bbox 的聯集加 margin（15%），擴成生成解析度的長寬比，並限制在畫面內；沒有人時用整個畫面。時間平滑用臨界阻尼彈簧（ω=6 rad/s，依時間戳步進）作用在 (cx, cy, w)。裁切用次像素 `warpAffine`，避免整數取整造成額外抖動。coasting 的人仍算進裁切範圍（短暫漏偵測時鏡頭不會跳）。
  - `pose`：MediaPipe 33 點轉 OpenPose COCO-18（neck = 兩肩中點，R/L = 當事人的左右），用 OpenPose 配色畫肢段橢圓（60% 亮度）與關節圓點（關節畫在上層）。每個 track 的 landmark 先做 EMA（α=0.5）再畫；coasting 的人不畫。
  - `canny`：在裁切後的影像上跑 OpenCV Canny，只保留遮罩 ≥ 0.5 的區域。
  - `depth`：`DepthEstimator` Protocol；要求 depth 卻沒有 estimator 時直接報錯。
  - 輸出 `Conditioned(image, control, crop, mask)`：mask 已轉到生成座標，給合成器（T-41）用。config 加 `[conditioning]`（margin、crop_omega、landmark_alpha、canny 閾值）。
- 濾波器選擇（實驗）：EMA 在人進出畫面時第一步就是一大跳；One-Euro 在移動中會放開 cutoff，降幅只有 15–38%。二階（彈簧 / 雙 EMA）讓每次移動從速度 0 開始，效果最好。ω=6 的延遲約 20–50 px，再小會讓走近的人被切到。
- 量測數字：裁切框抖動（相鄰幀位移的標準差）降低比例，bbox 加 σ=3 px 雜訊：crossing 88.7%、three_people 78.2%、enter_exit 82.6%、approach 66.4%（σ=5 px 時 77.8%）；靜止站立 ≥ 90%（實測 96%）。1920×1080 → 512² 的 conditioning：無控制圖 1.05 ms、pose 1.21 ms、pose+canny 2.16 ms（M4）。
- 驗收：
  - 裁切抖動 ≥ 70%：crossing / three_people / enter_exit 各 2 個 seed 都通過。
  - 骨架：已知 landmark 的關節中心像素等於該關節的 OpenPose 顏色，肢段中點等於該肢段顏色 × 0.6，背景為黑；看不見的關節與相連的肢段不畫；經過裁切轉換後位置正確。
  - canny：只出現在遮罩內，遮罩內也確實有邊緣。
  - `make check` 171 passed、1 skipped。
- 問題與處理：approach（走近鏡頭）在 σ=3 px 時只降 66%。分析：平滑後的抖動（1.67）等於「對無雜訊路徑做同樣平滑」的抖動，雜訊已經完全去除，剩下的是鏡頭跟著人放大的真實運動，這本來就應該跟。所以 approach 的測試改驗證「平滑後的抖動 ≤ 無雜訊下限 × 1.1」，並在 σ=5 px 時驗證 ≥ 70%。見下方「待人工決定」。
- 下一輪注意事項：OpenPose 繪製順序（關節畫在肢段上層）和 controlnet_aux 的原版略有不同，T-33 在 CUDA 上要用實際的 ControlNet 驗證姿態一致性，必要時改成原版順序。

## 2026-12-06  T-21 生成伺服器與遠端客戶端  [x]
- 做了什麼：
  - `gen/protocol.py`：多段 ZeroMQ 訊息 `[header_json, payload...]`，請求類型 generate / theme / health / warmup；影像編碼 raw / jpeg / shm；ThemeParams 和 dict 互轉。
  - `gen/server.py`：`GenServer`，REP socket、單執行緒（一張 GPU 本來就是循序生成）。生成器出錯時回 `ok:false`，伺服器不會掛掉。`tcp://host:*` 會自動挑空的 port。
  - `gen/remote.py`：`RemoteGenerator`，Lazy-Pirate REQ（逾時就丟掉 socket，下一次呼叫重新連線，所以伺服器重啟後會自動重連）。任何失敗之後，下一幀之前會先重送目前的主題（重啟的伺服器已經忘了主題）。
  - `gen/shm.py`：shared memory。由客戶端建立並負責 unlink；伺服器只 attach，並從 resource tracker 取消註冊，避免 Python < 3.13 在伺服器結束時把區段刪掉。圖變大時會重新配置。
  - `avb-server`：建立生成器 → 暖機 → bind → 印出 `READY <endpoint>`；收到 SIGTERM / SIGINT 會正常結束。`--delay-ms` 可設定 Passthrough 的模擬延遲。
  - `create_generator("remote://host:port")`。config：`gen.transport` 預設 `raw`（可選 jpeg / shm），`gen.timeout_ms` 1000 → 500（見 D-16）。
  - `make bench` 加入 `remote_roundtrip`。
- 依賴：`pyzmq` 27.3.0（BSD-3-Clause；內含 libzmq 4.3.5，MPL-2.0）。
- 量測數字（Mac M4，本機，伺服器是獨立程序，600 幀，p50 / p95）：
  - 512×512：只算生成 1.55 / 2.06 ms；raw 2.10 / 2.37；shm 1.78 / 2.03；jpeg 6.62 / 7.05
  - 512×896（直立）：生成 1.90 / 2.39；raw 2.86 / 3.25；shm 2.52 / 3.11；jpeg 11.0 / 11.8
  - 傳輸額外開銷：shm 約 0.2–0.6 ms、raw 約 0.5–1 ms、jpeg 約 5–9 ms（jpeg 用在跨機器、頻寬有限時）
  - 伺服器被 SIGKILL 後，客戶端 501 ms 回報異常；重啟伺服器 106 ms；重啟後第一幀 1.3 ms（自動重連）
- 驗收：raw / jpeg / shm 各 600 幀往返，frame_id 完整、順序正確；raw / shm 結果和本機 Passthrough bit-exact，jpeg 的平均誤差 < 6。kill 後 < 1 s 回報異常、health 回 ok:false；在同一個 endpoint 重啟後自動重連，主題也已重送（health 的 theme_id 正確）。另外測了主題熱切換、控制圖傳輸、伺服器端錯誤不算連線失敗、shm 區段在 close 後已釋放、SIGTERM 正常結束。`make check` 153 passed、1 skipped。
- 問題與處理：T-20 的 factory 測試原本斷言 remote 會丟 NotImplementedError，T-21 實作後已移除該斷言。JPEG 比對改用像照片的平滑影像：純雜訊經過兩次 JPEG 本來就會嚴重失真，不能代表真實畫面。
- 下一輪注意事項：booth 端呼叫 `generate()` 時要接住 `GenerationError`，交給狀態機切到 MAINTENANCE（T-50）。自動重啟伺服器程序（watchdog）是 T-81 的範圍。

## 2026-12-06  T-20 Generator 介面與 Passthrough  [x]
- 做了什麼：
  - `gen/base.py`：`Generator` Protocol（load_theme / generate / warmup / health / close）、`GenerationError`、`ThemeParams`（prompt、negative_prompt〔預設含 logo/text/watermark/brand〕、strength、guidance_scale、seed、steps、lora、controlnets、tint、tint_strength、params_version、extra）。`ThemeParams` 放在 gen 層，因為 gen 不能 import booth，見 D-15。
  - `gen/passthrough.py`：`PassthroughGenerator`。卡通化（bilateral + posterize + 自適應閾值黑邊）→ 依 `strength` 與原圖混合（模擬 img2img；strength=0 時輸出 = 輸入）→ 依 `tint` 做保留亮度的調色。完全確定性。模擬延遲用 sleep 到剩 2 ms 再 busy-wait 補足；load_theme 是原子交換，換主題不中斷。
  - `gen/factory.py`：`create_generator("passthrough" | "streamdiffusion" | "remote://...")`。後兩者目前丟 NotImplementedError，指向 T-31 / T-21。
- 量測數字（Mac M4）：Passthrough 處理 512×512 約 4.5 ms/幀、896×512 約 7.8 ms/幀（中位數，不含模擬延遲）。
- 驗收：各種尺寸（含奇數、8×8）輸出尺寸 = 輸入；同輸入同參數輸出 bit-exact（同一實例重複、不同實例都一樣），參數不同則輸出不同；延遲 10 / 33 / 60 ms 各 5 次，實測與 `latency_ms` 誤差都 < 5 ms；處理時間超過延遲時不會再加延遲。`make check` 142 passed、1 skipped。
- 下一輪注意事項：T-21 伺服器要傳 `ThemeParams`（frozen dataclass，可以序列化成 dict）。

## 2026-12-06  T-14 [HUMAN] 真人錄影 fixtures（工具部分）  [~]
- 做了什麼：
  - `tools/record_fixture.py`：SPEC 5 的 4 個情境，含說明與建議長度（`--list` 可列出）。安全機制：
    - 沒有 `--consent-ref`（同意書編號，不放姓名）和 `--confirm-consent` 就拒絕錄影；
    - 輸出路徑在 repo 內但沒被 git 忽略時拒絕寫入（用 `git check-ignore`）。
  - 輸出 `<scenario>_<時間>.mp4`（不鏡像的原始畫面）+ `.json`（設定、實測 fps、同意書編號、備註），並在 `fixtures/real/README.md`（本機紀錄，不進 git）追加一列。實測 fps 和設定差超過 10% 時會警告。`--preview` 開鏡像預覽與倒數，按 q 停止。`--source` 也可以給影片檔（測試用）。
  - `fixtures/README.md`（進 git）：錄影步驟、4 段影片規格、同意書範本（需法務調整）。
  - 順手修正：`WebcamSource` 的預設 `capture_factory` 改成呼叫時才取 `cv2.VideoCapture`，方便測試替換。
- 驗收：工具測試用合成影片當來源：幀數 60、時間戳、metadata、紀錄追加（表頭只寫一次）都正確；缺同意參數時不寫任何檔案；repo 內未忽略的路徑被拒、`fixtures/real/` 與 repo 外允許；相機打不開時回報清楚錯誤。`make check` 128 passed、1 skipped。
- **請人工處理**：照 `fixtures/README.md` 取得同意書，錄 4 段影片到 `fixtures/real/`，然後跑 `uv run pytest -m slow tests/test_vision.py`（T-12 真人驗證）。

## 2026-12-06  T-13 手勢  [x]
- 做了什麼：`core/gestures.py`：`GestureDetector`、`RaiseHand(track_id, timestamp_ms, side)`、`TakePhoto`。
  - 舉手：手腕（15 / 16）高於鼻子（0）持續 0.8 s。
  - 比框（選配，可關）：雙手腕在頭部高度、分在頭兩側、距離在肩寬的 0.2–1.5 倍之間，持續 1 s。這個姿勢成立時優先於舉手。
  - 計時用時間戳，不用幀數。
  - 已接進 `Vision`（`gestures=` 參數；`from_config(..., gesture_cfg)`），事件放在 `VisionResult.gestures`。
- 規則（見 D-14）：同一次持續動作只觸發一次，要放下再舉才會再觸發；冷卻時間以「每人 × 手勢類別」計，左右手共用；冷卻中完成的動作直接作廢、不延後觸發；`missed_frames > 0` 或關鍵點 visibility < 0.5 視為沒有做動作（計時中斷）。
- 驗收（合成 landmark 序列，30 fps）：舉手 0.8 s 剛好在第 24 幀後觸發一次；0.5 s 與 767 ms 不觸發；冷卻內第二次舉手不觸發、冷卻後會觸發；兩人同時舉手同一幀各自觸發；冷卻各人獨立。另外測了一直舉著只觸發一次、雙手同舉只觸發一次、比框觸發 TakePhoto 而不是 RaiseHand、coasting 或低可見度會中斷計時、15 / 60 fps 下時間一樣正確。`make check` 120 passed、1 skipped。
- 下一輪注意事項：手勢門檻是幾何規則，`[HUMAN]` 真人影片（T-14）上可能要調整比框的範圍。下一個可做的任務：T-14 是純 HUMAN，但工具部分（`tools/record_fixture.py`）loop 可以做。

## 2026-12-06  T-12 Vision：姿態、分割、人物追蹤  [~]
- 做了什麼：
  - `core/types.py`：SPEC 3 的資料結構。`Person` 多一個 `missed_frames` 欄位，見 D-13。
  - `core/tracking.py`：`PersonTracker`。成本 = (1 − IoU) + 中心距離 / 預測框對角線；用等速度預測；在合法配對中最佳指派（人多時改用貪婪法）。進場要連續 5 幀，離場要連續 30 幀；正在 coasting 的 track 成本多加 `coast_penalty` 0.3。
  - `core/filters.py`：`MaskSmoother`，依序做灰階開運算、閉運算，再做 EMA（`mask_ema` = 最新一幀的權重）。
  - `core/vision.py`：`Vision`。MediaPipe Pose（VIDEO 模式、num_poses=3）、Image Segmenter（multiclass：person = 1 − background）、可選 Face Landmarker（依鼻子距離把臉配給人）。互動區用 bbox 中心過濾，互動區外的遮罩歸零。三個模型都包在 Protocol 後面，測試可以換成假的；`mediapipe` 延遲 import。
  - `core/models.py`：用 manifest id 找到權重檔，找不到時提示執行 fetch_models。
  - config 加 `vision.pose_model` / `seg_model` / `face_model`（manifest id，check_licenses 會確認已核准）；`Makefile` 加 `make models`。
- 依賴：`mediapipe` 1.3.0（Apache-2.0）。新增的間接依賴中，Pillow 是 `MIT-CMU`（HPND 類寬鬆授權），已加入允許清單；其餘都在允許清單內（29 個套件通過）。API 實測：1.x 已沒有 `mp.solutions`，只用 `mediapipe.tasks.python.vision`；confidence mask 是 `(H, W, 1) float32`。
- 量測數字（Mac M4 CPU，640×360）：Pose full 約 6.7 ms/幀、selfie multiclass 約 16 ms/幀（中位數）。
- 驗收：
  - 追蹤：合成 fixture 的 bbox 序列加抖動、去掉被遮住大半的人，crossing 與 three_people 各 3 個 seed 都沒有換 ID、每人只用一個 ID。另加一組更難的「同深度、同大小的兩人穿過彼此，重疊期間只偵測到前面那人」，5 種速度 / 遮擋長度 / 雜訊組合 × 20 seeds 全過。遲滯：第 5 幀才回報、中斷就重新計數、第 30 次連續漏偵測才移除。
  - 遮罩：雜訊遮罩（高斯 σ=0.2 + 5% 翻轉）的逐幀變化降低 94%（crossing），與真值的誤差也下降。
  - `[HUMAN]` 真人 fixture 測試已寫好，有 `fixtures/real/*.mp4` 時才會跑（目前略過）。MediaPipe 實際推論在合成影片上執行無誤（slow 測試）。
  - `make check` 106 passed、1 skipped（真人 fixture）。
- 問題與處理：fixture 的 crossing 情境兩人深度不同，太容易，連沒有速度預測的追蹤器都會過，鑑別力不夠，所以另加同深度的困難情境。第一版在困難情境有 3/10 seed 換 ID。逐幀追查後發現是單幀誤配：重疊時唯一的偵測被配給被遮住那人的 coasting 預測（雜訊讓速度高估、預測飄移）。加上 coast penalty 後 0/50 失敗。一度加過的「重疊時凍結速度」經 ablation 證實沒有幫助，已移除。
- 下一輪注意事項：T-13 手勢應忽略 `missed_frames > 0` 的人（landmark 是舊的）。待確認：`[HUMAN]` T-14 錄好真人影片後跑 `uv run pytest -m slow tests/test_vision.py`。

## 2026-12-06  T-11 合成 fixtures 產生器  [x]
- 做了什麼：`tools/make_synthetic_fixtures.py`（`make fixtures`）。4 個情境：`enter_exit`（進場、停留、離場）、`crossing`（兩人交錯，近的遮住遠的）、`approach`（走近鏡頭直到被畫面切到再退回）、`three_people`（三人先後進場、交錯、一人離開）。640×360、30 fps。每個情境輸出：
  - `.avi`：FFV1 無損影片。實驗確認 FFV1 / png / HFYU 讀回與寫入 bit-exact，mp4v / MJPG / avc1 有損。
  - `.json`：每幀每人的 `id`、`bbox`（x0,y0,x1,y1，x1/y1 不含；完整人形裁到畫面內，不因遮擋縮小）、`area`、`visible_area`、`occluded`、`truncated`、`scale`。
  - `_labels.npz`：每幀 label map，0 = 背景，k = 第 k-1 人遮擋後的可見像素。
  
  `load_fixture()` / `Fixture.person_mask()` 給之後的測試用。真值和影片出自同一次點陣化，所以是像素級精確。產出檔不進 git；測試用 session fixture `synthetic_dir` 在暫存資料夾產生（約 1.5 s）。
- 驗收：影片、JSON、label 都能載入且長度一致。像素檢查：遮罩外的像素 = 背景（完全相等）；遮罩內的像素都 ≠ 背景，而且一定是該人的頭色或身體色；可見像素都在 bbox 內；沒被遮擋時 bbox 正好是緊框。另外檢查情境真的包含進場、離場、交錯（左右順序對調而且有遮擋）、靠近鏡頭（面積 > 4 倍、truncated）、三人。重新產生的結果 bit-exact 相同。`make check` 80 passed。
- 問題與處理：開發機環境問題，跟程式無關。專案在 iCloud 同步的 `~/Desktop`，`.venv` 裡的 `_editable_impl_avb.pth`、`_virtualenv.pth` 一直被設回 macOS `hidden` 旗標（清掉後幾秒內又出現；新建的檔案不會），而 Python 3.10.18 會略過 hidden 的 .pth，造成 `import avb` 失敗、`make check` 紅燈。處理方式：
  1. venv 移到 `.venv.nosync`，`.venv` 改成指向它的 symlink。
  2. `tools/venv_fix.py`（`make check` 第一步）把仍是 hidden 的 .pth 換成新檔（換掉 inode；原地 chflags 會被改回去）。
  3. pytest `pythonpath` 加上 `src`，測試不再依賴 .pth。
  4. `.gitignore` 的 `.venv/` 改成 `.venv`（symlink 不吃結尾斜線）。
- 下一輪注意事項：若在別台機器出現 `ModuleNotFoundError: avb`，先跑 `make venv-fix`。建議人工把 uv 升級（目前 0.6.8），並考慮把專案移出 iCloud 同步資料夾。

## 2026-12-06  T-10 FrameSource  [x]
- 做了什麼：`src/avb/core/capture.py`：`FrameSource` Protocol、`VideoSource(path, loop, realtime)`、`ImageSequenceSource`、`WebcamSource`、`open_source(spec)`（數字 = 相機、資料夾 = 圖片序列、其他 = 影片）。輸出一律 RGB uint8。串流結束回 `None`；相機打不開或中途斷線丟 `CaptureError`，這樣呼叫端分得出「播完」和「壞掉」，重連留給 T-81。相機會套用解析度與 fps，有設定時也套用手動曝光與白平衡；驅動不接受的設定記在 `unsupported`。
- 依賴：加入 `opencv-contrib-python`（5.1.0）。選 contrib 版是因為 `mediapipe` 1.3.0 依賴它；同時裝 `opencv-python` 會和它搶同一個 `cv2` 模組。
- 實驗確認（OpenCV 5.1、FFmpeg 後端、macOS）：`read()` 之後讀 `CAP_PROP_POS_MSEC`，得到的是剛讀到那一幀的 PTS（0, 33.33, 66.67…）。後端回傳的 PTS 不遞增時，改用幀序 / fps。
- 驗收：程式產生的 mp4v（30 fps）與 MJPG（25 fps）影片讀回幀數正確、時間戳 = round(i·1000/fps)、幀的順序與 RGB 色序都正確。loop 時 id 與時間戳持續遞增；realtime 用假時鐘驗證照 PTS 節奏。無相機時錯誤訊息是 `cannot open camera N: ...`，並依平台提示權限或裝置問題。`make check` 69 passed。
- 下一輪注意事項：`[HUMAN]` 真相機的手動曝光與白平衡效果，要等實機時確認（macOS AVFoundation 多半不支援這些屬性，會出現在 `unsupported`）。

## 2026-12-06  T-03 模型下載工具  [x]
- 做了什麼：`tools/fetch_models.py` 依 `models/manifest.toml` 下載並驗證 sha256。先寫到同資料夾的暫存檔，hash 對了才 rename，中斷或 hash 不符都不會留下壞檔。已存在且 hash 正確就略過；已存在但 hash 錯會重新下載；沒有 url 的條目（生成模型，等 D-06）直接略過。支援 `--only ID`。manifest 加入 6 個 MediaPipe 模型：pose full / lite / heavy、selfie multiclass、selfie segmenter、face landmarker。下載網址用版本號 `/1/` 而不是 `latest`，hash 才不會變。
- 授權確認：MediaPipe 文件頁連到的 Hugging Face `litert-community/MediaPipe-*` 模型卡，`license` 都是 `apache-2.0`，沒有 gated。multiclass 模型卡公布的 SHA-256 和從 Google storage 下載的檔案一致。已標 `approved = true`（見 D-12）。
- 量測數字：實際下載 6 個檔案共約 66 MB；第二次執行全部 `present`，沒有重新下載。
- 驗收：重複執行不重複下載（本機 HTTP 伺服器計算請求次數 = 1）；hash 不符時 exit 1 並列出預期與實際 hash，不留檔；manifest 每一項都有 license（工具與測試都會檢查）。`make check` 59 passed。
- 下一輪注意事項：`mediapipe` Python 套件還沒加進依賴，T-12 加入時要確認授權（Apache-2.0）與 Python 版本上限（目前 `<3.13`）。T-12 的預設設定可以引用 `mp-pose-full`、`mp-selfie-multiclass`（已核准，check_licenses 會放行）。

## 2026-12-06  T-02 授權檢查工具與授權表  [x]
- 做了什麼：`tools/check_licenses.py` + `tools/license_policy.toml`（允許清單、拒絕樣式、`allow_models`、`exempt`、需附理由的逐套件覆寫）+ `models/manifest.toml`（欄位說明，目前沒有條目）。`make check` 直接執行它。
  - 套件：授權來源優先順序是 PEP 639 `License-Expression` > trove classifiers（多個時任選一個）> 短的 `License` 欄位（超過 100 字元視為全文，不解析；例如 numpy 的全文提到隨附的 GPL 元件）。支援 SPDX 的 OR / AND / WITH 與括號。GPL / LGPL / AGPL / NC / 非商用 / research-only / SSPL / BUSL 一律失敗；不在允許清單也失敗（unknown）。
  - 權重：必填 id / file / source / license / approved，id 不得重複，授權規則同套件（另可用 `allow_models`）。AppConfig 預設值、`config.example.toml`、`themes/*/theme.toml` 引用到未核准權重會失敗；名稱為 `model`、`*_model`、`weights` 的 key 指向沒登記在 manifest 的檔案也會失敗。
- 驗收：全新 venv 執行通過（11 個套件）；加入 `CC-BY-NC-4.0` 的權重條目時 exit 1，錯誤訊息指出 `model nc-lora`；假套件同樣會被點名。`make check` 51 passed。
- 問題與處理：trove 名稱裡有括號（例如 `GNU General Public License v3 (GPLv3)`），一開始被當成運算式分組，誤判成 unknown。改成沒有運算子的字串整串當作單一名稱判斷，classifiers 逐一判斷。
- 下一輪注意事項：LGPL 目前也算拒絕（動態連結一般可接受，但要逐案以覆寫加理由放行）。之後裝 `cuda` extra 時，torch 的 nvidia-* 相依套件是 NVIDIA 專屬授權，會被擋下；T-31/T-32 要人工確認條款後，在 policy 加覆寫。T-03 把 MediaPipe 模型加進 manifest 時要附 sha256 與 url。

## 2026-12-06  T-01 建立專案  [x]
- 做了什麼：`pyproject.toml`（uv、hatchling、`src/` 佈局、套件 `avb`、extra `cuda` 目前只含 torch、dev group：pytest + ruff）、`.python-version` = 3.10、`Makefile`（check / test-fast / test-cuda / licenses / bench）、`.gitignore`、`src/avb/config.py`（巢狀 dataclass；預設 < `config.toml` < CLI；未知 key 與型別錯誤會報錯）、`avb` / `avb-server` CLI（`--help`、`--print-config`；實際管線與伺服器尚未實作，分別回傳 exit 1 並指向 T-52 / T-21）、`config.example.toml`、`tools/bench.py` 骨架、`tests/conftest.py`（沒有 CUDA 時自動略過 `cuda` 測試）。
- 測試：在子程序 import avb.*，確認 `sys.modules` 沒有 torch/streamdiffusion/tensorrt/diffusers/transformers；分層規則用 AST 檢查（含相對 import），另有測試確認檢查器真的抓得到違規；另有 config 與 CLI 測試。`make check` 21 passed。
- 量測數字：無（`make bench` 目前只輸出環境資訊）。
- 問題與處理：`requires-python = ">=3.10,<3.13"`：StreamDiffusion 文件寫 3.10，MediaPipe wheel 上限待 T-03 安裝時確認；若 MediaPipe 支援更高版本可再放寬。
- 下一輪注意事項：`make licenses` 現在是佔位；T-02 新增 `tools/check_licenses.py` 後 Makefile 會自動執行它。repo 剛 `git init`，尚無 remote。

## 2026-12-06  初始化
- 建立文件：CLAUDE.md、SPEC、PLAN、DECISIONS、LOOP_PROMPT。
- 下一輪注意事項：從 T-01 開始。M0–M2、M4–M6 大部分可在 Mac 上完成；M3 需要 CUDA。
