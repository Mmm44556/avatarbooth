# 開發計畫（PLAN）

狀態：`[ ]` 未做、`[x]` 完成、`[~]` 自動化部分完成但有 `[HUMAN]` 或 `[CUDA]` 項目待確認、`[!]` BLOCKED。
標記：`[HUMAN]` 需要人工操作或目視確認；`[CUDA]` 需要在 NVIDIA 主機上量測或驗證（Mac 上自動略過）。
每個任務的「驗收」就是完成定義，不得修改（見 LOOP_PROMPT 規則）。

---

## M0 專案骨架

### [x] T-01 建立專案
- deps：無
- 做什麼：`pyproject.toml`（uv，套件 `avb`，`src/` 佈局，extra `cuda`）、`Makefile`（check / test-fast / test-cuda / bench）、ruff、pytest（marker：slow、cuda）、`.gitignore`（含 `models/ photos/ reports/ fixtures/real/`）、`src/avb/config.py`、CLI 入口 `avb --help`、`avb-server --help`。
- 驗收：Mac 上 `make check` 通過；`import avb` 不會 import torch（測試檢查 `sys.modules`）；分層 import 規則測試（core 不 import gen/booth，gen 不 import booth）通過。

### [x] T-02 授權檢查工具與授權表
- deps：T-01
- 做什麼：`tools/check_licenses.py`：讀已安裝套件授權，遇到 GPL/AGPL/NC/未知就失敗（允許清單寫在設定檔）；另檢查 `models/manifest.toml`（每個權重檔的來源、授權、核准狀態），未核准的權重不能被預設設定引用。加入 `make check`。
- 驗收：工具在乾淨環境通過；人為加入一個 NC 授權條目時失敗並指出是哪一個。

### [x] T-03 模型下載工具
- deps：T-02
- 做什麼：`tools/fetch_models.py` 依 `models/manifest.toml` 下載 MediaPipe 模型（pose、segmenter、face landmarker），驗證 sha256；生成模型項目先留空，等 D-06 核准後補。
- 驗收：重複執行不重複下載；hash 不符時報錯；manifest 每一項都有授權欄位。

## M1 相機與視覺

### [x] T-10 FrameSource
- deps：T-01
- 做什麼：SPEC 4.1。
- 驗收：程式產生的測試影片讀回幀數與時間戳正確；無相機時 `WebcamSource` 回報清楚錯誤。

### [x] T-11 合成 fixtures 產生器
- deps：T-10
- 做什麼：`tools/make_synthetic_fixtures.py`：產生含 1–3 個移動「人形」（橢圓頭 + 矩形身體）的影片，附每幀真值遮罩與 bbox（JSON）；包含進場、離場、交錯、靠近鏡頭的情境。
- 驗收：產出的影片與真值檔可被測試載入；真值與畫面一致（像素檢查）。

### [~] T-12 Vision：姿態、分割、人物追蹤
- deps：T-03, T-10
- 做什麼：SPEC 4.2（多人、track_id、進出遲滯、互動區、遮罩平滑）。
- 驗收：人物追蹤邏輯用合成 bbox 序列測試（交錯時 ID 不互換、遲滯幀數正確）；遮罩平滑降低合成雜訊遮罩的逐幀變化 ≥ 60%；MediaPipe 實際推論在 `[HUMAN]` 真人 fixture 上執行無誤（fixture 存在時才跑）。

### [x] T-13 手勢
- deps：T-12
- 做什麼：SPEC 4.3。
- 驗收：用合成 landmark 序列：舉手 0.8 s 觸發一次、0.5 s 不觸發、冷卻時間內不重複觸發、兩人同時舉手各自觸發。

### [~] T-14 [HUMAN] 真人錄影 fixtures
- deps：T-10
- 做什麼：`tools/record_fixture.py`。人工錄 SPEC 5 的 4 段影片，放 `fixtures/real/`，README 記錄拍攝條件與當事人同意。
- 驗收：`[HUMAN]` 影片存在。loop 只負責寫好工具並在 PROGRESS 請人工錄製。

## M2 生成介面（Mac 可完成）

### [x] T-20 Generator 介面與 Passthrough
- deps：T-01
- 做什麼：SPEC 4.5 介面、`PassthroughGenerator`（卡通化 + 主題調色 + 可設定延遲）。
- 驗收：輸入輸出尺寸一致；同輸入同參數輸出確定（可重現）；模擬延遲設定生效（誤差 < 5 ms）。

### [x] T-21 生成伺服器與遠端客戶端
- deps：T-20
- 做什麼：`avb-server` + `RemoteGenerator`（ZeroMQ，REQ/REP 或 DEALER/ROUTER，支援 JPEG 與 raw）、主題熱切換訊息、健康檢查、逾時處理。本機模式用 shared memory。
- 驗收：本機起伺服器（Passthrough 後端），客戶端 600 幀往返無遺失；伺服器被 kill 後客戶端 1 s 內回報異常、重啟後自動重連；量測並記錄本機往返延遲。

### [x] T-22 Conditioning
- deps：T-12, T-20
- 做什麼：SPEC 4.4（裁切框平滑、pose 骨架圖、canny；depth 留介面）。
- 驗收：合成 fixture 上裁切框抖動（相鄰幀位移標準差）比未平滑降低 ≥ 70%；骨架圖在已知 landmark 下像素位置正確；canny 只出現在遮罩內。

## M3 StreamDiffusion 後端（需要 CUDA）

### [x] T-30 [HUMAN] 基底模型選定
- deps：T-02
- 做什麼：loop 整理候選基底模型、LCM/Turbo 加速方式、ControlNet、主題 LoRA 的授權比較表（來源連結、授權名稱、商用條件、營收門檻），寫進 `DECISIONS.md` D-06 草案。人工核准後才能設為預設。
- 驗收：比較表完成並標明每項是否可商用、有無營收門檻；`[HUMAN]` 核准結果寫入 D-06。

### [~] T-31 StreamDiffusion img2img 後端
- deps：T-20, T-30（核准前可先用候選模型開發，但不得設為預設）
- 做什麼：SPEC 4.6 基本 img2img、固定 seed、可設定步數、延遲 import。
- 驗收：沒有 CUDA 時 import `avb.gen` 不失敗；`[CUDA]` 在 512×512 輸出合理影像（非全黑、非雜訊：影像統計檢查）且同 seed 可重現。

### [~] T-32 TensorRT、暖機、相似度過濾
- deps：T-31
- 做什麼：TensorRT 引擎建置與快取、啟動暖機、相似度過濾。
- 驗收：`[CUDA]` 第二次啟動不重建引擎；暖機後第一幀耗時 < 3 倍平均；靜止輸入時略過比例 > 50%。

### [~] T-33 ControlNet 與 LoRA
- deps：T-31, T-22
- 做什麼：pose / canny ControlNet（多個可疊加）、LoRA 載入與權重、主題熱切換（必要時背景重建再交換）。depth 模型若有可商用選項則一併接上（記錄授權），否則保留介面。
- 驗收：`[CUDA]` 換主題期間輸出不中斷（無黑幀、無例外）、切換 ≤ 1 s；ControlNet 開啟時姿態一致性提升：生成圖再跑 MediaPipe 姿態，與輸入姿態的關鍵點平均誤差比不開 ControlNet 時低。

### [~] T-34 生成效能量測
- deps：T-32, T-33
- 做什麼：`make bench` 加入生成段：不同解析度、步數、ControlNet 數量的 fps 與顯存。
- 驗收：`[CUDA]` 產出表格到 `reports/bench_gen.json` 並寫入 PROGRESS；在 RTX 4090 等級上至少有一組設定達到 ≥ 20 fps（未達標時列出瓶頸與方案，拆出優化任務）。

### [~] T-35 StreamDiffusionV2 實驗（選配）
- deps：T-34
- 做什麼：以相同介面接 StreamDiffusionV2（確認授權並記錄），比較 fps、flicker、warp_error。
- 驗收：`[CUDA]` 比較報告寫入 PROGRESS；由人工決定是否切換。
- 拆分（2026-12-06）：
  - [x] T-35.a 授權確認與整合評估（D-22）
  - [~] T-35.b 轉接器與比較報告。deps：T-35.a、T-42。原型轉接器已接（D-34）；延遲緩衝、restyle path、執行緒上限已接。flicker / fps 比較仍待 `[CUDA]`。商用授權仍見 D-22。

## M4 合成與主題

### [x] T-40 主題系統
- deps：T-20
- 做什麼：SPEC 4.9 `theme.toml` 結構與驗證、主題載入、熱重載（改檔即生效，開發用）；建立 3 個自創示範主題（自創隊伍名、配色、背景圖可先用程式產生的簡單漸層/幾何球場示意圖）。
- 驗收：缺欄位或型別錯誤時給出清楚錯誤；主題資料夾內出現被列入「禁用詞表」的品牌名稱時驗證失敗（禁用詞表放 `themes/_blocklist.txt`，由人工維護）。

### [x] T-41 合成器
- deps：T-40, T-12
- 做什麼：`person_on_plate` 與 `full_frame` 模式、遮罩對應到生成座標、羽化、調色、疊加框、鏡像最後做。
- 驗收：合成 fixture：背景區域輸出 = 背景圖（誤差 < 2/255）；遮罩羽化寬度符合設定；鏡像只做一次（對稱測試）；疊加框透明區不影響底圖。

### [~] T-42 時間穩定
- deps：T-41
- 做什麼：SPEC 4.8 光流時間混合、flicker 與 warp_error 指標。
- 驗收：用 Passthrough 加入人工雜訊（模擬逐幀生成閃爍）的合成 fixture：flicker 降低 ≥ 50%，且移動物體的拖影（真值位置與輸出邊緣的偏移）< 3 px；`[CUDA]` 在真生成上 flicker 相對未處理降低 ≥ 40%，結果寫入 PROGRESS。

### [x] T-43 放大
- deps：T-41
- 做什麼：SPEC 4.12 預設縮放 + 銳化；選配 AI 放大（授權確認後）。
- 驗收：輸出尺寸正確；1080×1920 預設放大在 Mac 上 < 5 ms/幀（`make bench`）。

## M5 應用

### [x] T-50 狀態機
- deps：T-12, T-13
- 做什麼：SPEC 4.13。
- 驗收：用合成 VisionResult 序列驅動所有轉移（含逾時、拒絕、生成異常 → MAINTENANCE → 恢復），每條轉移都有測試。

### [~] T-51 輸出
- deps：T-41
- 做什麼：SPEC 4.11 Window、File；Spout/Syphon/NDI 依平台實作（套件授權記錄）。
- 驗收：FileOutput 幀數與時間戳正確；Window 在無螢幕環境可用離屏/假視窗測試；`[HUMAN]` TouchDesigner 能收到 Spout/Syphon/NDI 畫面。

### [x] T-52 Headless 端到端
- deps：T-21, T-22, T-41, T-42, T-50, T-51
- 做什麼：`avb --source video.mp4 --generator passthrough --output file:out.mp4 --headless --sync`。
- 驗收：合成與真人 fixture（若有）都能跑完，輸出幀數一致，每幀 JSON log 含各階段耗時；Mac 上 Passthrough 模式 ≥ 30 fps（`make bench`）。

### [x] T-53 UI 疊加層與 HUD
- deps：T-52
- 做什麼：待機畫面、主題名稱、手勢提示、倒數、HUD。
- 驗收：UI 只出現在螢幕輸出、不出現在拍照擷取圖（像素測試）；HUD 數字與 log 一致。

### [ ] T-54 [HUMAN] 實機整合
- deps：T-53, T-34
- 做什麼：生成主機 + 相機 + 螢幕全流程。
- 驗收：`[HUMAN]` 單人、雙人、三人入鏡各 5 分鐘無當機；延遲主觀可接受；結果寫入 PROGRESS。

## M6 拍照

### [x] T-60 拍照流程
- deps：T-50, T-53
- 做什麼：SPEC 4.10 同意畫面、倒數、擷取、本機儲存、自動刪除。
- 驗收：未同意時不寫任何檔案（測試攔截檔案系統）；保存期限到期自動刪除（用假時鐘測）；擷取圖不含 UI。

### [x] T-61 分享模式
- deps：T-60
- 做什麼：「本機區網網頁 + QR code」與「只顯示不存」兩種模式；正式分享方式待 D-09。
- 驗收：區網網頁只提供有效期限內的照片、連結含隨機權杖；過期回 404。

### [x] T-62 品質評估面板
- deps：T-42
- 做什麼：SPEC 5 `tools/eval_panel.py`（並排影片 + 指標網頁），含 identity_proxy（SPEC 4.7）。
- 驗收：對 fixture 產出網頁與影片；指標數值有單元測試（已知輸入算出已知值）。

## M7 安全與合規

### [x] T-70 內容安全
- deps：T-52
- 做什麼：SPEC 4.14 NSFW 分類器（授權可商用，記錄）、不安全時的替代畫面、事件 log。
- 驗收：用公開且授權允許的測試圖或合成測試替身驗證流程（不在 repo 放不當影像）：判定不安全時輸出切換、log 有記錄、沒有存任何影像。

### [x] T-71 合規檢查清單｀｀
- deps：T-40, T-60
- 做什麼：`docs/COMPLIANCE.md`：告知同意文字範本、保存期限、品牌與肖像檢查清單、模型授權清單（由 manifest 自動產生）。
- 驗收：文件產出；`tools/check_licenses.py` 能輸出模型授權清單並嵌入此文件。

## M8 效能與穩定性

### [~] T-80 全流程 benchmark
- deps：T-52
- 做什麼：`make bench` 端到端：各階段 p50/p95、延遲、顯存峰值。
- 驗收：報告產出；`[CUDA]` 數字符合 SPEC 1 目標，不符合時列出瓶頸並拆出優化任務。

### [~] T-81 穩定性
- deps：T-21, T-50
- 做什麼：生成程序 watchdog、顯存不足降級、相機斷線重連、記憶體監控。
- 驗收：headless 連續 30 分鐘記憶體成長 < 5%；模擬生成程序崩潰後 10 s 內恢復到 IDLE；`[HUMAN][CUDA]` 實機連續 4 小時。

### [~] T-82 vision 在 1080p 相機輸入下的效能（由 T-80 拆出）
- deps：T-80
- 做什麼：相機 1920×1080 時，vision 執行緒 p50 40 ms，整條管線只剩 24 fps（Mac Passthrough）。MediaPipe 的輸入與分割遮罩的平滑改在縮小的影像上做（例如長邊 960），landmark 換算回原座標，遮罩最後才放大。
- 驗收：`make bench` 的 pipeline 階段（Mac、Passthrough、相機 1920×1080）輸出 ≥ 30 fps；縮小前後 landmark 誤差 < 2 px（合成或錄影 fixture），遮罩 IoU ≥ 0.97；既有的 vision 測試全部通過。

### [~] T-83 D-06 核准後的 NVIDIA 主機就緒（route C）
- deps：T-30, T-31, T-33, T-81
- 做什麼：D-06 主線（2026-12-06 人工核准）設為生成預設；manifest id 解析成鎖定版本的本地快照；NVIDIA 主機一鍵安裝（Windows / Linux）、環境檢查 `tools/doctor.py`、啟動器 `tools/run_booth.py`（supervisor 加 booth）；CUDA 測試改用核准的本地模型。
- 驗收：`GenConfig` 預設全部是 manifest 中 `approved = true` 的 id；後端把 manifest id 換成 `models/hf/<id>`，未下載時錯誤訊息附上 `fetch_models.py --generation`；安裝依賴不含 insightface 等禁用套件；`run_booth.py` 以 Passthrough 測試可啟動並乾淨結束；`make check` 通過；`[CUDA][HUMAN]` 在 NVIDIA 主機上跑完 `setup_nvidia.ps1`，doctor 顯示 READY，且看到真實生成畫面。

### [x] T-84 角色圖當 img2img 起點（已撤回，見 D-35）
- deps：T-40, T-52
- 做什麼：原 SPEC 4.9 / D-33 已撤回。現場只走鏡頭 restyle；`appearance = "character"` 載入失敗；示範主題 `controls = []`；刪除 `character.png`。
- 驗收：設 `appearance = "character"` 時 ThemeError 指出已移除；示範主題無 ControlNet；headless 生成起點是鏡頭畫面；`make check` 通過。

## M9 V2 整合修正（來源：shared/analysis/總報告.md，2026-12-07 靜態分析）

> 6 個角度的靜態分析整合後的修正項。總報告的編號（H*/M*/C*/D*）寫在每個任務後面。效能與畫質效果都尚未實測，`[CUDA]` 子項待 NVIDIA 主機。第六節「需要人工決策」的事項不在這裡定案，預設行為維持不變。

### [x] T-85 V2 chunk 例外時幀 id 不錯位（H1）
- deps：T-35
- 做什麼：`_decode` 丟例外時取出這個 chunk 的幀 id；`video is None`（管線延遲）分支維持不取出。
- 驗收：假 pipeline 在第 2 個 chunk 丟例外後，之後每張輸出的 `frame_id` 都是它真正來源的相機幀。

### [x] T-86 換人／換主題不殘留上一位的畫面（H2、H3、D4）
- deps：T-35, T-52
- 做什麼：`GenResult.pending`（還沒有生成結果）；V2 沒有解碼結果時回傳 `pending=True`，不回傳相機畫面；booth 收到 pending 時沿用上一張輸出。換主題保留最後一張。新增可選的 `reset_stream()`（V2 與 remote 實作，伺服器協定 `reset`）；booth 進入 IDLE 時重設生成串流並清掉 GenWorker 的最後結果。
- 驗收：第二位訪客進場後第一張輸出不是第一位訪客的生成畫面；換主題期間不輸出相機畫面；Passthrough／SD1.5 路徑行為不變。

### [x] T-87 V2 OOM 明確報錯、啟動與暖機時間一致（H6、H7、M11）
- deps：T-35, T-81
- 做什麼：V2 OOM 時報 `GenerationOOM`，暫停 `v2_oom_retry_s` 後才重試，不每 3 秒無限 reset；supervisor 的啟動上限可設定（`server.startup_s`，預設涵蓋載入＋暖機）；V2 暖機跑滿 3 個 chunk，逾時沒有輸出就報錯。
- 驗收：假 pipeline OOM 後 `generate()` 丟 `GenerationOOM`、health 帶訊息、期間不重新 prepare；暖機沒有輸出時丟 `GenerationError`。

### [x] T-88 remote 重連不重建 V2 串流；booth 不重複暖機遠端生成器（H9、C8）
- deps：T-21, T-35
- 做什麼：伺服器每個回覆帶 `boot_id`；客戶端只在 `boot_id` 改變時重送主題。V2 收到相同主題時不重建。booth 對 `remote://` 不再呼叫 `warmup()`。
- 驗收：一次逾時後伺服器沒重啟，主題不重送；伺服器重啟後主題會重送；`remote://` booth 啟動時伺服器只收到一次暖機（伺服器自己的）。

### [x] T-89 booth 只對新的生成幀做後製（H4、C5）
- deps：T-52, T-70
- 做什麼：`_finish` 依（來源幀 id、影像取樣指紋、主題、背景）快取上一次的合成結果，同一張生成圖不再重跑安全送件、生成圖分割與合成；safety 的 hold 改以「唯一幀」計數。
- 驗收：同一張生成結果連續兩個 tick 只分割與合成一次；新的生成結果一定重算；安全攔截仍然生效。

### [x] T-90 person_on_camera 合成省工（M4、C13）
- deps：T-40
- 做什麼：空場景背景的翻轉＋放大結果快取（背景沒變就重用），相機背景不做銳化；人像層只放大 bbox＋邊界。
- 驗收：輸出與原做法在人像區域內一致（容差內）；背景同一張時不重算；既有合成測試通過。

### [x] T-91 vision 省工（M5）
- deps：T-11, T-82
- 做什麼：拿掉沒有讀取者的 category mask 輸出；`Vision` 可在 IDLE 時跳過分割（booth 依狀態切換）。
- 驗收：IDLE 時不跑分割器、LIVE 時照常；`VisionResult` 對外欄位不變；既有 vision 測試通過。

### [~] T-92 V2 GPU 前處理與等待（M3、M9）
- deps：T-35
- 做什麼：uint8 經 pinned memory `non_blocking` 上傳後在 GPU 轉 bf16；整個 chunk 包在 `torch.inference_mode()`；GPU 執行緒改用 `Condition` 等新幀；V2 寬高必須是 16 的倍數。
- 驗收：寬高不是 16 倍數時建構失敗並給出建議值；新幀進來時 GPU 執行緒立即被喚醒（假 pipeline 測試）；`[CUDA]` 實機每 chunk 時間不變差。

### [~] T-93 sink refresh 改良（M2、C9、D2）
- deps：T-35
- 做什麼：refresh 時保留剛解好的 chunk 輸出；場景變化判斷先扣掉縮圖平均亮度（自動曝光不誤觸發）；health 回報最後一次 refresh 時間。
- 驗收：整體變亮的同一場景不觸發 refresh；觸發 refresh 的那個 chunk 仍會顯示；`[CUDA]` A/B `v2_refresh_changed = 0`。

### [~] T-94 V2 輸出節奏開關（M1、D1）
- deps：T-35
- 做什麼：`gen.v2_pace`（預設 false，維持「新解碼立即顯示」）：開啟時一個 chunk 的幀平均分配在 GPU 的 chunk 間隔內，最多多一個 chunk 的延遲。
- 驗收：開啟時同一 chunk 的幀不會在一個間隔內連續 pop；關閉時行為與現在相同；`[HUMAN][CUDA]` A/B 目視決定預設。

### [~] T-95 相機只保留最新幀（M6、C10）
- deps：T-10
- 做什麼：WebcamSource 設 `CAP_PROP_BUFFERSIZE=1`、可選 `camera.fourcc`（例如 MJPG）；即時模式用獨立抓幀執行緒只保留最新一幀，時間戳在抓到時記錄。
- 驗收：處理比相機慢時拿到的是最新幀（假 VideoCapture 測試）；不支援的屬性記入 `unsupported`；`[HUMAN]` 拍碼錶比較延遲。

### [x] T-96 資源釋放與 SD1.5 熱更新競態（M12）
- deps：T-52, T-31
- 做什麼：`BoothApp.close()` 個別保護每個物件；`from_config` 中途失敗時釋放已建立的資源；SD1.5 `load_theme` 熱更新與 `generate` 用同一把鎖。
- 驗收：其中一個 close 丟例外時其他仍被關閉；建構中途失敗時已開的資源被關閉。

### [x] T-97 CPU 執行緒上限可設定（M13、D9）
- deps：T-52
- 做什麼：`runtime.cpu_threads`（booth 與 server 各自，0 = 不限制），預設值維持現狀；在 numpy／cv2 import 前設定環境變數。
- 驗收：設定 0 時不呼叫 `limit_cpu_threads`；設定 n 時環境變數為 n。

### [~] T-98 V2 主題與文件（M8、C11、C12、C15）
- deps：T-40
- 做什麼：示範主題 prompt 只描述人物、拿掉否定詞（「no logos」）；V2 載入主題時對不使用的欄位（negative_prompt、seed、steps、guidance_scale）印一次警告；更新 D-23、D-34、授權表、CUDA_SETUP 的 fps 出處、nvidia 範本的過期註解。
- 驗收：主題 lint 通過、prompt 不含否定詞與背景描述；`make check` 通過。

### [~] T-99 V2 專用 bench（H5、C14）
- deps：T-80
- 做什麼：`tools/bench_v2.py`：依 PTS 以相機速率餵影片給 V2（本機或 remote），量只計新幀的 fps、幀間隔 p50/p95、最長定格、chunk ms、TTFF、sink refresh 次數；有 `nvidia-smi` 時取樣 GPU 使用率與顯存；跑 N 次取中位數，紀錄附設定。
- 驗收：用假 pipeline 在 Mac 可跑並輸出 `reports/bench_v2.json`；`[CUDA]` 在 NVIDIA 主機跑出基準。

### [x] T-100 條件找不到時記錄、條件歷史依生成器決定（低）
- deps：T-52
- 做什麼：`_conds` 找不到來源幀時記 `cond_miss`；非 V2 生成器的 `COND_HISTORY` 縮小。
- 驗收：log 出現 `cond_miss` 計數；SD1.5／Passthrough 只保留少量條件。

### [x] T-101 空場景背景只在確定沒人時更新（M15）
- deps：T-40
- 做什麼：連續 `cutout.plate_empty_frames` 幀沒有任何人（含未確認的 track）才更新空場景背景。
- 驗收：有人剛入鏡、尚未確認的幀不會被存成背景。

### [!] T-102 需要上游原始碼或 GPU 才能做的項目（M7、M10、H8、M14）
- deps：—
- 做什麼：strength／時間步對應與 `start_idx`（M7）、OOM 降級階梯（M10）、鎖定 V2 版本的安裝腳本（H8）、CLIP 等品質指標（M14，需先核准權重授權）。
- 狀態：BLOCKED，見 PROGRESS。

---

## 人工確認清單（loop 會在 PROGRESS 更新）
- T-14 錄製真人影片（含同意紀錄）
- T-30 核准基底模型與 LoRA 授權（D-06）
- T-51 TouchDesigner 收訊測試
- T-54、T-81 實機測試
- D-09 決定拍照分享方式
- 主題美術：自創隊伍、背景圖、疊加框（取代示範素材）
- M9（D-36）：V2 延遲目標、遮罩策略、`gen.v2_pace` 預設、V2 品牌安全替代、主題外觀（見 PROGRESS「M9 總結」）
- T-92..T-99 的 `[CUDA]`／`[HUMAN]` 子項（`make bench-v2`、A/B、目視）
