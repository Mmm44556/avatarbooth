# 生成品質與 QA 靜態分析（quality-eval）

- 分析範圍：分支 `feat/character-appearance`，HEAD `b544fec`（[T-35.b] 去掉泡泡人光暈）。
- 方法：**只做靜態閱讀**（Read / grep / git log），沒有執行任何程式或測試，也沒有 GPU 主機。
- 上游 `streamdiffusionv2` 套件不在本機。凡是涉及上游行為的推論都標「依上游文件/推測」。
- 所有關於實際畫面品質的結論都標「⚠️ 尚未實測」。本文件不是 `shared/eval_report.md` 評估報告，**沒有任何實測數字**。
- 目前 repo 沒有 `eval/` 資料夾，也沒有 `shared/config.yaml`，所以評估結果現在無法對應到設定版本（見 F-17）。

---

## 1. 能優化的地方（摘要清單）

1. **換人時會殘留上一位訪客的畫面**：IDLE→LIVE 時沒有重設 V2 串流、`GenWorker` 的最後結果，以及 V2 的 `_last`。新訪客一開始可能看到上一位訪客生成的人像，後續幾個 chunk 也會被舊的 KV cache／sink 影響（F-01、F-02）。品質和隱私都有問題。
2. **V2 輸出節奏不均**：每個 chunk 的 4 幀會在約 4 個 booth tick 內連續播完，然後停住等下一個 chunk，看起來像「快－停」的頓挫（F-03）。
3. **sink 重建的觸發條件太粗**：用的是整張畫面 32×18 縮圖的變化比例。人靠近、大動作或自動曝光都可能每 4 秒觸發一次重建。每次重建都會定格，也會讓風格跳一下（F-04）。
4. **只有場景改變才會重建，靜止畫面從不重建**：同一場景長時間不換時，沒有依時間定期重建的機制。另外，位置索引是否持續推進依上游推測，無法確認。30 分鐘以上的 drift 完全沒有量測（F-05、F-06）。
5. **V2 只吃 prompt**：`negative_prompt`（含 D-23 的品牌安全詞）、主題 `seed`、`steps`、`guidance_scale` 都沒有送進 V2。主題實際生效的 noise_scale 也沒有記錄（F-07、F-08）。
6. **主題 prompt 與合成模式衝突**：三個主題都是 `person_on_camera`（背景用真實相機畫面），prompt 卻要求「stadium／crowded／floodlights」。這可能讓生成背景出現觀眾，又被分割成人像貼回，也會造成人物光線和真實背景不一致（F-09）。
7. **遮罩取自生成畫面，但沒有時間平滑和保護**：沒有 EMA，沒有和相機遮罩交集，分割結果是空的時也沒有退回方案。邊緣可能閃爍，人可能整個消失，生成背景裡的路人可能被貼上（F-10）。
8. **空場景背景（clean plate）可能把人拍進去**：tracker 要連續 5 幀才確認有人，在那之前的幀被當成「沒人」。互動區外的人也不算人。結果可能在背景留下半個人的定格殘影（F-11）。
9. **person_on_camera 的背景模糊**：背景是生成解析度（672×384）的相機畫面放大約 2.8 倍，再做 unsharp 銳化，會放大噪點（F-12）。
10. **遮罩對不到來源幀時沒有記錄**：`_conds.get(frame_id, fallback)` 找不到時直接改用最新幀，不會留下任何紀錄（F-13）。
11. **評估工具不適用於 V2**：`eval_panel` 的條件設定、時間穩定、幀對齊都和 V2 實際路徑不同；凍結的重複幀還會把 flicker 算得很低（F-14）。
12. **缺少指標**：沒有風格符合度（CLIP）、沒有結構保留（SSIM／邊緣）、沒有長時間 drift、沒有合成後邊緣光暈的指標，也沒有依動作大小分開統計（F-15、F-16）。
13. **沒有基準比較**：沒有固定的 `eval/` 測試集、沒有設定版本紀錄、沒有和上一版比較並判定合格／不合格（F-17）。
14. **CUDA 測試只是煙霧測試**：V2 的 CUDA 測試只檢查輸出形狀。T-42 的 flicker 測試用的是 SD1.5 和幾何假人，不是 V2，也不是真人（F-18）。
15. **效能方面**：相機分割在 `mask="generated"` 時幾乎沒用到；重複幀每次都重新分割和合成；整張畫面放大，而不是只放大人像範圍（第 4 節）。

---

## 2. 發現

### F-01 換人時沒有重設 V2 串流與最後一張畫面（殘影、上一位訪客外流）⚠️ 尚未實測
- `src/avb/booth/state.py:173-178`：IDLE→LIVE 只送出 `RESET_TEMPORAL`。只有 `auto_rotate_themes` 開啟時才會再送 `NEXT_THEME`，而它的預設值是 `False`（`src/avb/booth/state.py:79`、`src/avb/config.py:150`）。
- `src/avb/booth/app.py:315-316`：`RESET_TEMPORAL` 只呼叫 `self.stabilizer.reset()`，而 V2 路徑的 stabilizer 本來就是關閉的（`src/avb/booth/app.py:245`）。
- 結果：V2 的 KV cache／attention sink、`_buf`、`_last` 都還是上一位訪客的。IDLE 期間 booth 不會呼叫 `generate()`（`src/avb/booth/app.py:496-503`），所以 sink 監看也不會因為「場景變空」而觸發。
- 推論：新訪客進場後，至少要連續 3 個 chunk 和 sink 有差異，加上 ≥4 s 冷卻（`src/avb/gen/streamdiffusion_v2.py:384-385`），才會重建。在那之前，舊訪客的內容可能混進新畫面（依上游文件/推測：sink 只在 prepare 時清除，見 PROGRESS 2026-12-07 的殘影紀錄）。

### F-02 進入 LIVE 的第一批輸出會是上一位訪客的生成畫面 ⚠️ 尚未實測（程式路徑可直接讀出）
- `src/avb/gen/streamdiffusion_v2.py:236-246`：`_out` 是空的時候會回傳 `self._last`（上一次的解碼），`frame_id` 用 `_last_id`。只有 `_reset_locked(keep_last=False)` 會清掉它（`:200-201`），而 IDLE→LIVE 不會呼叫。
- `src/avb/booth/app.py:152-154`、`:364-372`：`GenWorker._result` 在整個程序期間都不會清除。所以就算不是 V2，進 LIVE 的第一個 tick 也會把上一位訪客的最後結果拿去合成。
- `src/avb/booth/app.py:372`：舊的 `frame_id` 早就不在 48 幀的歷史裡，所以會退回用目前幀的 conditioning。用 clean plate 加上生成畫面分割時，上一位訪客的生成人像會被貼到空場景上，持續到新 chunk 解碼出來為止，約 0.3–1 s（依 PROGRESS 的 260–290 ms/chunk 和 single 模式的延遲推測）。
- 品質上，這是殘影或角色錯位；合規上，這等於把上一位訪客的長相顯示給下一位看（D-08 精神）。

### F-03 V2 的 chunk 輸出節奏不均（頓挫）⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:236-238`：每次 `generate()` 只取出 1 幀，而 booth 用相機的節奏（約 30 fps）呼叫它。
- `src/avb/gen/streamdiffusion_v2.py:367-371`：新 chunk 解碼出來後，未播完的幀直接清掉。
- PROGRESS 的 GPU 數據是 4 幀進、4 幀出、260–290 ms/chunk。照這個推算，4 幀會在約 133 ms 內播完，接著停約 140 ms 等下一個 chunk。平均雖然有 13–16 fps，但播放時間不均勻，動作看起來會一頓一頓的。
- `_report` 只記錄平均的 `shown fps`（`:392-406`），沒有記錄幀間隔的變異，所以抓不到這個問題。

### F-04 sink 重建的條件太粗，可能週期性定格和風格跳動 ⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:69-76`：比較的是 32×18 灰階縮圖上，差異超過 24 灰階的像素比例。
- `:65-66` 和 `src/avb/config.py:126-127`：門檻 0.25、最短間隔 4 s。
- `:349`：只看每個 chunk 的最後一幀輸入。`:376-390`：連續 3 個 chunk 超過門檻就 `_reset_locked(keep_last=True)`，畫面會定格。
- V2 路徑固定送整張相機畫面（`src/avb/booth/app.py:242-243`）。以下情況都可能讓 32×18 縮圖有超過 25% 的格子改變，而這些都不是殘影：
  - 人靠近鏡頭，佔畫面 30% 以上；
  - 揮手或跳動；
  - 相機自動曝光讓整張畫面變亮或變暗（PROGRESS 也提到建議手動曝光）。
- 每次重建會造成：
  - 定格，直到新串流解碼出來；第一個 chunk 要 chunk+1 幀，`:182-183`；
  - 新 sink 是當下的姿勢，動作持續大時會每 4 s 重建一次；
  - 重建前後風格和細節不連續。
- 測試只驗證「場景改變會重建」和「靜止不重建」（`tests/test_streamdiffusion_v2.py:376-415`），沒有測人動作大時的重建頻率。

### F-05 長時間 drift 沒有防護，也沒有量測 ⚠️ 尚未實測
- 除了「和 sink 差異大」以外，沒有依時間定期 re-prepare 的機制（`src/avb/gen/streamdiffusion_v2.py:376-390`）。同一個人站在同一位置很久時，串流會一直延續。
- `_LiveV2.process_chunk`（`:520-526`、`:544`）只在第一個 chunk 設定 `current_end`，之後沿用同一個值，註解寫「denoise_chunk advances internally after the first」。這取決於上游內部怎麼推進位置／KV cache 索引（依上游文件/推測）。如果推測錯誤，可能造成時間錯位或越來越嚴重的殘影。
- `tools/soak.py:67-125` 只量記憶體，預設用 Passthrough，素材是合成的幾何人形（`:82`），完全沒有品質隨時間變化的取樣。

### F-06 主題 strength 和實際生效的 noise_scale 可能不同 ⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:185-190`：先 `set_noise_scale(theme.strength)`，再 `prepare(prompt)`。
- `:503-504` 把值夾在 0.05–0.95 之間。
- `:541` 每個 chunk 都用 `encoded.noise_scale` 覆寫 `self._noise`。依上游文件/推測，V2 有依動作自動調整 noise 的機制，所以每個 chunk 實際的 noise 可能偏離主題設定。另外，`prepare()` 會不會重設 `inner.noise_scale` 也不確定。
- `health()` 和 `_report()` 都沒有輸出實際生效的 noise_scale（`:392-449`），所以「strength 調了沒效果」和「身分保留變差」都無法追查。

### F-07 V2 沒有使用 negative prompt（含品牌安全詞）、主題 seed、steps、guidance ⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:190`：只有 `prepare(theme.prompt)`。
- `src/avb/booth/theme.py:64`、`:314-316` 組出來的 `BRAND_SAFE_NEGATIVE`（logo、text、crest…），以及主題的 `deformed hands, extra fingers`，在 V2 路徑上都**沒有作用**。
- seed 用的是 `V2BackendConfig.seed=42`（`:58`），factory 沒有傳入主題 seed（`src/avb/gen/factory.py:80-92`）。所以主題 toml 裡的 `seed`、`steps`、`guidance_scale`（`themes/*/theme.toml:10-12`）在 V2 上都是假設定。
- 影響：
  - D-23 品牌安全的第 2 層在 V2 上失效，只剩 prompt 裡寫的 "no logos and no crest"；
  - 評估時改了主題 seed 也不會有任何變化，很容易誤判。

### F-08 球衣與五官的風格符合度和身分保留沒有任何指標 ⚠️ 尚未實測
- `src/avb/booth/metrics.py:197-202` 的 `identity_proxy` 只比較 5 個臉部比例。它在 `tools/eval_panel.py:103-111` 只取每張圖的第一張臉（`found[i][0]`），多人入鏡時可能拿 A 的臉和 B 比。
- 沒有 prompt 符合度（CLIP 文字—影像相似度），也沒有「球衣顏色是否符合主題」的簡單色彩指標。SPEC 4.7 提到的「臉部低強度混合」在 V2 路徑上沒有實作。

### F-09 主題 prompt 和 person_on_camera 合成方式衝突 ⚠️ 尚未實測
- `themes/nebula_comets/theme.toml:5`、`:8`：模式是 `person_on_camera`，prompt 是 "standing in a **crowded** football stadium at night, floodlights"。ember_foxes（`:4`、`:7`）和 jade_tide（`:4`、`:7`）的 prompt 也都寫了 stadium。
- 生成背景最後會被丟掉，換成真實相機畫面（`src/avb/booth/compositor.py:224-229`）。風險有三：
  - (a) 生成畫面中的觀眾或人形被 `gen_segmenter` 當成人，貼到真實背景上，出現「幽靈路人」（`src/avb/booth/app.py:405-413`）；
  - (b) 人物打上「夜間泛光」或「黃昏暖光」，和真實室內背景光線不一致，看起來像剪貼；
  - (c) 模型花力氣重畫背景，會提高整體畫面的變化量，進而提高 F-04 sink 重建被觸發的機率（推測）。

### F-10 生成畫面分割出來的遮罩沒有平滑、沒有交集、沒有退回方案 ⚠️ 尚未實測
- `src/avb/booth/app.py:405-413`：每幀對生成畫面跑一次 MediaPipe 分割，**直接**當作遮罩。這一步沒有經過 `MaskSmoother`（相機遮罩有平滑，`src/avb/core/vision.py:318`、`src/avb/core/filters.py:39-42`）。
- 擴散生成的邊緣每個 chunk 都在變，加上 selfie 模型對風格化畫面的信心值可能偏低，可能造成邊緣閃爍，或頭髮、手部被切掉（推測）。
- 沒有和相機遮罩做交集或膨脹後的交集，所以生成背景裡的人形會被留下（F-09 a）。
- 分割結果全空時（生成失敗或風格太強），人會整個消失，只剩 clean plate，而且沒有退回相機遮罩。
- `_gen_seg_ts += 33`（`:407`）是假時間戳，在 VIDEO 模式下會讓 MediaPipe 內部的時間平滑和真實時間不一致（推測）。
- `feather_alpha` 以 0.5 等高線為中心（`src/avb/booth/compositor.py:54-83`），漸層有一半落在輪廓外，所以仍然會混入 `feather_px/2` 寬的生成背景。示範主題的 `feather_px` 是 6–10（`themes/*/theme.toml:18-19`），影響很小，但不是零。

### F-11 clean plate 可能把正要進場的人或互動區外的人拍進去 ⚠️ 尚未實測
- `src/avb/booth/app.py:420-432`：只要 `vis.persons` 是空的，就每 15 幀更新一次空場景畫面。
- `src/avb/core/tracking.py:149`、`:173`：新出現的人要連續 5 幀被偵測到才會出現在 `persons`。`src/avb/core/vision.py:287`：互動區外的人一律被濾掉。
- 所以進場前 4 幀、只露出手臂（偵測不到姿態）、或站在互動區外的人，都可能被拍進「空場景」，成為背景裡一個定格的半透明人影，直到下次場景空下來才會更新。
- 有人在場時 plate 永遠不更新。如果展場光線隨時間改變（例如日照），背景和現場會越差越多（長時間 drift）。

### F-12 person_on_camera 的背景是低解析度放大加銳化 ⚠️ 尚未實測
- `src/avb/booth/compositor.py:224-229`：背景是 `cond.image`（生成解析度）或 clean plate（也是生成解析度，`src/avb/booth/app.py:432`），再放大到輸出解析度。
- `src/avb/booth/upscale.py:32-39`：放大前會先做 unsharp（sharpen 0.4）。對真實相機畫面來說，這會放大感光元件的噪點。
- 用 nvidia 範本的 672×384 放大到 1920×1080，約 2.86 倍（`config.nvidia.example.toml:19-20`）。PROGRESS（2026-12-07）也提到背景會比原相機糊。

### F-13 V2 回傳的 frame_id 對應和 conditioning 歷史都可能失準，而且找不到時不會記錄 ⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:365-371`：把來源幀 id 平均內插到輸出幀上，前提是上游輸出的 T 幀剛好對應這個 chunk 的輸入。第一個 chunk 是 5 幀進（`:182-183`），輸出幀數依上游而定（依上游文件/推測）。
- `src/avb/booth/app.py:53`：只保留 `COND_HISTORY = 48` 幀，約 1.6 s。
- `src/avb/booth/app.py:352`、`:372`：找不到時默默退回目前幀，日誌沒有 `cond_miss` 之類的欄位。使用 `mask="camera"` 時，這會直接造成遮罩和人像錯位，但沒有辦法偵測。

### F-14 `tools/eval_panel.py` 量不準 V2 路徑
- `tools/eval_panel.py:79-82`：`Conditioner` 用預設的 `follow_people=True` 和 pose 控制圖，`TemporalStabilizer()` 是開著的。V2 實際路徑則是整張畫面、沒有控制圖、stabilizer 關閉（`src/avb/booth/app.py:236-245`）。量到的不是現場的設定。
- `tools/eval_panel.py:93`：逐幀直接呼叫 `generate()`，沒有等 GPU。V2 是非同步的：
  - 第一個 chunk 出來前，回傳的是**相機原圖**（`src/avb/gen/streamdiffusion_v2.py:240`），identity 和 flicker 會變成「完美」；
  - 之後大部分呼叫拿到的是重複的同一幀，flicker 是 0。**指標會獎勵凍結的畫面。**
- `tools/eval_panel.py:98-102`：把 `raw`（較舊來源幀的解碼）和目前的 `c.image` 光流配對。V2 有幀延遲，光流配錯，`warp_error` 會失真。
- 量的是生成原圖，不是合成後的輸出。person_on_camera 的背景最後會被丟掉，所以全畫面 flicker 的參考價值有限，也量不到邊緣光暈。
- `ghost_extent` 有實作（`src/avb/booth/metrics.py:126-150`），但只在 `tests/test_temporal.py` 用到，eval_panel 沒有接上。

### F-15 缺少系統提示要求的評估面向
- 風格符合度（CLIP）：沒有。
- 結構保留（SSIM／邊緣圖）：沒有。`pose_error`（`src/avb/booth/metrics.py:37-65`）只在 ControlNet 測試用到，V2 沒有使用。
- 長時間 drift（每分鐘取樣，和前段比較）：沒有。
- 依動作大小分開統計：沒有。flicker 只看靜止像素（`src/avb/booth/metrics.py:91-105`），沒有大動作片段的對應指標。

### F-16 時間一致性指標沒有考慮 V2 特性
- `flicker`／`warp_error` 假設每一幀都是新的生成結果。V2 會重複上一張（F-03），應該先去掉重複，或用「新解碼幀」對齊來源幀 id 後再算。
- 沒有量測「播放間隔的不均勻程度」（jitter），也沒有量測 sink 重建造成的定格時間。

### F-17 沒有固定測試集、設定版本，也沒有基準比較
- `eval/` 不存在。fixtures 只有合成的幾何人形，真人 fixture（T-14）還沒錄（PROGRESS「待人工處理」）。
- `shared/config.yaml` 不存在，eval_panel 的輸出 `metrics.json`（`tools/eval_panel.py:175`）沒有記錄 git commit、設定雜湊或主題參數版本。
- 沒有和上一版比較、也沒有判定合格／不合格的流程。另外，CLAUDE.md 沒有明確的品質 SLO，只有 SPEC 1 的效能目標和 T-42 的「flicker 降低 40%」，品質門檻需要人工訂定。

### F-18 CUDA 測試沒有覆蓋 V2 的品質
- `tests/test_streamdiffusion_v2.py:417-433`：V2 的 CUDA 測試只檢查單幀輸出的形狀和 dtype。
- `tests/test_temporal.py:144-169`：真實生成的 flicker 測試用的是 SD1.5 `StreamDiffusionGenerator`、合成的幾何人形，而且只有 60 幀，和 V2 現場路徑無關。
- 單元測試的 `FakePipeline`（`tests/test_streamdiffusion_v2.py:19-39`）是逐幀反相、同步回傳，沒有模擬上游的延遲（single 模式會晚幾個 chunk）和輸出幀數不同的情況，所以 F-13 的對應問題測不到。

### F-19 輸出值域的假設（依上游文件/推測）⚠️ 尚未實測
- `src/avb/gen/streamdiffusion_v2.py:96-100`、`:551`：`decode_chunk` 回傳浮點數時，程式假設範圍是 0..1。如果上游回傳的是 Wan 慣用的 [-1, 1]，`clip(0,1)` 會把暗部全部壓成黑，結果就是 PROGRESS 提到的「輸出暗糊」。
- 輸入端明確轉成 [-1, 1]（`:518`），兩端的假設不對稱，值得在 GPU 上確認一次。

---

## 3. 建議

| # | 優先 | 建議 | 對應 | 實測狀態 |
|---|---|---|---|---|
| R-01 | 【高】 | IDLE→LIVE（以及 LIVE→IDLE）時重設生成串流：清空 `GenWorker._result`，V2 呼叫 `_reset_locked(keep_last=False)` 並重新 prepare，讓新訪客從乾淨的 sink 開始。可以新增 `Action.RESET_GENERATOR`，或讓 `RESET_TEMPORAL` 也重設生成器。需要補單元測試：第二位訪客的第一幀不得是第一位訪客的生成結果 | F-01、F-02 | 修正邏輯可在 Mac 用假 pipeline 測；畫面效果 ⚠️ 尚未實測 |
| R-02 | 【高】 | 建立 V2 專用的評估流程（新的 `eval/` 腳本，不改 eval_panel 的語意）：(1) 用 V2 實際的 restyle 設定（`follow_people=off`、不用控制圖、stabilizer 關閉）；(2) 依 PTS 的即時節奏餵幀，或改用同步的「一次餵一個 chunk 並等解碼」模式；(3) 只對「新解碼幀」計算指標，並用回傳的來源幀 id 對齊相機幀；(4) 同時量生成原圖和**合成後輸出** | F-14、F-16 | 指標本身可在 Mac 驗證；V2 數字 ⚠️ 尚未實測 |
| R-03 | 【高】 | 補上指標：CLIP 文字—影像相似度（每個 prompt 分開算；權重授權必須可商用並記入 DECISIONS／manifest）；人像遮罩內的 SSIM 和邊緣圖 F1（結構保留）；每分鐘取樣，以前 1 分鐘為基準算 drift 斜率；播放間隔的 p95 和最長定格；sink 重建次數／分鐘；邊緣光暈指標（遮罩外 N px 的環帶內，輸出和 clean plate 的差異） | F-08、F-15、F-16 | ⚠️ 尚未實測 |
| R-04 | 【高】 | 建立並版本化 `eval/` 測試集，包含靜態、慢動作、快動作與靠近鏡頭、場景切換或換人、≥30 分鐘長片段；真人素材依 T-14 取得同意，放在 git 外。每次評估都記錄 commit、`config.toml` 雜湊和主題參數，輸出到 `shared/eval_report.md` 並和上一版比較 | F-17 | 需要 [HUMAN] 錄影與 GPU |
| R-05 | 【高】 | 主題 prompt 改成只描述人物（球衣、髮型、光線方向要符合現場），拿掉 "stadium／crowded"；或者把背景類主題改成 `full_frame`。nebula_comets 的 "crowded" 優先處理 | F-09 | ⚠️ 尚未實測 |
| R-06 | 【中】 | 生成畫面的遮罩：(a) 和膨脹後的相機遮罩交集，去掉生成背景裡的人形；(b) 加上輕量 EMA 或用前一幀遮罩做時間平滑；(c) 生成遮罩面積比相機遮罩小很多（例如 <30%）時，退回相機遮罩，避免人整個消失；(d) 時間戳改用來源幀的 PTS | F-10、F-09 | ⚠️ 尚未實測 |
| R-07 | 【中】 | sink 重建改看「非人像區域」的變化，或改用曝光正規化後的變化（例如先扣掉縮圖平均亮度），避免人靠近、揮手、自動曝光觸發重建；同時把重建次數和定格時間寫進 health 與日誌，作為 QA 指標 | F-04 | ⚠️ 尚未實測 |
| R-08 | 【中】 | V2 輸出節奏：可選擇加一個最小的播放節拍器，把一個 chunk 的幀平均分配到 GPU 的 chunk 間隔，最多增加一個 chunk 的延遲。用 R-03 的幀間隔 p95 做 A/B，和延遲 SLO 一起取捨 | F-03 | ⚠️ 尚未實測 |
| R-09 | 【中】 | 在 health 和 `_report` 輸出每個 chunk 實際生效的 noise_scale（`encoded.noise_scale`）；在 GPU 上確認 `prepare()` 會不會覆寫 noise_scale，以及 `decode_chunk` 的輸出值域 | F-06、F-19 | ⚠️ 尚未實測（依上游推測） |
| R-10 | 【中】 | 確認上游 API 支不支援 negative prompt 和 seed。不支援的話：在 D-34 記錄 V2 路徑沒有品牌安全負面詞；主題載入時對 V2 用不到的欄位發出警告；品牌安全改靠 prompt 用詞、NSFW 以外的標誌偵測（另案），以及人工審核 | F-07 | 依上游文件/推測 |
| R-11 | 【中】 | clean plate：只有在連續 N 秒（例如 ≥1 s）沒有姿態偵測，而且相機遮罩（如果有）面積接近 0 時才更新；偵測要包含互動區外的人和還沒確認的 tentative track。建議也開手動曝光 | F-11 | ⚠️ 尚未實測 |
| R-12 | 【中】 | 長時間 drift 防護：沒有人時（IDLE）或每 N 分鐘做一次背景 re-prepare，搭配 R-01。另外用 30 分鐘以上的 soak 加 R-03 的 drift 斜率量測 | F-05 | ⚠️ 尚未實測 |
| R-13 | 【低】 | person_on_camera 背景改用原解析度的相機幀（歷史裡另外保存來源 rgb 的參照，或只保存 clean plate 的原解析度版本），而且背景不做 unsharp | F-12 | ⚠️ 尚未實測 |
| R-14 | 【低】 | `_conds` 找不到來源幀時，在日誌記錄 `cond_miss`，並統計比例；`FakePipeline` 加一個「延遲 k 個 chunk、輸出幀數 ≠ 輸入幀數」的版本，測試 id 對應 | F-13、F-18 | 可在 Mac 測 |
| R-15 | 【低】 | `identity_proxy` 多人時依位置配對臉，不要固定取 `[0]`；也加上簡單的球衣主色和主題 tint 色差（色彩風格符合度的低成本代理） | F-08 | ⚠️ 尚未實測 |
| R-16 | 【低】 | 新增 V2 的 `[CUDA]` 品質測試：固定的錄影素材，flicker（去重複後）、結構 SSIM、CLIP 分數不得比基準差超過 X%。X 需要人工依實測訂定 | F-18 | 需要 GPU |

---

## 4. 哪些是可以不需要的（可移除或停用以提升效能）

| 項目 | 位置 | 理由 | 對品質的風險 |
|---|---|---|---|
| V2 restyle 加上 `cutout.mask="generated"` 時的**相機人像分割** | `src/avb/booth/app.py:777`（`segment=not restyle or cutout`）；用到 camera mask 的地方只剩 `:402-404`（full_frame 或 safety 擋下時） | 合成用的是生成畫面的分割（`:405-413`），相機遮罩幾乎用不到，等於每幀多跑一次 MediaPipe selfie 和 EMA，而且是在 CPU 上 | 中：如果採用 R-06（交集或退回方案），相機遮罩就變成有用，應該保留。**二擇一**：不採 R-06 就關掉；採 R-06 就保留。safety 擋下時的退回只需要 full_frame 遮罩 |
| **重複幀的生成畫面分割與合成** | `src/avb/booth/app.py:364-372`、`:405-413`；V2 在兩個 chunk 之間會重複回傳同一張 `_last`（`src/avb/gen/streamdiffusion_v2.py:239-246`） | 依 F-03 的推算，約一半的 tick 拿到的是同一張圖，卻每次都重新分割、調色、放大、合成。可以用 `(frame_id, id(image))` 快取上一次的合成結果 | 低：輸出完全相同。要注意的是 overlay 和 UI 仍然要每幀疊（UI 本來就在合成之後） |
| **人像層整張放大** | `src/avb/booth/compositor.py:241-242` | 只有 bbox 內的像素會被用到，卻把整張生成畫面和 alpha 放大到 1920×1080。可以只放大 bbox 加邊界 | 低：邊界留 2–3 px 就不會產生接縫 |
| **相機背景的 unsharp 銳化** | `src/avb/booth/upscale.py:33-35`（由 `src/avb/booth/compositor.py:228` 呼叫） | 對真實相機畫面銳化會放大噪點，沒有好處，還多一次 GaussianBlur | 低：背景會稍微柔一點，但本來就比較糊（F-12） |
| **V2 路徑上的 TemporalStabilizer 呼叫** | `src/avb/booth/app.py:245`、`:390` | 已經停用（`enabled=False` 時直接 return），成本可以忽略。不需要再拿掉，只需在 eval 中別再用它（F-14） | 無 |
| **Similarity filter** | `src/avb/gen/factory.py:23-29` | V2 已經排除，SD1.5 路徑仍需要 | 不建議再動 |
| **主題中 V2 用不到的欄位**（`seed`、`steps`、`guidance_scale`、`negative_prompt`） | `themes/*/theme.toml:8-12` | 對 V2 沒有作用（F-07），留著會讓人以為有效 | 無效能影響。建議改成發出警告，不要刪（SD1.5 路徑仍會用到） |
| **每 5 秒的 console 報告** | `src/avb/gen/streamdiffusion_v2.py:297-299` | 成本極低 | 不建議移除，它是目前唯一的 V2 現場觀測手段 |

不建議為了效能拿掉的項目：NSFW 安全檢查（合規需要，可以調高 `every_n`，但目前 nvidia 範本已經是 8，再高風險更大）、sink 重建（拿掉會讓殘影回來，應該改進條件，見 R-07）、stall 偵測。

---

## 5. 尚未實測的結論清單

以下全部來自靜態閱讀，**⚠️ 尚未實測**，必須在 NVIDIA 主機上用固定素材驗證：

1. F-01／F-02：換人後新訪客會看到上一位訪客的生成畫面或殘影（程式路徑確定，實際可見時間和程度未量）。
2. F-03：V2 每個 chunk 播放時「快－停」頓挫，而且肉眼看得出來。
3. F-04：人靠近、揮手或自動曝光會觸發 sink 重建，頻率和定格時間未知。
4. F-05：30 分鐘以上同一場景會 drift；`current_end` 的處理是否正確（依上游文件/推測）。
5. F-06：實際生效的 noise_scale 偏離主題 strength（依上游文件/推測）。
6. F-07：V2 不吃 negative prompt 和 seed（依上游 API 推測；本專案程式確定沒有傳入）。
7. F-09：stadium／crowded 的 prompt 在 person_on_camera 下產生幽靈路人和光線不一致。
8. F-10：生成畫面遮罩的邊緣閃爍、人物消失、`feather_px/2` 的殘留光暈。
9. F-11：clean plate 拍進正要進場的人或互動區外的人。
10. F-12：背景模糊和銳化噪點的可見程度。
11. F-13：上游輸出幀數和延遲導致來源幀 id 對應錯誤，或超出 48 幀歷史的比例。
12. F-19：`decode_chunk` 的輸出值域假設錯誤，造成畫面偏暗（依上游文件/推測）。
13. 第 4 節各項移除或快取後實際省下的 CPU 時間（Mac 可以量部分，GPU 主機為準）。
14. 生成解析度 672×384 不是 V2 官方解析度（512²／832×480），對品質的影響（依上游文件/推測）。
