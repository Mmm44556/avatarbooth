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
狀態：**未核准**。下面是 T-30 整理的草案（資料取自 2026-12-06 的 Hugging Face 模型卡 / LICENSE 檔、GitHub API）。人工核准前，任何生成權重都不得設為預設（check_licenses 會強制）。授權解讀不是法律意見，商用前請法務確認。

### 前提問題（2026-12-06 人工回答）
- 回答：1 = **沒有超過**（Stability Community License 的模型註冊後可以商用）；2 = **可以接受**（OpenRAIL 使用限制寫進場地使用條款）。
- 主線方案本身仍待人工明確核准；核准前生成權重維持 `approved = false`。

1. **公司（含關係企業）年營收是否超過 US$1M？** 超過的話，Stability AI Community License 的模型（SD-Turbo、SDXL-Turbo、SD3.5）要另外取得 Enterprise 授權。
2. 能不能接受 OpenRAIL 系列授權的「使用限制」（Attachment A：禁止違法、傷害、未經同意的個資利用等）？以服務形式提供時，要把這些限制寫進使用條款或場地告知。

### 生成管線
| 項目 | 來源 | 授權 | 商用 | 營收門檻 / 條件 |
|---|---|---|---|---|
| StreamDiffusion（原版） | github.com/cumulo-autumn/StreamDiffusion | Apache-2.0 | ✅ | 無；但 2024-12 後沒有更新 |
| StreamDiffusion（Daydream 分支） | github.com/daydreamlive/StreamDiffusion | Apache-2.0 | ✅ | 無；維護中（2026-03），T-31 優先評估。livepeer/StreamDiffusion 已封存 |
| StreamDiffusionV2 | github.com/chenfengxu714/StreamDiffusionV2 | Apache-2.0 | ✅ | 無（T-35） |

### 基底模型與加速
| 候選 | 來源 | 授權 | 商用 | 營收門檻 / 條件 | 備註 |
|---|---|---|---|---|---|
| **SD 1.5** | huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 | CreativeML OpenRAIL-M | ✅ | 無門檻；使用限制必須傳遞給下游 | RunwayML 原 repo 已下架，這是社群鏡像，授權不變。512² 原生，ControlNet 生態最完整 |
| LCM-LoRA SD1.5 | huggingface.co/latent-consistency/lcm-lora-sdv1-5 | OpenRAIL++ | ✅ | 無門檻；使用限制 | 1–4 步 |
| TCD-LoRA SD1.5 | huggingface.co/h1t/TCD-SD15-LoRA | MIT（標示） | ✅ | 無 | 1–4 步；套在 SD1.5 上仍受 OpenRAIL-M 約束 |
| Dreamshaper 8（SD1.5 微調） | huggingface.co/Lykon/dreamshaper-8 | CreativeML OpenRAIL-M | ✅ | 同 SD1.5 | 第三方微調，訓練資料來源不明，品牌風險較高 |
| **SDXL base 1.0** | huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML OpenRAIL++-M | ✅ | 無門檻；使用限制 | 畫質較好，運算量約 SD1.5 的數倍 |
| LCM-LoRA SDXL | huggingface.co/latent-consistency/lcm-lora-sdxl | OpenRAIL++ | ✅ | 無門檻 | |
| SDXL-Lightning | huggingface.co/ByteDance/SDXL-Lightning | OpenRAIL++ | ✅ | 無門檻 | 1–8 步 |
| SD-Turbo（SD2.1） | huggingface.co/stabilityai/sd-turbo | Stability AI Community License（2024-07-05） | ⚠️ 有條件 | 年營收 < US$1M；商用要到 stability.ai/community-license 註冊；要附授權與 Notice，並標示 "Powered by Stability AI" | HF 標籤和模型卡文字不一致（D-06 原注意事項），以 LICENSE.md 為準；SD2.1 的 ControlNet 授權不明（見下） |
| SDXL-Turbo | huggingface.co/stabilityai/sdxl-turbo | 同上（LICENSE.md 是 Community License；HF 標籤仍寫 `sai-nc-community`） | ⚠️ 有條件 | 同上 | 原生 512²，1–4 步；可搭配 xinsir 的 SDXL ControlNet |
| SSD-1B / Segmind-Vega / VegaRT | huggingface.co/segmind/* | Apache-2.0（標示） | ⚠️ | 由 SDXL 蒸餾而來，上游 OpenRAIL++ 的使用限制可能仍適用 | 比 SDXL 輕；ControlNet 相容性需實測 |
| SDXS-512 | huggingface.co/IDKiro/sdxs-512-0.9 | OpenRAIL++ | ✅ | 使用限制 | 一步生成、非常快；ControlNet 要用專屬版本 |
| SD 3.5 Medium / Large Turbo | huggingface.co/stabilityai/stable-diffusion-3.5-* | Stability AI Community License | ⚠️ | 同 SD-Turbo | 太重，不適合即時 |
| FLUX.1-schnell | huggingface.co/black-forest-labs/FLUX.1-schnell | Apache-2.0 | ✅ | 無 | 12B，4090 上不可能即時，不考慮 |
| Sana-Sprint 0.6B | huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers | Apache-2.0（Gemma-2 文字編碼器另受 Gemma Terms of Use 約束） | ⚠️ | Gemma 禁止用途政策 | 不相容 StreamDiffusion，列為日後研究 |

### ControlNet / 前處理 / 其他
| 項目 | 來源 | 授權 | 商用 | 備註 |
|---|---|---|---|---|
| ControlNet v1.1 openpose / canny / depth（SD1.5） | huggingface.co/lllyasviel/control_v11p_sd15_openpose（及 canny、f1p_sd15_depth） | OpenRAIL | ✅ | 搭配 SD1.5 |
| xinsir ControlNet openpose / canny（SDXL） | huggingface.co/xinsir/controlnet-openpose-sdxl-1.0、controlnet-canny-sdxl-1.0 | Apache-2.0 | ✅ | 搭配 SDXL / SDXL-Turbo |
| diffusers ControlNet canny SDXL | huggingface.co/diffusers/controlnet-canny-sdxl-1.0 | OpenRAIL++ | ✅ | |
| thibaud ControlNet openpose SDXL | huggingface.co/thibaud/controlnet-openpose-sdxl-1.0 | other：「refers to the OpenPose's one」 | ⛔ | CMU OpenPose 授權為非商用 |
| thibaud ControlNet SD2.1（openpose、canny…） | huggingface.co/thibaud/controlnet-sd21-*-diffusers | other：「refers to the preprocessors' ones」 | ❓ | 授權指向前處理器；openpose 非商用。若選 SD-Turbo，需要法務確認，或改用 canny |
| OpenPose / DWPose 前處理器 | — | 非商用 / 依賴 | ⛔ | 不使用：pose 圖由 MediaPipe（Apache-2.0）自己畫（T-22） |
| Depth Anything V2 **Small** | huggingface.co/depth-anything/Depth-Anything-V2-Small-hf | Apache-2.0 | ✅ | depth ControlNet 用這個 |
| Depth Anything V2 Base / Large | 同系列 | CC-BY-NC-4.0 | ⛔ | 非商用 |
| DPT-Hybrid MiDaS | huggingface.co/Intel/dpt-hybrid-midas | Apache-2.0 | ✅ | depth 備選 |
| TAESD / TAESDXL | huggingface.co/madebyollin/taesd、taesdxl | MIT | ✅ | StreamDiffusion 常用的小型 VAE，加速解碼 |
| Wan2.1-T2V-1.3B | huggingface.co/Wan-AI/Wan2.1-T2V-1.3B | Apache-2.0 | ✅ | StreamDiffusionV2 用（T-35） |

### 明確不可用
- `KBlueLeaf/kohaku-v2.1`：**CC-BY-NC-ND-4.0**。這是 StreamDiffusion 範例的預設模型，T-31 不得沿用。
- `jasperai/flash-sd`（CC-BY-NC-4.0）、FLUX.1-dev（非商用授權）、Hyper-SD（模型卡未標授權，不明即不用）、InsightFace 系列（D-04）。

### 主題 LoRA
- 一律自行訓練，訓練素材必須是自有或已取得授權的自創視覺（D-05）；在 SD1.5 / SDXL 上訓練的 LoRA 是衍生作品，沿用基底授權的使用限制。
- 不使用 Civitai 等平台的第三方 LoRA，除非模型頁明確允許商用，並把授權存檔。

### 建議（供人工決定）
1. **v1 主線：SD 1.5 + LCM-LoRA（或 TCD-LoRA）+ ControlNet v1.1（openpose / canny）+ TAESD**，depth 用 Depth Anything V2 Small。理由：沒有營收門檻、ControlNet 全部可商用、最快、StreamDiffusion 支援最成熟。代價：畫質比 SDXL 低；OpenRAIL-M 的使用限制要寫進使用條款。
2. **畫質比較組：SDXL（或 SDXL-Turbo）+ xinsir ControlNet**。T-34 在 4090 上量 fps，達標才考慮。SDXL-Turbo 只有在年營收 < US$1M 並完成註冊時可用。
3. 不建議 SD-Turbo：SD2.1 的 pose ControlNet 授權不明。
4. 核准後：把選定的權重加入 `models/manifest.toml`（url + sha256），標記 `approved = true`，並把 `CreativeML OpenRAIL-M`、`OpenRAIL`、`OpenRAIL++` 等加到 `tools/license_policy.toml` 的 `allow_models`。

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

## D-18 StreamDiffusion 版本與安裝（T-31）
- 使用 Daydream 維護的分支 `daydreamlive/StreamDiffusion`（Apache-2.0），鎖 commit `4c90d9e`。原版 2024-12 後沒有更新；livepeer 分支已封存。
- 不放進 `uv.lock`：`setup.py` 要求先裝好 CUDA 版 torch，又依賴 git 上的 diffusers 分支，會讓 Mac 上的 lock 失敗。生成主機依 `docs/CUDA_SETUP.md` 另外安裝。
- 自己產生控制圖（T-22），不使用分支內建的前處理器（其中 openpose / FaceID 等有授權疑慮）。

## D-19 相似度過濾自己做，不用 StreamDiffusion 內建的（T-32）
- 上游的 `SimilarImageFilter` 用沒有設 seed 的 `random.uniform` 決定要不要略過，結果無法重現，也不會回報哪一幀被略過。因此後端一律 `enable_similar_image_filter=False`，改用 `gen/similarity.py` 的決定性過濾器，任何 Generator 都適用（Passthrough 也一樣，Mac 上可以測）。
- 判斷依據同時包含輸入圖與 pose 控制圖：人只動手臂時 pose 圖會變，就算整體畫面差不多也不會略過。
- 遠端模式只在伺服器端過濾。

## D-20 TensorRT 授權（T-32）
- TensorRT 是 NVIDIA 專屬授權（NVIDIA Software License Agreement / TensorRT SLA），不是開源授權，所以不進 `uv.lock`，生成主機依 `docs/CUDA_SETUP.md` 另外安裝。
- 解讀：在公司自有、自行營運的生成主機上安裝與使用，屬於「使用」，不是「散布」。若將來把整機或軟體賣給客戶（散布 TensorRT runtime），要另外確認 SLA 的散布條款。**這是工程端的解讀，不是法律意見；請法務確認。**
- TensorRT 是選配：`gen.acceleration` 預設 `xformers`，不裝 TensorRT 也能跑（較慢）。

## D-21 ControlNet 與換主題（T-33）
- 控制圖由我們自己產生（T-22），ControlNet 一律使用 `passthrough` 前處理器，不使用分支內建的 openpose / depth 前處理器，避免夾帶授權不明的權重。
- 換主題時，LoRA 或 ControlNet 組合改變一律背景重建再交換；只改參數時熱更新。換主題的過程中不允許出現黑幀或停頓。
- depth：目前不接。候選是 Depth Anything V2 **Small**（Apache-2.0）；同系列的 Base / Large / Giant 是 CC-BY-NC-4.0，禁用。另外搭配 ControlNet v1.1 depth（OpenRAIL）。正式接入前要在 manifest 記錄並經 D-06 核准。

## D-22 StreamDiffusionV2 授權與整合評估（T-35.a）
- 查證來源：GitHub `chenfengxu714/StreamDiffusionV2` @`6961a5c`（2026-09-14）、Hugging Face API、CausVid repo 的 LICENSE.md。
- 授權：
  - 程式碼標示 Apache-2.0（LICENSE、pyproject）。
  - 權重 `jerryfeng/StreamDiffusionV2` 在 HF 標 apache-2.0。
  - 基底 `Wan-AI/Wan2.1-T2V-1.3B` 是 apache-2.0。
  - TAEHV 解碼器是 MIT。
- **疑慮**：README 寫明 Causal DiT「builds upon CausVid」，而 CausVid（`tianweiy/CausVid`）的授權是 **CC-BY-NC-SA 4.0**（非商用）。推論程式中的 `models/wan/causal_model.py` 沒有標註來源，無法從原始碼確認是否有沿用 CausVid 的程式碼。依 LOOP 規則「授權不明確的東西不准進 runtime」，**暫不整合**，請人工（法務）判斷。
- 整合評估（供決定時參考）：
  - 以 chunk 為單位處理：每次 4 × `num_frame_per_block` 幀，延遲至少一個 chunk。預設 480×832、16 fps 輸出。
  - 只支援 Linux。
  - 鎖 `diffusers==0.35.1`、`numpy==1.24.4`，和 StreamDiffusion 的環境衝突，所以只能放在獨立的 `avb-server` 程序，用 T-21 協定連接。轉接器要做「逐幀進、逐幀出」的緩衝。
- 結論：等授權決定後再做 T-35.b。主線維持 StreamDiffusion（D-18）。

## D-23 主題格式與品牌安全（T-40）
- `theme.toml` 採嚴格 schema（未知欄位即錯誤），避免拼錯欄位名時默默套用預設值。
- 品牌安全分三層：
  1. 禁用詞表擋文字和檔名。
  2. 固定的負面提示詞壓低模型生成標誌和文字的機率。
  3. 圖片內容由人工審核。
- 示範主題的圖片用程式繪製，不用生成模型，可以重現，也確定沒有任何第三方素材。正式美術由人工提供（PROGRESS 待人工處理）。

## D-24 鏡像與合成順序（T-41）
- 視覺、conditioning、生成都使用**未鏡像**的相機影像，所以 landmark 左右、手勢、ControlNet 姿態方向都正確。
- 鏡像在合成器內做一次，只翻轉相機衍生的圖層（生成圖和遮罩）。背景板與疊加框是設計好的素材，永遠不翻，裡面的文字（例如隊名）才看得懂。對左右對稱的主題，結果等同於把整張成品翻轉一次。
- 調色和邊緣光只作用在人像，背景板保持設計原樣。full_frame 模式則調整整張畫面。

## D-25 輸出（T-51）
- 視窗用 OpenCV `imshow`，不用 pygame：OpenCV 已經是依賴，可以少一個套件，全螢幕、移動視窗、讀按鍵也都夠用。
- 舞台輸出套件（全部是選配、延遲 import、不進 uv.lock）：
  - Spout：`SpoutGL` 0.1.2，BSD-3-Clause，只支援 Windows。
  - Syphon：`syphon-python` 0.2.0，MIT（GitHub LICENSE），只支援 macOS。Syphon framework 本身是 BSD-2。
  - NDI：`ndi-python` 6.3.2.6 是 MIT 包裝，但底層的 **NDI SDK / Runtime 是 Vizrt 的專屬授權**。可以免費使用，但有商標與標示要求，散布時也有條款。商用前請人工確認 NDI SDK 授權條款。
  - 第二螢幕定位：`screeninfo` 0.8.1，MIT。
- 輸出影片採固定幀率，依時間戳放置（缺幀重複、太早到丟棄），讓 headless 輸出和輸入時間軸對得上。

## D-26 管線執行緒模型（T-52）
- 兩段管線：讀取 + vision 一個執行緒，其餘工作在主執行緒。MediaPipe 和 OpenCV 執行時會釋放 GIL，所以吞吐量取決於最慢的那一段，而不是各段相加；而且順序固定、結果可重現。
- `--sync`：不丟幀、生成同步，供 headless 測試與錄影使用。即時模式：丟舊幀，生成用最新請求優先的 worker。
- 生成結果一律和產生它的請求的 conditioning 配對（遮罩、相機輸入），不拿最新一幀的遮罩去配舊的生成圖。

## D-27 內容安全（T-70）
- 分類器：AdamCodd/vit-base-nsfw-detector（Apache-2.0；基底 google/vit-base-patch16-384 也是 Apache-2.0），用同 repo 的 int8 ONNX（88 MB，固定 commit 8587de99），由 onnxruntime（MIT）執行。不用 CompVis safety checker，因為模型卡沒有標授權。
- 模型卡自己註明：在生成影像上表現較差（準確率 0.86），而且偏嚴格（露肩、大面積皮膚也會判 NSFW）。所以門檻做成設定值 `safety.threshold`（預設 0.6），要用實機生成結果調整（[HUMAN]）。
- 一律 fail closed：
  - `safety.checker="auto"` 時，只要是真正的生成器（streamdiffusion、remote），找不到分類器就拒絕啟動；只有 passthrough 不檢查，因為它只是調色後的相機畫面。要關掉檢查必須明確設 `"none"`。
  - 分類器發生錯誤時，當作不安全處理。
- 判定不安全時，改顯示生成器當時看到的相機裁切圖，走同一條合成路徑，所以會套上主題調色。同時清空時間混合的歷史，並在之後的 `hold_frames` 幀（預設 15）繼續替換，避免分數在門檻附近跳動時閃出畫面。
- 執行時機：
  - sync / headless：每幀在顯示前檢查，結果可重現。
  - 即時模式：背景執行緒檢查最新一幀。M4 CPU 上一次檢查 73 ms，同步檢查會讓 fps 減半；代價是一張未檢查的幀最多可能顯示一次檢查的時間（約 2–3 幀）。NVIDIA 主機安裝 onnxruntime-gpu 後應該能做到每幀同步檢查（待 CUDA 量測）。CoreML 在這張圖上反而比較慢（292 ms），所以不使用。
- log 只記數字（`safety`、`safety_score`、`stages_ms.safety`），不存任何影像。

## D-28 合規文件（T-71）
- `docs/COMPLIANCE.md` 是給營運者、場地方和法務看的文件。第 6 節的模型授權表由 `tools/check_licenses.py --embed` 從 manifest 產生；`make check` 會比對，manifest 改了而文件沒有重新產生就失敗，避免文件過期。
- 畫面同意文字以 `ui.py` 的 `STRINGS` 為準；測試會確認文件中的範本和程式文字一致（保存期限依預設值帶入）。

## D-29 全流程 benchmark（T-80）
- `make bench` 的 pipeline 階段用即時模式跑：來源以相機速率（30 fps）送幀，生成在背景執行緒，共 600 幀，前 30 幀當暖機不計。這樣量到的才是實際上線的行為（會丟幀、生成結果會晚幾幀）；sync 模式的 e2e 階段保留，用來量最大吞吐量。
- 輸出用 `null`：照樣做旋轉，但不編碼檔案，避免 MP4 編碼影響數字。
- 延遲的定義：從來源交出這一幀，到這一幀的生成版本被輸出為止。真實相機的感光、USB 傳輸、驅動延遲，以及螢幕掃描時間都不在內，實機要另外加上（[HUMAN] 可用拍攝螢幕上碼錶的方式量）。
- 目標：
  - 非 Passthrough：生成 ≥ 20 fps、延遲 p50 ≤ 150 ms、輸出 ≥ 30 fps。
  - Passthrough（dry run）：只看輸出 ≥ 30 fps。
  - 任何一項未達標時，報告列出 p95 最高的幾個階段，以及它們佔一幀預算的比例。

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
| StreamDiffusion（daydreamlive 分支 @4c90d9e） | 即時生成管線 | Apache-2.0 | ✅（D-18） |
| StreamDiffusionV2（程式 + 權重） | 實驗 | 標示 Apache-2.0；Causal DiT 衍生自 CausVid（CC-BY-NC-SA 4.0） | ❓ 授權不明，暫不進 runtime（D-22） |
| torch, diffusers, transformers | 生成 | BSD / Apache-2.0 | T-31 確認 |
| TensorRT | 加速 | NVIDIA 專屬授權（SLA） | ⚠️ 自營主機使用可；販售整機前請法務確認散布條款（D-20） |
| 基底模型 / LoRA / ControlNet / depth / TAESD | 生成 | 見 D-06 比較表 | ❌ 待核准（T-30 草案已完成） |
| SpoutGL / syphon-python / ndi-python / screeninfo | 輸出到 TouchDesigner、第二螢幕 | BSD-3 / MIT / MIT / MIT（NDI SDK 本身是 Vizrt 專屬授權） | ✅ 選配；NDI 商用前請確認 SDK 條款（D-25） |
| NSFW 分類器 AdamCodd/vit-base-nsfw-detector（int8 ONNX） | 內容安全 | Apache-2.0 | ✅（D-27） |
| onnxruntime 1.23 | 執行 NSFW 分類器 | MIT（間接依賴 protobuf〔BSD-3〕、sympy〔BSD〕、flatbuffers〔Apache-2.0〕、coloredlogs〔MIT〕） | ✅ |
| Pillow | UI 文字（CJK）、StreamDiffusion 輸入轉換 | MIT-CMU | ✅（T-53 起列為直接依賴；字型不隨專案散布，使用系統字型或 `ui.font`） |
| pytest, ruff, hatchling, tomli | 開發 / 建置 / 3.10 讀 TOML | MIT | ✅ |
| InsightFace 預訓練權重 | — | 非商用 | ⛔ 禁用（D-04） |
