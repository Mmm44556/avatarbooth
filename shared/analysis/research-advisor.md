# StreamDiffusionV2 用法審查：論文設計意圖 vs 本專案實作（研究顧問，靜態分析）

- 範圍：只做靜態分析，沒有執行任何程式。這台機器沒有 GPU，也沒有上游 `streamdiffusionv2` 原始碼。
- 上游行為的依據：2026-12-07 用 WebFetch 讀了 GitHub `chenfengxu714/StreamDiffusionV2@master` 的 raw 檔案。這份 master 和專案 D-22 記錄的 `6961a5c`，以及 PyPI 版本，可能有出入。凡是標「推測」的，都要在 GPU 主機上對照實際安裝的版本確認。
- `shared/benchmark.md` 不存在，所以本文**沒有任何實測數字**。所有效能與品質推論都標「⚠️ 尚未實測」。
- 主要來源：
  - [論文 arXiv 2511.07399（HTML v2）](https://arxiv.org/html/2511.07399)
  - [專案頁](https://streamdiffusionv2.github.io/)
  - [README](https://github.com/chenfengxu714/StreamDiffusionV2)
  - [`streamdiffusionv2/pipeline.py`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/streamdiffusionv2/pipeline.py)
  - [`streamv2v/inference.py`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/streamv2v/inference.py)
  - [`streamv2v/inference_common.py`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/streamv2v/inference_common.py)
  - [`models/wan/causal_stream_inference.py`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/models/wan/causal_stream_inference.py)
  - [`configs/wan_causal_dmd_v2v.yaml`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/configs/wan_causal_dmd_v2v.yaml)
  - [`configs/wan_causal_dmd_v2v_fast.yaml`](https://raw.githubusercontent.com/chenfengxu714/StreamDiffusionV2/master/configs/wan_causal_dmd_v2v_fast.yaml)

---

## 1. 能優化的地方（摘要清單）

1. **運動感知雜訊控制器（motion-aware noise controller）實際上被關掉了。** `_LiveV2` 固定傳 `start_idx=0`，上游 `encode_chunk` 因此永遠不會呼叫 `compute_noise_scale_and_step`。
2. **雜訊量和時間步（timestep）沒有同步。**
   - 上游用 `current_step = int(1000*noise_scale) - 100` 讓兩者一致。
   - 本專案把 `noise_scale` 設成主題的 `strength`（0.7），但 `current_step` 一直是 `None`。模型因此一直以預設的 t=700 去噪，這個 t 對應的是 noise 0.8。
3. **場景換掉時整條 stream 重新 `prepare`（sink refresh），可能和模型內建的自適應 sink（adaptive sink）重複。** 每次重建都要再付一次首幀延遲（TTFF）和 stream-batch 暖機。在攤位上，人走進走出就會觸發。
4. **換主題時畫面會閃回原始相機畫面。** `load_theme` 清掉了最後一張生成結果，和 D-21「換主題不允許黑幀或停頓」的精神不一致。
5. **輸出節奏不均勻。** 每個 chunk 解出 4 幀，`generate()` 每次被呼叫就吐一張：30 fps 呼叫時，4 幀約 133 ms 播完，接著凍住到下一個 chunk 才更新（16 fps 時一個 chunk 約 250 ms）。論文把穩定的逐幀延遲列為 SLO 目標之一。
6. **`negative_prompt`、主題的 `steps` 和 `seed` 在 V2 路徑全部被忽略。** 品牌安全（D-23）的第 2 層「負面提示詞」在 V2 上不生效。另外 prompt 裡寫的「no logos」對沒有 CFG 的蒸餾模型可能反效果（推測）。
7. **prompt 要求「站在球場」，但所有主題都是 `person_on_camera`，生成的背景最後會被丟掉。** 這樣不但浪費雜訊預算，還逼模型做大幅度的全域改寫，需要較高的 noise，也比較容易閃爍。
8. **解析度沒有對齊訓練形狀。** 預設 512×896 每個 latent 幀約 1792 tokens；訓練形狀 480×832 約 1560 tokens。`config.nvidia.example.toml` 則是 672×384。
9. **沒用到上游的加速選項。** 包括 `flash-attn` extra、`enable_acceleration(fast=True)`（TensorRT 和 fast config），也沒有提供 `single` / `single-wo` 的延遲取捨建議。
10. **`docs/CUDA_SETUP.md` 把論文的 4090 數字誤寫成單卡效能。** 論文的數字是 4 張 4090。
11. V2 沒有 OOM 降級路徑。`DegradingGenerator` 只包 SD1.5。
12. 多 GPU pipeline 平行和 block scheduler 對單卡現場不適用，不要投入。

---

## 2. 發現

### F1. 運動感知雜訊控制器被繞過（偏離論文 §4.1）

- 專案端：
  - `src/avb/gen/streamdiffusion_v2.py:527` 的註解寫 "start_idx stays 0 so encode_chunk does not look up a full-video noise schedule"。
  - `:528-534` 建 `VideoChunk(start_idx=0, end_idx=t, ...)`。
  - `:535-540` 把**只含這個 chunk** 的 `x` 當成 `input_video` 傳入。
- 上游 `encode_chunk`：
  - 先設 `current_step = None`，只有 `if chunk.start_idx != 0:` 時才呼叫 `compute_noise_scale_and_step(full_video, chunk.end_idx, ...)`。
  - 公式（`streamv2v/inference.py`）：
    - `l2 = (sqrt(mean((v[end-T:end] - v[end-T-1:end-1])^2)).max() / 0.2).clamp(0,1)`
    - `new = (init - 0.1*l2)*0.9 + prev*0.1`
    - `current_step = int(1000*new) - 100`
- 論文依據：§4.1 Motion-aware noise controller。
  - 用相鄰幀差 d_t 估運動，再做 EMA：`s_t = λ[s_max − (s_max − s_min)·d̂_t] + (1−λ)s_{t−1}`。
  - 快動作採「more conservative denoising schedule」，靜態場景「allows stronger refinement」。
  - [專案頁](https://streamdiffusionv2.github.io/)稱它是 "training-free method that adapts noise rates based on input frame motion frequency"。
- 結果：本專案的 noise 永遠是常數。論文 Table 3（§5.4.1）的消融中，sink + dynamic noising 的 warp error 是 73.13，只有 sink 是 73.64，差距小，但方向正確。
- 可行的接法（推測，未對照實際安裝版本）：
  - 在 `_LiveV2` 保留上一個 chunk 的最後一幀 `prev`。
  - 把 `cat(prev, chunk)` 當 `input_video` 傳入，`VideoChunk(frames=chunk, start_idx=1, end_idx=1+T)`。
  - 上游 `encode_chunk` 是用 `chunk.frames` 編碼，`full_video` 只拿來算運動，所以長度只要是 1+T 就夠，不需要整支影片。

### F2. noise_scale 和 timestep 不一致（strength 對應錯誤）

- `src/avb/gen/streamdiffusion_v2.py:187-189`：`_apply_theme` 把 `theme.strength` 設成 `noise_scale`。
- `:503-504`：clip 到 0.05–0.95。
- `themes/ember_foxes/theme.toml:9` 是 `strength = 0.7`，三個主題都一樣。
- 上游行為：
  - `encode_chunk` 用 `noise*noise_scale + latents*(1-noise_scale)` 混出 noisy latent。
  - 但模型看到的 timestep 由 `current_step` 決定；`current_step` 為 None 時保持預設值。`inference_stream` 只在 `if current_step is not None:` 時才寫 `self.timestep[0]`（`causal_stream_inference.py`）。
  - 預設 `denoising_step_list` 是 `[700, 500, 400, 200, 0]`（yaml）。`step=2` 取前 2 個非零步再加上 0，得到 `[700, 500, 0]`（`inference_common.merge_cli_config`）。
  - 上游預設 `noise_scale=0.8`，對應 `int(1000*0.8)-100 = 700`，剛好等於 list 的第一步。
- 推論（推測，⚠️ 尚未實測）：
  - 0.8 是唯一「雜訊量和 timestep 一致」的點。
  - strength 0.7 表示實際雜訊比模型以為的少。模型會把輸入當成更髒的 latent 去修，可能過度平滑，或保留太多相機原貌。
  - strength 低到 0.3 以下時偏差更大。
  - D-34 寫的「`theme.strength` → `noise_scale`（約 0.05–0.95）」範圍，在上游的設計裡沒有依據。

### F3. 自製 sink refresh 和模型的 adaptive sink 重疊，而且代價高

- 專案端：
  - `src/avb/gen/streamdiffusion_v2.py:62-66` 和 `:376-390`：拿 32×18 灰階縮圖，和 prepare 後第一個 chunk 比較。超過 25% 像素變化、連續 3 個 chunk、距上次 prepare 至少 4 s，就呼叫 `_reset_locked(keep_last=True)`，接著整條重新 `prepare`。
  - `config.py:124-127` 的預設值是 `v2_refresh_changed = 0.25`、`v2_refresh_min_s = 4.0`。
- 論文：
  - §4.1 的 sink 是**逐 token 自適應更新**：`α_i = cos(h_t, s_i)`，低於 τ 的 sink 換成新的 h_t。
  - §1 寫 "dynamically updates the sink tokens based on the evolving prompt semantics"。
  - 另有 "refresh anchor caches when topics or motion regimes change"，以及 RoPE 超過 T_reset 時重設。
- 上游實作：
  - 預設 yaml 有 `num_sink_tokens: 3`、`adapt_sink_threshold: 0.2`、`num_kv_cache: 6`。
  - `causal_stream_inference.py` 把 `adapt_sink_thr` 設到每個 block 上。
  - `t_refresh = 50` 時，RoPE 位置會繞回（`denoise_chunk`）。
  - cosine 比對的實作在 causal model 檔，**我沒讀到**，所以「模型內 adaptive sink 確實生效」是推測。
- 代價：
  - 上游的 `prepare()` 會呼叫 `reset_stream_state`，把 `kv_cache1`、`crossattn_cache`、VAE 的 `first_encode` / `first_decode` 全部清掉，還會重新編一次文字 prompt（T5）。
  - 重建後第一個 chunk 要 1+T 幀。`single` 模式還要再等 `num_steps` 個 chunk 才有輸出，期間畫面停在最後一張。
  - 論文 §5.2.1 的 TTFF 在 H100 上是 0.47 s（16 fps）。
  - 攤位情境：人走進直式畫面很容易超過 25% 像素變化，所以「每 4 s 凍一下」可能是常態（推測，⚠️ 尚未實測）。
- 補充：commit `b544fec` / `38ace10` 的訊息提到「修殘影」。殘影的根因也可能是 F2 的 timestep 不一致，或 sink 沒有自適應，不一定是 sink 本身。目前沒有資料可以區分。

### F4. 換主題時閃回原始相機畫面

- `src/avb/gen/streamdiffusion_v2.py:208-212`：`load_theme` 呼叫 `_reset_locked()`，沒有帶 `keep_last`。
- `:200-201` 因此把 `_last` 清成 None。
- `:240` 在 `last is None` 時直接回傳相機原圖 `img`。
- 結果：換主題後到新 stream 出第一個解碼之前（1+T 幀加上 `num_steps` 個 chunk，推測約 0.5–1 s），LED 牆顯示的是未重畫的真人畫面。
- 規範依據：
  - `docs/DECISIONS.md:151`（D-21）規定換主題不得有黑幀或停頓。
  - `_watch_sink_locked` 自己在 `:389` 用了 `keep_last=True`，兩處作法不一致。

### F5. 輸出節奏：4 幀一次湧出，然後凍住

- `src/avb/gen/streamdiffusion_v2.py:236-238`：`generate()` 每次被呼叫就 popleft 一幀。
- `:368-371`：新的 chunk 到了就清空並放入 4 幀。
- 輸入節奏由 `_keep_input_locked`（`:249-262`）控制，是 min(16 fps, GPU 實測速率)。booth 的呼叫是 30 fps（`config.nvidia.example.toml:12`），所以 4 幀會在約 133 ms 內播完，剩下時間凍住。
- 論文依據：
  - §3 和摘要把「consistent per-frame latency」列為直播限制。
  - §5.2.4 Table 1 報告的是延遲的 mean / P99 / miss rate。
  - 本專案目前的 jitter 是自己的播放層造成的，不是模型造成的。
- ⚠️ 尚未實測。

### F6. V2 路徑忽略 negative_prompt / steps / seed，品牌安全第 2 層失效

- `src/avb/gen/streamdiffusion_v2.py:190`：只有 `prepare(theme.prompt)`。
- 上游 `prepare(prompt)` 只接受單一 prompt，沒有 negative 參數（`pipeline.py`）。
- DMD 蒸餾模型推論時不做 CFG。yaml 裡的 `real_guidance_scale: 3.5` 是訓練用的 teacher 參數。所以就算傳入 negative prompt 也不會生效（推測）。
- 相關位置：
  - 主題 `steps = 2`（`themes/ember_foxes/theme.toml:12`）和 `seed = 1234`（`:11`）在 V2 不會被讀取。
  - V2 實際使用的是 `config.py:121` 的 `v2_steps` 和 `streamdiffusion_v2.py:58` 的 `seed = 42`。
- 風險：
  - D-23 的第 2 層（固定負面提示詞）在 V2 上形同虛設，只剩第 1 層禁用詞和第 3 層人工審核。
  - positive prompt 裡的 "with no logos and no crest"（`theme.toml:7`）會讓 T5 收到 "logos"、"crest" 這些詞，在沒有 CFG 的情況下可能反而誘發標誌（推測，⚠️ 尚未實測）。

### F7. 生成背景被丟棄，prompt 卻要求重畫背景

- 三個主題都是 `mode = "person_on_camera"`（`themes/*/theme.toml:4/5`）。
- `src/avb/booth/app.py:405-417` 會對生成圖再做一次分割，然後貼回空場景相機畫面。
- 但 prompt 要求 "standing in a football stadium at dusk, warm floodlights"（`theme.toml:7`）。
- 推論：
  - V2 的 noise 預算有很大一部分花在把背景改成球場，生成結果最後卻被丟掉。
  - 大範圍改寫需要較高的 noise，人物的身分保留和時間穩定性都會變差（推測，⚠️ 尚未實測）。
  - `app.py:762-777` 也因此讓 restyle path「不跑分割」的省時捷徑失效：相機分割加上生成圖分割，每幀要跑兩次 MediaPipe 分割。

### F8. 解析度與訓練形狀

- 預設值：`config.py:94-95` 和 `streamdiffusion_v2.py:54-55` 都是 512×896。
- `config.nvidia.example.toml:19-20` 是 672×384，註解說直式改成 384×672。
- 上游預設 480×832（`pipeline.py` 的 `__init__`）。yaml 的 `video_shape` latent 是 60×104，對應 480×832。
- token 數推算（推測 `frame_seq_length = (h/16)·(w/16)`，`causal_stream_inference.py` 寫的是 `(h//scale)*(w//scale)`）：

  | 解析度 | tokens / latent 幀 | 相對 480×832 |
  |---|---|---|
  | 512×896 | 1792 | +15% |
  | 480×832 | 1560 | 基準；論文 Fig.19 也是 1560 |
  | 384×672 | 1008 | −35% |

- self-attention 和 KV cache 的成本大約隨 token 數線性或更快增長。

### F9. 加速選項沒用上

- `src/avb/gen/streamdiffusion_v2.py:476-485`：只傳 `mode / height / width / fps / step / seed / use_taehv`。
  - 沒傳 `noise_scale`，上游預設 0.8，靠事後的 `set_noise_scale` 覆寫。
  - 沒傳 `config_path`。
  - 沒用 `use_tensorrt` / `fast`。
- README 寫的選項：
  - `pip install "streamdiffusionv2[flash-attn]"`，"recommended for throughput"。
  - `enable_acceleration(fast=True)`：開 TAEHV 和 TensorRT，並改用 `wan_causal_dmd_v2v_fast.yaml`。fast config 的 `num_kv_cache 5`、`num_sink_tokens 2`、`adapt_sink_threshold -1`，代表**關掉自適應 sink**。
  - README 的 To-do 仍把 TensorRT / FP8 / dynamic scheduler 列為未完成，屬實驗性質。
- `docs/CUDA_SETUP.md:108` 只執行 `uv pip install streamdiffusionv2`，沒有 flash-attn extra。
- README 註明 Blackwell（5090）要 `torch==2.11.0`。CUDA_SETUP 的 V2 段落沒有提到。

### F10. CUDA_SETUP 誤引論文數字

- `docs/CUDA_SETUP.md:101` 寫「單張 4090 上 1.3B 大約 512² 二十多 fps、480p 十多 fps（論文數字）」。
- 論文 §5.1 / §5.2.2 / Fig.8 的原文是 4 張 RTX 4090（PCIe）："nearly 16 FPS in 480P and 24 FPS in 512×512"，而且 "without batching on 4090 because of the memory limitation"。
- 單卡 4090 的數字論文**沒有公布**，實際應該明顯更低（推測，⚠️ 尚未實測）。這會直接影響 D-29 生成 ≥ 20 fps 目標是否可行的判斷。

### F11. `single` 和 `single-wo` 的延遲取捨沒有文件說明

- `config.py:119` 預設 `v2_mode = "single"`。`config.nvidia.example.toml` 沒有列這個鍵。
- 上游行為（`pipeline.py denoise_chunk`）：
  - `single` 走 stream batch：`processed < num_steps` 時回傳 None，輸出落後約 `num_steps` 個 chunk。
  - `single-wo` 沒有這段落後。
- 論文：
  - §5.4.3 / Fig.16 說 stream batch 的增益隨步數增加。
  - 4090 因為顯存限制關掉了 batching（Fig.8 說明文字）。
- 對互動鏡子來說，落後 2–3 個 chunk（16 fps 下約 0.5–0.75 s）比 throughput 更痛（推測，⚠️ 尚未實測）。

### F12. V2 沒有 OOM 降級

- `src/avb/gen/factory.py:19-22` 只替 `streamdiffusion` 包 `DegradingGenerator`。
- `degrade.py:26-35` 的階梯是 ControlNet 和步數，對 V2 不適用。
- V2 遇到 OOM 時，會在 `_decode`（`streamdiffusion_v2.py:343-346`）被吞成 `chunk_errors`。3 s 後 stall reset，重建後再 OOM，形成循環。

### F13. 不適用的論文機制（不要投入）

- SLO-aware batching scheduler（§4.1）、pipeline orchestration 與 block scheduler（§4.2-4.3），都是多 GPU 的設計。
  - 「近線性擴展」來自 DiT blocks 在多卡之間環狀切分，加上把 n 個去噪步當成 batch 乘數 nB（§4.2）。
  - 單卡 4090 / 5090 吃不到這個好處。
- 本專案的 `_keep_input_locked`（`streamdiffusion_v2.py:249-262`）依 GPU 實測速率調整輸入取樣，這已經是單卡上合理的「SLO-aware」簡化版。
- 上游 `mode` 只接受 `single` / `single-wo`，多卡走 `run_video_to_video(mode="pipe")`。`config.py:227-228` 的檢查和上游一致。

### 符合論文意圖的地方（供參考）

- chunk 大小直接讀 `pipe.chunk_size`，也就是 `4 * num_frame_per_block`，預設 4 幀，對應 1 個 latent 幀。第一個 chunk 用 1+T 幀（`streamdiffusion_v2.py:153`、`:182-183`），和上游 `chunk_video` 的 `end_idx = 1 + chunk_size` 一致。
- 首個 chunk 的 `current_end = frame_seq * (1 + chunk_size//4)`（`:520-523`）和上游一致。
- 已不再對 V2 包相似度過濾（`factory.py:23-29`）。這是對的：跳幀會破壞因果 KV cache 的時間連續性（D-34）。
- 使用 TAEHV（`config.py:120`）符合論文 §5.2.2「VAE 約佔 30% 推論時間」的瓶頸分析。
- 暖機後重新 prepare，避免黑幀成為永久 sink（`:417-421`），方向正確。
- 輸入幀取在均勻的 PTS 網格上，避免時間跳躍造成殘影（`:110-112`、`:249-262`）。這符合因果模型「以相鄰 chunk 為上下文」的假設。

---

## 3. 建議

| # | 優先 | 建議 | 依據 | 實測狀態 |
|---|---|---|---|---|
| R1 | 【高】 | 讓 timestep 跟著 noise_scale 走。在 `_LiveV2.process_chunk` 改用 `start_idx=1`，把 `cat(prev_last_frame, chunk)` 當 `input_video`（見 F1），讓上游自己算 `current_step`。如果不想跑運動控制，至少依 `int(1000*s)-100` 自己算出 `current_step` 傳入，否則就把 V2 的 strength 固定在 0.8。 | F1、F2；論文 §4.1；`streamv2v/inference.py` | 推測，⚠️ 尚未實測；需在 GPU 主機對照已安裝版本的 `encode_chunk` |
| R2 | 【高】 | 重新定義 V2 的 strength 範圍。建議以 0.8 為中心，只開放約 0.6–0.9，並寫進 D-34。0.05–0.95 太寬，低端和 timestep 嚴重不一致。 | F2 | ⚠️ 尚未實測，需要 A/B 錄影 |
| R3 | 【高】 | `load_theme` 改用 `keep_last=True`，換主題時保留上一張生成結果，不閃回真人相機畫面。 | F4；D-21（`docs/DECISIONS.md:151`） | 行為面，⚠️ 尚未實測 |
| R4 | 【高】 | 修正 `docs/CUDA_SETUP.md:101`：論文的 16 / 24 fps 是 4×4090，單卡沒有公布數字。依此重估 D-29 的 ≥ 20 fps 目標。 | F10；論文 §5.2.2 / Fig.8 | 文件修正；單卡數字待實測 |
| R5 | 【中】 | 改寫 V2 用的 prompt：`person_on_camera` 主題不要描述背景（拿掉 stadium / floodlights），只描述服裝和光線；拿掉 "no logos / no crest" 這類否定詞。或者另開 `prompt_v2` 欄位。 | F6、F7 | 推測，⚠️ 尚未實測 |
| R6 | 【中】 | 在 D-23 記錄「V2 沒有負面提示詞層」，品牌安全改靠禁用詞、prompt 措辭和人工審核；必要時提高 V2 路徑的安全抽檢頻率。 | F6 | 不需實測（規範面） |
| R7 | 【中】 | sink refresh 降頻或改為可停用：先確認已安裝版本的 adaptive sink（`adapt_sink_threshold 0.2`）有生效，再做 A/B：`v2_refresh_changed = 0`，對照目前的 0.25 搭配較長的 `refresh_min_s`（例如 15 s），比較殘影和凍幀次數。 | F3；論文 §4.1 | ⚠️ 尚未實測 |
| R8 | 【中】 | 輸出節奏改成依 PTS 播放：每張解碼幀依「來源幀 PTS + 固定延遲」決定何時上屏，不要每次 `generate()` 就 pop 一張；或者至少每張保留 `1000/fps` ms。 | F5；論文 §3 per-frame latency | ⚠️ 尚未實測 |
| R9 | 【中】 | 解析度改成直式 480×832（訓練 token 數），或在 384×672 和 480×832 之間做 A/B。避免 512×896 多出約 15% tokens。 | F8 | ⚠️ 尚未實測 |
| R10 | 【中】 | V2 環境改裝 `streamdiffusionv2[flash-attn]`；5090 依 README 改用 torch 2.11。 | F9；README Installation | ⚠️ 尚未實測 |
| R11 | 【中】 | 做 `v2_mode` 和 `v2_steps` 的延遲 A/B：`single-wo` + 1 step、`single` + 1 step、`single` + 2 steps，量端到端延遲和 fps。互動鏡子優先選延遲低的組合。 | F11；論文 §5.4.3、Fig.8 | ⚠️ 尚未實測 |
| R12 | 【低】 | 替 V2 做 OOM 降級階梯：steps→1、`single`→`single-wo`、降解析度。 | F12 | ⚠️ 尚未實測 |
| R13 | 【低】 | 評估 `enable_acceleration(fast=True)`。注意 fast config 會關掉 adaptive sink（`adapt_sink_threshold -1`），而且 README 仍把 TensorRT 列為未完成，只適合當實驗分支。 | F9 | ⚠️ 尚未實測 |
| R14 | 【低】 | V2 使用主題的 `seed`（如果上游 `prepare` 或建構子支援），或在主題 schema 註明 V2 會忽略 `steps` / `seed` / `negative_prompt`，避免誤導。 | F6 | 不需實測 |
| R15 | 【低】 | 在 booth 或 client 端先依 16 fps 網格丟幀，不要把每張 30 fps 的 raw 幀都送進 server。用 shm 時收益小，跨機 jpeg 時收益較明顯。 | F5 | ⚠️ 尚未實測 |
| R16 | 【低】 | 不要為單卡投入 SLO scheduler、pipeline parallel 或 block scheduler。 | F13 | 不需實測 |

---

## 4. 哪些是可以不需要的

| 項目 | 位置 | 理由 | 風險 |
|---|---|---|---|
| 自製的整段 sink refresh（全 stream 重新 prepare） | `streamdiffusion_v2.py:376-390`、`config.py:124-127` | 論文的 sink 是模型內逐 token 自適應更新（§4.1），預設 config 也有開。整段重建要付 TTFF 和 stream-batch 暖機，人走動時可能頻繁觸發。 | 如果已安裝版本的 adaptive sink 沒有生效，或對「整個人離場」反應不夠，殘影可能回來。建議先改成可設 0 並 A/B，不要直接刪。⚠️ 尚未實測 |
| prompt 裡的背景描述（V2 + `person_on_camera`） | `themes/*/theme.toml:7/8` | 生成的背景會被丟掉（`app.py:405-417`），描述背景只會逼模型做大範圍改寫。 | 生成圖分割的人物輪廓可能變差，因為背景和人的對比改變。⚠️ 尚未實測 |
| 對 V2 傳 `negative_prompt` / 主題 `steps` 的期待 | `theme.toml:8/12` | V2 不會使用，留著會誤導調參。 | 無，是文件層面的問題；但 SD1.5 路徑仍要用，不能從 schema 刪掉 |
| 相機分割和生成圖分割兩次都跑（V2 + cutout 主題） | `app.py:762-777` | 如果產品可以接受 `full_frame` 模式（整張生成上屏），兩次分割和 clean plate 都可以省掉。 | 產品外觀會改變，背景不再是真實場景。屬產品決策，不是純效能取捨 |
| 把 30 fps 全部幀送進 server | `streamdiffusion_v2.py:224-226` 只保留約 16 fps | 約一半的傳輸和 IPC 是白做的。 | 低；要注意 PTS 網格的判斷要搬到 client 端，或保持一致 |
| 多 GPU 相關機制（pipe mode、block scheduler、SLO batch） | 未實作，不要新增 | 單卡不適用（§4.2-4.3）。 | 無 |

---

## 5. 尚未實測的結論清單

以下全部是 ⚠️ 尚未實測。數字來源只有論文或上游程式碼，本專案在 GPU 上沒有任何量測。

1. strength 0.7 和 timestep 700 不一致，會讓畫質或風格強度偏離預期（F2）。
2. 啟用運動感知 noise 能降低快動作時的殘影或閃爍。論文的消融差距很小（warp error 73.64 → 73.13）。
3. 在攤位上，人進出會頻繁觸發 sink refresh，每次凍幀約 0.5–1 s（F3）。
4. 模型內的 adaptive sink（`adapt_sink_threshold 0.2`）在已安裝的 PyPI 版本確實生效。我沒有讀到 causal model 的 cosine 實作。
5. 換主題時會閃回真人相機畫面約 0.5–1 s（F4），時間長短取決於 `num_steps` 和 GPU 速度。
6. 輸出節奏是「4 幀湧出再凍住」（F5），實際觀感要錄影確認。
7. "no logos" 這類否定詞在沒有 CFG 的 V2 上可能反而誘發標誌（F6）。
8. 移除背景描述能降低所需 noise，並提升身分保留（F7）。
9. 512×896 比 480×832 慢約 15% 以上，384×672 明顯更快（F8，以 token 數推估）。
10. 加 flash-attn 能提升 throughput（F9，README 的說法）。
11. 單卡 4090 跑 V2 1.3B 達不到 D-29 的 ≥ 20 fps（F10；論文只有 4 卡數字）。
12. `single-wo` + 1 step 的端到端延遲比 `single` + 2 steps 低約 0.5 s（F11）。
13. `step=2` 實際展開成 `[700, 500, 0]`。這是依 `merge_cli_config` 和 yaml 推得，沒有在已安裝版本上確認。
14. V2 遇到 OOM 時會不斷 stall reset（F12）。
