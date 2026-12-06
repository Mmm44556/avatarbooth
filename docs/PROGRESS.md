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

## 待人工處理
- [ ] 準備 NVIDIA 生成主機或雲端 GPU（RTX 4090 等級），供 `[CUDA]` 任務驗證
- [ ] T-14：錄製真人 fixtures（記錄當事人同意）
- [ ] 主題美術：自創隊伍、背景圖、疊加框

## 待人工決定
- D-06 基底模型與 LoRA（T-30 完成比較表後）
- D-09 拍照分享方式

## 待 CUDA 量測
（loop 在 Mac 上完成、但需要 NVIDIA 驗證的項目列在這裡）

---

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
