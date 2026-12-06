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

## 2026-12-06  T-01 建立專案  [x]
- 做了什麼：`pyproject.toml`（uv、hatchling、`src/` 佈局、套件 `avb`、extra `cuda` 目前只含 torch、dev group：pytest + ruff）、`.python-version` = 3.10、`Makefile`（check / test-fast / test-cuda / licenses / bench）、`.gitignore`、`src/avb/config.py`（巢狀 dataclass；預設 < `config.toml` < CLI；未知 key 與型別錯誤會報錯）、`avb` / `avb-server` CLI（`--help`、`--print-config`；實際管線與伺服器尚未實作，分別回傳 exit 1 並指向 T-52 / T-21）、`config.example.toml`、`tools/bench.py` 骨架、`tests/conftest.py`（沒有 CUDA 時自動略過 `cuda` 測試）。
- 測試：在子程序 import avb.*，確認 `sys.modules` 沒有 torch/streamdiffusion/tensorrt/diffusers/transformers；分層規則用 AST 檢查（含相對 import），另有測試確認檢查器真的抓得到違規；另有 config 與 CLI 測試。`make check` 21 passed。
- 量測數字：無（`make bench` 目前只輸出環境資訊）。
- 問題與處理：`requires-python = ">=3.10,<3.13"`：StreamDiffusion 文件寫 3.10，MediaPipe wheel 上限待 T-03 安裝時確認；若 MediaPipe 支援更高版本可再放寬。
- 下一輪注意事項：`make licenses` 現在是佔位；T-02 新增 `tools/check_licenses.py` 後 Makefile 會自動執行它。repo 剛 `git init`，尚無 remote。

## 2026-12-06  初始化
- 建立文件：CLAUDE.md、SPEC、PLAN、DECISIONS、LOOP_PROMPT。
- 下一輪注意事項：從 T-01 開始。M0–M2、M4–M6 大部分可在 Mac 上完成；M3 需要 CUDA。
