# Test fixtures

## `synthetic/`（自動產生，不進 git）
`make fixtures` 產生 4 段幾何人形影片，附像素級真值（見 `tools/make_synthetic_fixtures.py`）。測試會自己在暫存資料夾產生，不需要先跑。

## `real/`（真人錄影，人工提供，**永遠不進 git**）
`fixtures/real/` 已列在 `.gitignore`。錄影工具也會拒絕寫進沒有被 git 忽略的 repo 路徑。檔案只存在錄影的機器上；要分享給其他開發機時，用團隊內部的私有儲存，不要用公開連結。

### 需要的 4 段影片（SPEC 5）
| scenario | 長度 | 人數 | 內容 |
|---|---|---|---|
| `single_slow` | 25 s | 1 | 進場、面向鏡頭慢慢動作（轉身、揮手、左右手各舉約 1 s）、離場 |
| `single_fast_close` | 25 s | 1 | 快速動作（跳、轉圈、甩手），然後走近鏡頭到臉佔畫面一大塊，再退回 |
| `two_people` | 25 s | 2 | 並排、交換位置（從對方前面交錯）、各舉手至少一次、都做一次比框手勢 |
| `multi_enter_exit` | 30 s | 3+ | 一個一個在不同時間進出，至少一次三人同框，背景有人走過 |

### 錄影步驟
1. **先取得同意**：每位入鏡者（包含背景走過的人）都簽同意書（範本見下方），每份同意書給一個編號，例如 `CF-2026-001`。同意書紙本或掃描檔照公司個資規定保存，**不要放進 repo**。
2. 架好展場相機，記下燈光與相機型號。
3. 錄影（每段一次）：
   ```bash
   uv run python tools/record_fixture.py --list
   uv run python tools/record_fixture.py --scenario single_slow \
       --consent-ref CF-2026-001 --confirm-consent --preview \
       --notes "LED 牆前、展場燈光、Logitech BRIO"
   ```
   `--preview` 會開鏡像預覽視窗，按 `q` 可以提早停止。多人入鏡時，`--consent-ref` 填所有同意書編號，例如 `CF-2026-002,CF-2026-003`。
4. 工具輸出 `real/<scenario>_<時間>.mp4` 與同名 `.json`（設定、實測 fps、同意書編號），並在 `real/README.md` 追加一列紀錄。
5. 跑真人測試：`uv run pytest -m slow tests/test_vision.py`。

### 同意書範本（請依公司法務與當地個資法規調整）
> 本人同意 ＿＿＿（公司）為開發與測試「即時 AI 互動裝置」之目的，錄製本人影像。
> - 用途：僅供內部開發、自動化測試與品質評估，不公開、不用於行銷、不用於訓練生成模型、不做臉部辨識。
> - 保存：存放於公司內部受控設備，專案結束或 ＿＿ 個月後刪除，以先到者為準。
> - 撤回：本人可隨時要求刪除，聯絡窗口：＿＿＿。
>
> 同意書編號：＿＿＿　簽名：＿＿＿　日期：＿＿＿
