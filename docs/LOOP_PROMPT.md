# Loop Prompt（每一輪的工作流程）

> 把下面這段當作每一輪的固定指令餵給 Claude Code（例如 `./loop.sh`，或 `claude -p "$(cat docs/LOOP_PROMPT.md)"`）。

---

你正在開發 `avatarbooth`（即時 AI avatar 互動裝置，Python）。先讀 `CLAUDE.md`，然後照下面步驟做**一個**任務，做完就結束這一輪。

## 步驟
1. **讀狀態**：讀 `docs/PROGRESS.md`（特別是「下一輪注意事項」）和 `docs/PLAN.md`。
2. **選任務**：選 `PLAN.md` 中第一個符合以下條件的任務：
   - 狀態是 `[ ]`（未完成），
   - 所有 `deps` 都已是 `[x]` 或 `[~]`，
   - 不是純 `[HUMAN]` 任務。
   如果上一輪留下「進行中」的任務，優先接續它。
3. **確認範圍**：重讀該任務的「做什麼」和「驗收」，以及 `SPEC.md` 相關章節。範圍以驗收條件為準，不做任務以外的功能。
4. **先寫測試**：把驗收條件寫成 pytest（能自動化的部分）。測試必須能在沒有相機、沒有螢幕、沒有 NVIDIA GPU 的環境跑；需要 CUDA 的測試加上 `@pytest.mark.cuda`，沒有 CUDA 時自動略過。
5. **實作**：寫到測試通過。
6. **驗證**：跑 `make check`，全部通過才算完成。跟效能有關的任務另外跑 `make bench`；如果這台機器沒有 CUDA，在 PROGRESS 寫明「CUDA 數字待量測」。
7. **更新文件**：
   - `PLAN.md`：完成的任務改成 `[x]`；有 `[HUMAN]` 或 `[CUDA]` 子項尚未在對應環境驗證的，改成 `[~]`，並在 PROGRESS 列出待確認事項。
   - `PROGRESS.md`：在最上方新增一筆紀錄（日期、任務、做了什麼、量測數字、遇到的問題、下一輪注意事項）。
   - 做了架構層級的選擇，追加到 `DECISIONS.md`。
8. **Commit**：`[T-xx] 簡述`。然後結束這一輪。

## 規則
- **一輪只做一個任務**。任務太大做不完，就把它拆成 `T-xx.a / T-xx.b` 寫回 PLAN，完成其中一塊。
- **不准為了過測試而修改驗收條件、刪測試、放寬容差、或加 `skip`**（`cuda` 標記的自動略過除外）。如果你認為驗收條件本身有誤，在 PROGRESS 的「待人工決定」寫明理由，改做下一個任務。
- **卡關處理**：同一個問題嘗試 3 種不同做法仍失敗，就在 PROGRESS 記錄「BLOCKED: 原因、試過什麼、需要什麼」，把任務標成 `[!]`，改做下一個任務。
- **授權**：新增任何依賴、模型權重、LoRA、ControlNet、放大模型之前，先確認授權可商用並記錄到 `DECISIONS.md` 的授權表。**禁止**任何依賴 InsightFace 預訓練權重的東西（IP-Adapter-FaceID、InstantID、inswapper 等）。授權不明確的東西不准進 runtime，寫進 PROGRESS「待人工決定」。
- **不准下載或內建真實品牌素材**：真實球隊隊徽、球衣品牌、贊助商標誌、真實球員的名字或長相都不得出現在主題、提示詞、LoRA 或測試素材中。
- **影像隱私**：測試與除錯時不得把相機影像或使用者照片寫進 git；fixture 影片只能是人工明確提供、放在 `fixtures/real/` 並已在 README 記錄同意的影片。
- **熱路徑效能**：每幀執行的程式不得有 Python 逐像素迴圈；影像處理用 numpy/OpenCV/torch 向量化。
- 不確定第三方 API 的用法（StreamDiffusion、diffusers、TensorRT、MediaPipe Tasks、Spout/NDI 套件）時，以實際安裝版本為準：查原始碼或跑小實驗確認，不要憑記憶。
- 保持 `make check` 永遠是綠的。若接手時已經是紅的，這一輪的任務就是先修好它。

## 何時停止整個 loop
當 `PLAN.md` 中所有非 `[HUMAN]` 任務都是 `[x]`、`[~]` 或 `[!]`，在 PROGRESS 寫一份總結（完成項、待人工確認項、待 CUDA 量測項、BLOCKED 項），然後輸出 `LOOP_DONE` 並結束。
