# avatarbooth：給 Claude Code 的開發文件包

即時 AI avatar 互動裝置：相機拍到的人被即時重畫成主題角色（例如球場上的足球員版本的自己）。

## 怎麼開始
1. 建一個空的 git repo，把這個資料夾的內容全部放進去。
2. 安裝 uv 和 Claude Code，在 repo 根目錄執行：
   - 單輪試跑：`claude -p "$(cat docs/LOOP_PROMPT.md)"`
   - 連續 loop：`./loop.sh`（`MAX_ITER=50 ./loop.sh` 可限制輪數，紀錄在 `reports/loop.log`）
3. 無人值守跑 loop 時，先在 `.claude/settings.json` 允許它需要的指令（`uv`、`make`、`git`、`python`），否則每輪都會停下來等權限確認。
4. 在 Mac 上可以完成大部分任務。標 `[CUDA]` 的項目要在 NVIDIA 主機（或雲端 4090）上把 repo 拉下來，跑 `make test-cuda` 和 `make bench`，或直接在那台機器上跑 loop。
5. 定期看 `docs/PROGRESS.md` 的「待人工處理」「待人工決定」「待 CUDA 量測」。

## 文件
| 檔案 | 內容 |
|---|---|
| `CLAUDE.md` | 專案說明、硬性限制（授權、品牌、隱私、Mac/CUDA 雙環境）、指令 |
| `docs/LOOP_PROMPT.md` | 每一輪的工作流程與規則 |
| `docs/PLAN.md` | 任務清單（M0–M8）、依賴、驗收條件 |
| `docs/SPEC.md` | 架構、模組介面、生成與時間穩定演算法、測試策略 |
| `docs/DECISIONS.md` | 已定案與待決策事項、授權表 |
| `docs/PROGRESS.md` | 進度紀錄（loop 會持續更新） |
