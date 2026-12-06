#!/usr/bin/env bash
# 反覆呼叫 Claude Code，每輪做 PLAN.md 中的一個任務，直到輸出 LOOP_DONE。
set -u
mkdir -p reports
MAX_ITER="${MAX_ITER:-200}"
for i in $(seq 1 "$MAX_ITER"); do
  echo "=== iteration $i $(date '+%F %T') ===" | tee -a reports/loop.log
  out=$(claude -p "$(cat docs/LOOP_PROMPT.md)" 2>&1)
  echo "$out" | tee -a reports/loop.log
  if echo "$out" | grep -q "LOOP_DONE"; then
    echo "LOOP_DONE at iteration $i" | tee -a reports/loop.log
    break
  fi
done
