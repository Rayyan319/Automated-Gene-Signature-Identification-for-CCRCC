#!/usr/bin/env bash
# Full 609-gene local baseline: naive (Qwen) -> hybrid pass A (Qwen) -> stop Qwen -> pass B (Phi-4) -> export.
# One llama-server (-ngl 99 -c 8192) serves both Qwen stages. Rows already in the run folder are skipped,
# so rerunning this script after an interruption resumes where it stopped.
# Progress: runs/2026-12_qwen3.8-27b_local_609/chain.log
set -euo pipefail
ROOT=/home/i257611/Rayyan_Thesis
BASE=$ROOT/baseline_khan_sepsis
RUN=$BASE/runs/2026-12_qwen3.8-27b_local_609
PY=$BASE/venv/bin/python
mkdir -p "$RUN"
exec >> "$RUN/chain.log" 2>&1
echo "=== chain started $(date -u +%FT%TZ) ==="

start_qwen() {
  curl -s 127.0.0.1:8080/health | grep -q ok && return 0
  cd "$ROOT"
  echo "=== llama-server -ngl 99 -c 8192 $(date -u +%FT%TZ) ===" >> "$RUN/llama_server.log"
  setsid nohup ~/llama.cpp/build/bin/llama-server -m models/Qwen3.8-27B-Q4_K_S.gguf --host 127.0.0.1 --port 8080 \
    -ngl 99 -c 8192 -np 1 -t 12 --jinja --reasoning-budget 0 >> "$RUN/llama_server.log" 2>&1 &
  for i in $(seq 1 120); do curl -s 127.0.0.1:8080/health | grep -q ok && break; sleep 2; done
  curl -s 127.0.0.1:8080/health | grep -q ok || { echo "llama-server did not start"; exit 1; }
}

start_qwen
echo "=== naive $(date -u +%FT%TZ) ==="
NAIVE_ALL_GENES=1 python3 "$BASE/code/naive_local_runner.py" "$RUN"

echo "=== pass A $(date -u +%FT%TZ) ==="
start_qwen
"$PY" "$BASE/code/hybrid_local_runner.py" pass_a "$RUN"

pkill -f "llama-server -m models/Qwen3.8" || true
for i in $(seq 1 30); do pgrep -f "llama-server -m models/Qwen3.8" >/dev/null || break; sleep 1; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "=== pass B $(date -u +%FT%TZ) ==="
"$PY" "$BASE/code/hybrid_local_runner.py" pass_b "$RUN"
ollama stop phi4 || true
"$PY" "$BASE/code/hybrid_local_runner.py" export "$RUN"
echo "=== chain finished $(date -u +%FT%TZ) ==="
