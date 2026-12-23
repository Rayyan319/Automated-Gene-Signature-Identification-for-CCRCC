#!/usr/bin/env bash
# Runs the 20-gene hybrid stage end to end once setup_hybrid.sh has finished:
# pass A (Qwen on llama-server) -> stop Qwen -> pass B (Phi-4 through Ollama) -> export.
# Stops at the first error. Progress: runs/<run>/hybrid_chain.log
set -euo pipefail
ROOT=/home/i257611/Rayyan_Thesis
BASE=$ROOT/baseline_khan_sepsis
RUN=$BASE/runs/2026-12_qwen3.8-27b_local_20gene
PY=$BASE/venv/bin/python
UV=$HOME/.local/uv-venv/bin/uv
exec >> "$RUN/hybrid_chain.log" 2>&1
echo "=== chain started $(date -u +%FT%TZ) ==="

# 1. wait for setup (up to 4 h)
for i in $(seq 1 480); do
  grep -q "MD5 MISMATCH" "$BASE/code/setup_hybrid.log" && { echo "vector database checksum mismatch; stopping"; exit 1; }
  grep -q "=== setup finished" "$BASE/code/setup_hybrid.log" && break
  sleep 30
done
grep -q "=== setup finished" "$BASE/code/setup_hybrid.log" || { echo "setup did not finish within 4 h; stopping"; exit 1; }
grep "MD5 OK" "$BASE/code/setup_hybrid.log"
# imported by the authors' module; constrained so llama-index stays at the pinned 0.12.43 (an unconstrained
# install upgraded it to 0.14.26 on the first attempt; the 3 rows made with that version were deleted and redone)
"$UV" pip install --python "$PY" -c "$BASE/code/constraints_hybrid.txt" llama-index-llms-azure-openai
"$UV" pip freeze --python "$PY" > "$BASE/code/requirements_hybrid_frozen.txt"
grep -q "llama-index-core==0.12.43" "$BASE/code/requirements_hybrid_frozen.txt" || { echo "llama-index-core is not 0.12.43; stopping"; exit 1; }

# 2. Qwen server with a longer context (RAG prompts carry 5 passages), whole model on the GPU
pkill -f "llama-server -m models/Qwen3.8" || true
for i in $(seq 1 30); do pgrep -f "llama-server -m models/Qwen3.8" >/dev/null || break; sleep 1; done
cd "$ROOT"
echo "=== hybrid: llama-server -ngl 99 -c 8192 $(date -u +%FT%TZ) ===" >> "$RUN/llama_server.log"
setsid nohup ~/llama.cpp/build/bin/llama-server -m models/Qwen3.8-27B-Q4_K_S.gguf --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 8192 -np 1 -t 12 --jinja --reasoning-budget 0 >> "$RUN/llama_server.log" 2>&1 &
for i in $(seq 1 120); do curl -s 127.0.0.1:8080/health | grep -q ok && break; sleep 2; done
curl -s 127.0.0.1:8080/health | grep -q ok || { echo "llama-server did not start"; exit 1; }

# 3. pass A
echo "=== pass A $(date -u +%FT%TZ) ==="
"$PY" "$BASE/code/hybrid_local_runner.py" pass_a "$RUN"

# 4. stop Qwen so Phi-4 gets the GPU
pkill -f "llama-server -m models/Qwen3.8" || true
for i in $(seq 1 30); do pgrep -f "llama-server -m models/Qwen3.8" >/dev/null || break; sleep 1; done
nvidia-smi --query-gpu=memory.used --format=csv,noheader

# 5. pass B, then unload Phi-4 from Ollama and export
echo "=== pass B $(date -u +%FT%TZ) ==="
"$PY" "$BASE/code/hybrid_local_runner.py" pass_b "$RUN"
ollama stop phi4 || true
"$PY" "$BASE/code/hybrid_local_runner.py" export "$RUN"
echo "=== chain finished $(date -u +%FT%TZ) ==="
