#!/usr/bin/env bash
# Set up the hybrid stage of the Khan et al. baseline on this machine.
# Matches the Kaggle GPT OSS run: Python 3.13, the same pinned llama-index versions, Phi-4 through Ollama.
# Differences: PyTorch is the CPU build (embedding and reranker run on the CPU, as the Kaggle run's embedding did);
# the task model is Qwen3.8-27B on a local llama.cpp server instead of GPT OSS on OpenRouter.
set -euo pipefail
BASE="$(cd "$(dirname "$0")/.." && pwd)"          # baseline_khan_sepsis/
LOG="$BASE/code/setup_hybrid.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== setup started $(date -u +%FT%TZ) ==="

# 1. uv (installed into its own small venv, no system changes), then Python 3.13 and the project venv
if [ ! -x "$HOME/.local/uv-venv/bin/uv" ]; then
  python3 -m venv "$HOME/.local/uv-venv"
  "$HOME/.local/uv-venv/bin/pip" install -q uv
fi
UV="$HOME/.local/uv-venv/bin/uv"
"$UV" python install 3.13
"$UV" venv --python 3.13 "$BASE/venv"
PY="$BASE/venv/bin/python"

# 2. Vector database (Zenodo record 15802241), streamed and unpacked without keeping the archive; MD5 checked
DB_URL="https://zenodo.org/api/records/15802241/files/fullSepsis_vApr29.tar.gz/content"
DB_MD5="e5d4d3bcd43f22ec0563aa7d0eec2045"
mkdir -p "$BASE/data/vectordb"
if [ ! -f "$BASE/data/vectordb/fullSepsis_vApr29/chroma.sqlite3" ]; then
  ( curl -fsSL "$DB_URL" | tee >(md5sum | cut -d' ' -f1 > "$BASE/data/vectordb/download.md5") \
      | tar -xz -C "$BASE/data/vectordb" ) &
  DB_PID=$!
fi

# 3. Phi-4 judge through the system Ollama service (same model tag as the Kaggle run)
( ollama pull phi4 ) &
PHI_PID=$!

# 4. Python libraries (versions pinned as in the Kaggle notebook)
"$UV" pip install --python "$PY" --index-url https://download.pytorch.org/whl/cpu torch
"$UV" pip install --python "$PY" \
  llama-index-core==0.12.43 llama-index-workflows==0.2.2 llama-index-instrumentation==0.2.0 \
  chromadb llama-index-vector-stores-chroma llama-index-embeddings-huggingface \
  llama-index-llms-ollama llama-index-llms-openai-like \
  sentence-transformers ollama tenacity nest_asyncio tqdm openai pandas requests

wait ${DB_PID:-} 2>/dev/null || true
if [ -f "$BASE/data/vectordb/download.md5" ]; then
  GOT=$(cat "$BASE/data/vectordb/download.md5")
  [ "$GOT" = "$DB_MD5" ] && echo "vector database MD5 OK ($GOT)" || { echo "vector database MD5 MISMATCH: $GOT"; exit 1; }
fi
wait $PHI_PID
ollama list | grep -i phi4

"$UV" pip freeze --python "$PY" > "$BASE/code/requirements_hybrid_frozen.txt"
du -sh "$BASE/venv" "$BASE/data/vectordb"
df -h / | tail -1
echo "=== setup finished $(date -u +%FT%TZ) ==="
