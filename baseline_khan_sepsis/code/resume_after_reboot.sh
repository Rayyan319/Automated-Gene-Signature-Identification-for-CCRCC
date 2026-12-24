#!/usr/bin/env bash
# Run from cron at boot (@reboot). If the 609-gene run has not finished, resume it and its HF sync.
# Safe to run more than once: flock stops a second copy, and every stage skips rows already done.
set -uo pipefail
ROOT=/home/i257611/Rayyan_Thesis
BASE=$ROOT/baseline_khan_sepsis
RUN=$BASE/runs/2026-12_qwen3.8-27b_local_609
LOG=$RUN/resume.log
exec 9>"$RUN/.resume.lock"
flock -n 9 || exit 0
exec >> "$LOG" 2>&1
echo "=== resume check $(date -u +%FT%TZ) ==="

grep -q "=== chain finished" "$RUN/chain.log" 2>/dev/null && { echo "run already finished; nothing to do"; exit 0; }
pgrep -f "[f]ull609_chain.sh" >/dev/null && { echo "chain already running"; exit 0; }

# wait for the GPU driver and the network (up to 10 min)
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && curl -s -m 5 https://huggingface.co >/dev/null && break; sleep 10; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

# Qwen needs ~15.5 GB with every layer on the GPU. Other users' services can start at boot and hold
# the GPU, so wait (checking every 2 min, up to 48 h) until at least 16 GB is free instead of failing.
for i in $(seq 1 1440); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "${free:-0}" -ge 16000 ] && break
  [ $((i % 15)) -eq 1 ] && echo "$(date -u +%FT%TZ) waiting for GPU memory: ${free} MiB free; holders: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
  sleep 120
done
echo "$(date -u +%FT%TZ) GPU free: ${free} MiB"

# a power cut can leave a half-written result file; remove unreadable ones so they are redone
"$BASE/venv/bin/python" - "$RUN/hybrid_pkl" <<'EOF'
import glob, os, pickle, sys
bad = 0
for f in glob.glob(os.path.join(sys.argv[1], "*.pkl")):
    try:
        pickle.load(open(f, "rb"))
    except Exception:
        os.remove(f); bad += 1; print("removed unreadable", os.path.basename(f))
print(f"pickle check done, {bad} removed")
EOF
# the same for a cut-off last line in the naive row files
for f in "$RUN/naive_rows.jsonl" "$RUN/attempts.jsonl"; do
  [ -s "$f" ] && python3 - "$f" <<'EOF'
import json, sys
p = sys.argv[1]; lines = open(p).read().splitlines(); good = []
for l in lines:
    try: json.loads(l); good.append(l)
    except Exception: print("dropped broken line in", p)
if len(good) != len(lines): open(p, "w").write("\n".join(good) + "\n")
EOF
done

echo "restarting chain and HF sync"
cd "$ROOT"
setsid nohup bash "$BASE/code/full609_chain.sh" >/dev/null 2>&1 < /dev/null &
pgrep -f "[h]f_sync.py" >/dev/null || setsid nohup "$ROOT/venv/bin/python" -I "$BASE/code/hf_sync.py" "$RUN" 1800 >/dev/null 2>&1 < /dev/null &
echo "started $(date -u +%FT%TZ)"
