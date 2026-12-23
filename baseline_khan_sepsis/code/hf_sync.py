"""Upload a run folder to the private HF dataset repo every INTERVAL seconds until the run's chain finishes.

The token is read from ~/Rayyan_Thesis/.env inside Python and never printed or logged.
Only changed files are uploaded (huggingface_hub skips identical content).
Usage: venv/bin/python -I baseline_khan_sepsis/code/hf_sync.py RUN_DIR [INTERVAL_SECONDS]
Log: RUN_DIR/hf_sync.log
"""
import datetime, os, sys, time
from huggingface_hub import HfApi

ROOT = "/home/i257611/Rayyan_Thesis"
REPO = "Hothead997/khan-baseline-609"
run_dir = os.path.abspath(sys.argv[1])
interval = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
dest = "thesis_repo/" + os.path.relpath(run_dir, ROOT)
token = [l.split("=", 1)[1].strip() for l in open(os.path.join(ROOT, ".env")) if l.startswith("HF_TOKEN=")][0]
api = HfApi(token=token)
log = open(os.path.join(run_dir, "hf_sync.log"), "a", buffering=1)


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def finished():
    p = os.path.join(run_dir, "chain.log")
    return os.path.exists(p) and "=== chain finished" in open(p).read()


while True:
    done = finished()
    try:
        c = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=run_dir, path_in_repo=dest,
                              ignore_patterns=["*.tmp", "hf_sync.log"],
                              commit_message=f"sync {os.path.basename(run_dir)} {now()}" + (" (final)" if done else ""))
        log.write(f"{now()} uploaded -> {dest} {getattr(c, 'oid', '')}\n")
    except Exception as e:  # network errors: log and try again next round
        log.write(f"{now()} upload failed: {type(e).__name__}: {str(e)[:200]}\n")
    if done:
        log.write(f"{now()} chain finished; final upload done, stopping\n")
        break
    time.sleep(interval)
