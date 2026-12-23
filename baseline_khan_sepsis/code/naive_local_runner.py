"""Naive stage of the Khan et al. baseline, run against a local llama.cpp server.

Prompts are read from the authors' notebook (upstream/notebooks/3_runPipeLine.ipynb, cells 6, 9 and 11)
at the pinned commit, the same way the Kaggle notebook read them. Standard library only.

Audit trail (supervisor's action plan, item 2):
  attempts.jsonl  one line per API attempt: raw response, status, tokens, seconds
  naive_rows.jsonl one line per gene and criterion: final status, parsed score or failure reason
Failed rows are recorded as failures, never as scores of zero. A rerun resumes and retries only
rows that have no 'ok' result.

Usage: python3 naive_local_runner.py RUN_DIR
"""
import csv, json, os, random, re, sys, time, urllib.request, datetime, hashlib, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
UPSTREAM = os.path.join(ROOT, "baseline_khan_sepsis", "upstream")
GPTOSS_NAIVE = os.path.join(ROOT, "baseline_khan_sepsis", "runs", "2026-12_gptoss120b_openrouter_609", "naive_gptoss120b.csv")
MODEL_FILE = os.path.join(ROOT, "models", "Qwen3.8-27B-Q4_K_S.gguf")
MODEL_SHA256 = "668942fa3f7cbe6692fed21663d6f3d272212b0c6a07e4bbdc8cecf22f4ca447"
SERVER = "http://127.0.0.1:8080/v1/chat/completions"

N_GENES, SEED = 20, 2026
ALL_GENES = os.environ.get("NAIVE_ALL_GENES") == "1"   # full 609-gene run
TEMPERATURE, MAX_TOKENS, ATTEMPTS = 0.1, 1024, 3

run_dir = os.path.abspath(sys.argv[1])
os.makedirs(run_dir, exist_ok=True)
ATT, ROWS = os.path.join(run_dir, "attempts.jsonl"), os.path.join(run_dir, "naive_rows.jsonl")

# ---- authors' prompts, executed from their notebook as the Kaggle run did ----
count_tokens = lambda text, model="gpt-4o": 0
count_message_tokens = lambda s, u, model="gpt-4o": 0
cells = json.load(open(os.path.join(UPSTREAM, "notebooks", "3_runPipeLine.ipynb")))["cells"]
for i in (6, 9, 11):
    exec("".join(cells[i]["source"]))
assert len(p_query) == 8

# ---- the 609 PS1 genes (same list as the GPT OSS run); a seeded random 20 ----
csv.field_size_limit(10**8)
all_genes = sorted({r["gene_name"] for r in csv.DictReader(open(GPTOSS_NAIVE))})
assert len(all_genes) == 609, len(all_genes)
genes = all_genes if ALL_GENES else sorted(random.Random(SEED).sample(all_genes, N_GENES))
open(os.path.join(run_dir, "genes.txt"), "w").write("\n".join(genes) + "\n")

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []

def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())

def parse(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    out = json.loads(re.search(r"\{.*\}", txt, flags=re.S).group(0))
    score = float(out["score"])
    if not 0 <= score <= 10:
        raise ValueError(f"score out of range: {score}")
    return out, score

def call(gene, key, text):
    body = json.dumps({
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": build_user_prompt(gene, key, text)}],
        "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }).encode()
    req = urllib.request.Request(SERVER, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)

done = {(r["gene_name"], r["json_key"]) for r in load(ROWS) if r["status"] == "ok"}
todo = [(g, k, t) for g in genes for k, t in p_query.items() if (g, k) not in done]
print(f"{len(genes)} genes, {len(todo)} rows to do, {len(done)} already ok", flush=True)

T0 = time.time()
for n, (gene, key, text) in enumerate(todo, 1):
    row = {"gene_name": gene, "json_key": key, "status": None, "attempts": 0}
    for a in range(1, ATTEMPTS + 1):
        t0, raw, usage, timings = time.time(), None, {}, {}
        try:
            d = call(gene, key, text)
            raw = d["choices"][0]["message"]["content"]
            usage, timings = d.get("usage", {}), d.get("timings", {})
            out, score = parse(raw)
            status = "ok"
        except urllib.error.URLError as e:
            status, out, score = f"http_error: {e}", None, None
        except Exception as e:
            status, out, score = f"parse_error: {type(e).__name__}: {str(e)[:150]}", None, None
        secs = round(time.time() - t0, 2)
        append(ATT, {"gene_name": gene, "json_key": key, "attempt": a, "status": status, "seconds": secs,
                     "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                     "gen_tok_per_s": timings.get("predicted_per_second"), "raw_response": raw,
                     "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
        row.update(status=status, attempts=a, seconds_last=secs,
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
        if status == "ok":
            row.update(score=score, justification=out.get("justification"), references=out.get("references"),
                       model_json_key=out.get("json_key"))
            break
        if status.startswith("http_error"):
            time.sleep(10)
    append(ROWS, row)
    el = time.time() - T0
    print(f"[{n}/{len(todo)}] {gene} {key}: {row['status'][:40]} | {row['seconds_last']}s | "
          f"elapsed {el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.0f} min left", flush=True)

# ---- totals and run record ----
rows = {}
for r in load(ROWS):
    rows[(r["gene_name"], r["json_key"])] = r          # last result per row wins
att = load(ATT)
ok = [r for r in rows.values() if r["status"] == "ok"]
llama_commit = subprocess.run(["git", "-C", os.path.expanduser("~/llama.cpp"), "describe", "--tags", "--always"],
                              capture_output=True, text=True).stdout.strip()
record = {
    "pipeline": "baseline_khan_sepsis", "stage": "naive", "run": os.path.basename(run_dir),
    "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "upstream_commit": subprocess.run(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "model_file": os.path.basename(MODEL_FILE), "model_sha256": MODEL_SHA256,
    "server": "llama.cpp llama-server " + llama_commit + ("; -c 8192 -ngl 99 -np 1 -t 12 --jinja --reasoning-budget 0 (thinking off); "
              "whole model on the GPU, GPU not shared" if ALL_GENES else
              "; -c 4096 -np 1 -t 12 --jinja --reasoning-budget 0 (thinking off); "
              "-ngl 36 for rows 1-89 (GPU shared, ~10.8 GB free); a power outage stopped the run on 2026-12-23; "
              "resumed with -ngl 50 for rows 90-122 (~15 GB free); after the other GPU services stopped, "
              "restarted with all layers on the GPU (-ngl 99) for rows 123+. GPU offload changes speed, not model output."),
    "settings": {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "attempts_per_row": ATTEMPTS,
                 "response_format": "json_object"},
    "gene_selection": "all 609 PS1 genes" if ALL_GENES else f"seeded random sample: random.Random({SEED}).sample(sorted 609 PS1 genes, {N_GENES})",
    "genes": genes,
    "totals": {"rows_expected": len(genes) * 8, "rows_attempted": len(rows), "rows_ok": len(ok),
               "rows_failed": len(rows) - len(ok), "api_attempts": len(att),
               "retries": len(att) - len(rows),
               "prompt_tokens": sum(a["prompt_tokens"] or 0 for a in att),
               "completion_tokens": sum(a["completion_tokens"] or 0 for a in att),
               "seconds_total": round(sum(a["seconds"] for a in att), 1)},
    "billed_cost_usd": 0.0,
    "notes": ["Local run; no API cost. Electricity not measured."] + (
              ["The 160 rows of the 20-gene run (runs/2026-12_qwen3.8-27b_local_20gene) were copied in and not rerun; same model, prompts and settings."]
              if ALL_GENES else
              ["GPU shared with other users' processes during the run (about 10.8 GB of 20 GB free), so speed is not the full-GPU speed."]),
}
json.dump(record, open(os.path.join(run_dir, "run_record.json"), "w"), indent=2)
print(json.dumps(record["totals"], indent=2))
