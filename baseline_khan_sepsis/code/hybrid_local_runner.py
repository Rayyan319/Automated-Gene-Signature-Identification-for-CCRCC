"""Hybrid stage of the Khan et al. baseline, run locally in two passes.

  Pass A (task model): retrieval + RAG answer + fusion for every naive row, using the authors'
         HybridLLMEvaluator unchanged except for the patches below. The faithfulness check is deferred.
  Pass B (judge):      Phi-4 through Ollama runs the authors' FaithfulnessEvaluator on the saved
         query, RAG answer and retrieved passages, and writes the verdict into the same result file.

Splitting the passes gives the same results as the authors' row-by-row order because their fusion
prompt uses only the naive and RAG scores and justifications, never the faithfulness verdict
(hybrid_llm_eval.py, _process_one / _build_fusion_prompt, commit 4d14ac7). It lets each model have
the whole GPU in turn.

Patches to the authors' code (applied at run time, the upstream file is not edited):
  1. The cross-encoder reranker is created once and reused. Upstream creates a new one for every
     query, which crashed the Kaggle GPT OSS run ("Cannot copy out of meta tensor").
  2. An 'openai_like' provider (the same patch the Kaggle notebook applied) so the task model can be
     the local llama.cpp server. Token usage of every task-model call is logged.
  3. Pass A only: _evaluate_faithfulness returns "Not Evaluated"; pass B fills it in.

Usage:
  venv/bin/python hybrid_local_runner.py pass_a RUN_DIR    (llama-server with Qwen must be running)
  venv/bin/python hybrid_local_runner.py pass_b RUN_DIR    (stop llama-server first; Ollama serves Phi-4)
  venv/bin/python hybrid_local_runner.py export RUN_DIR
"""
import asyncio, csv, glob, json, os, pickle, sys, threading, time, datetime

MODE, RUN_DIR = sys.argv[1], os.path.abspath(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
UPSTREAM_NB = os.path.join(BASE, "upstream", "notebooks")
DB_DIR = os.path.join(BASE, "data", "vectordb", "fullSepsis_vApr29")
GPTOSS_NAIVE = os.path.join(BASE, "runs", "2026-12_gptoss120b_openrouter_609", "naive_gptoss120b.csv")
HDIR = os.path.join(RUN_DIR, "hybrid_pkl")
LEDGER = os.path.join(RUN_DIR, "hybrid_ledger.jsonl")
TASK_URL, TASK_MODEL = "http://127.0.0.1:8080/v1", "qwen3.8-27b-local"
OLLAMA_URL, JUDGE = "http://127.0.0.1:11434", "phi4"
lock = threading.Lock()

def log(row):
    row["utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with lock, open(LEDGER, "a") as f:
        f.write(json.dumps(row, default=str) + "\n"); f.flush(); os.fsync(f.fileno())

def rows_in_dir():
    return sorted(glob.glob(os.path.join(HDIR, "*.pkl")))

# ------------------------------------------------------------------ export (no models needed)
if MODE == "export":
    import pandas as pd
    out = []
    for f in rows_in_dir():
        r = pickle.load(open(f, "rb"))
        nodes = r.get("rag_noderetrived") or []
        out.append({"gene_name": r.get("gene_name"), "key_norm": r.get("json_key"),
                    "naive": r.get("naive_score"), "rag": r.get("rag_score"),
                    "pass": str(r.get("RAG_Evaluation_Result", "")).lower().startswith("pass"),
                    "judge_result": r.get("RAG_Evaluation_Result"), "final": r.get("final_score"),
                    "decision": r.get("final_answer"), "n_passages": len(nodes),
                    "passage_pmids": ";".join(str(n.node.metadata.get("pubmed_id", "")) for n in nodes)})
    pd.DataFrame(out).to_csv(os.path.join(RUN_DIR, "hybrid_rows_qwen3.8-27b_local.csv"), index=False)
    print(len(out), "rows exported")
    sys.exit(0)

# ------------------------------------------------------------------ shared setup: authors' code + index
sys.path.insert(0, UPSTREAM_NB)
import nest_asyncio; nest_asyncio.apply()
import pandas as pd, chromadb
import hybrid_llm_eval as H
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.evaluation import FaithfulnessEvaluator
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.ollama import Ollama

# Patch 1: one reranker, reused (same model and top_n as upstream)
_RERANK = {}
def _retriever_rerank(self, query, top_k=None, top_rank=None):
    top_k = top_k or self.config.retriever_top_k
    top_rank = top_rank or self.config.rerank_top_k
    self.retriever.similarity_top_k = top_k
    nodes = self.retriever.retrieve(query)
    if top_rank not in _RERANK:
        _RERANK[top_rank] = SentenceTransformerRerank(model="cross-encoder/ms-marco-MiniLM-L-2-v2", top_n=top_rank)
    return _RERANK[top_rank].postprocess_nodes(nodes, H.QueryBundle(query))
H.HybridLLMEvaluator._retriever_rerank = _retriever_rerank

# Patch 2: openai_like provider with token logging
class LoggedOpenAILike(OpenAILike):
    async def acomplete(self, prompt, formatted=False, **kw):
        t0 = time.time()
        resp = await super().acomplete(prompt, formatted=formatted, **kw)
        raw = resp.raw if isinstance(resp.raw, dict) else getattr(resp.raw, "model_dump", lambda: {})()
        u = (raw or {}).get("usage") or {}
        log({"pass": "A", "call": "task", "seconds": round(time.time() - t0, 2),
             "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
             "prompt_head": str(prompt)[:80]})
        return resp

_orig_get_llm = H.HybridConfig.get_llm
def get_llm(self, cfg, role="task"):
    if cfg.get("provider") == "openai_like":
        return LoggedOpenAILike(model=cfg["model_name"], api_key="none", api_base=cfg["base_url"],
                                is_chat_model=True, context_window=cfg.get("context_window", 8192))
    return _orig_get_llm(self, cfg, role)
H.HybridConfig.get_llm = get_llm

def build_index():
    client = chromadb.PersistentClient(path=DB_DIR)
    names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    emb = HuggingFaceEmbedding(model_name="allenai/specter2_base", device="cpu")
    Settings.embed_model, Settings.llm = emb, None
    vs = ChromaVectorStore(chroma_collection=client.get_collection(names[0]))
    return VectorStoreIndex.from_vector_store(vector_store=vs, storage_context=StorageContext.from_defaults(vector_store=vs),
                                              embed_model=emb)

def config():
    return H.HybridConfig(
        hybrid_dir=HDIR, ollama_server=OLLAMA_URL, retriever_top_k=25, rerank_top_k=5,   # as the Kaggle run
        ollama_options={"temperature": 0.2, "num_predict": 1024, "top_p": 0.95},
        llm_eval={"provider": "ollama", "model_name": JUDGE, "base_url": OLLAMA_URL + "/"},
        llm_task={"provider": "openai_like", "model_name": TASK_MODEL, "base_url": TASK_URL, "context_window": 8192})

# ------------------------------------------------------------------ pass A
if MODE == "pass_a":
    async def _deferred(self, data):                       # Patch 3
        return {"RAG_Evaluation_Result": "Not Evaluated", "RAG_Reasoning": ""}
    H.HybridLLMEvaluator._evaluate_faithfulness = _deferred

    csv.field_size_limit(10**8)
    names = {r["gene_name"]: r["gene_full_name"] for r in csv.DictReader(open(GPTOSS_NAIVE))}
    naive = [json.loads(l) for l in open(os.path.join(RUN_DIR, "naive_rows.jsonl")) if l.strip()]
    last = {}
    for r in naive:
        last[(r["gene_name"], r["json_key"])] = r
    ok = [r for r in last.values() if r["status"] == "ok"]
    df = pd.DataFrame([{"gene_name": r["gene_name"], "json_key": r["json_key"], "score": r["score"],
                        "justification": r["justification"], "gene_full_name": names[r["gene_name"]]} for r in ok])
    df = df.sort_values(["gene_name", "json_key"]).reset_index(drop=True)
    print(f"pass A: {len(df)} naive rows; {len(rows_in_dir())} result files already present", flush=True)
    ev = H.HybridLLMEvaluator(config(), index=build_index())
    for i in df.index:
        t0 = time.time()
        okrow = asyncio.run(ev._process_one(i, df))
        log({"pass": "A", "call": "row", "gene_name": df.loc[i, "gene_name"], "json_key": df.loc[i, "json_key"],
             "status": "ok" if okrow else "failed", "seconds": round(time.time() - t0, 2)})
        print(f"[A {i+1}/{len(df)}] {df.loc[i,'gene_name']} {df.loc[i,'json_key']}: "
              f"{'ok' if okrow else 'FAILED'} {time.time()-t0:.1f}s", flush=True)

# ------------------------------------------------------------------ pass B
if MODE == "pass_b":
    judge = Ollama(model=JUDGE, request_timeout=1200.0, base_url=OLLAMA_URL)   # same as upstream get_llm
    fe = FaithfulnessEvaluator(llm=judge)
    files = rows_in_dir()
    print(f"pass B: {len(files)} result files", flush=True)
    for n, f in enumerate(files, 1):
        r = pickle.load(open(f, "rb"))
        if r.get("RAG_Evaluation_Result") not in (None, "Not Evaluated"):
            continue
        t0 = time.time()
        try:
            res = asyncio.run(fe.aevaluate(query=r["query"].split("Score:")[0],      # upstream rag_query
                                           response=r["rag_justification"],
                                           contexts=[nd.text for nd in r["rag_noderetrived"]]))
            r["RAG_Evaluation_Result"] = "Pass" if res.passing else "Fail"
            r["RAG_Reasoning"] = res.feedback
            status = r["RAG_Evaluation_Result"]
        except Exception as e:
            status = f"judge_error: {type(e).__name__}: {str(e)[:120]}"
        r["RAG_evalutator"] = JUDGE
        tmp = f + ".tmp"
        pickle.dump(r, open(tmp, "wb")); os.replace(tmp, f)
        log({"pass": "B", "call": "row", "gene_name": r.get("gene_name"), "json_key": r.get("json_key"),
             "status": status, "seconds": round(time.time() - t0, 2)})
        print(f"[B {n}/{len(files)}] {r.get('gene_name')} {r.get('json_key')}: {status} {time.time()-t0:.1f}s", flush=True)
