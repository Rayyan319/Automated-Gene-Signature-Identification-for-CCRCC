"""Run the three arms on one shared first pass."""
import copy, json, os, time
from dataclasses import asdict
from pathlib import Path
from ..config import Cfg, CRITERIA
from ..agent.agent import Agent
from ..agent.rules import pick_recall, decide


def run_pilot(cfg, llm, retriever, stats, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    conf = out / "run_config.json"
    if not conf.exists():                                      # written once, before the first call
        json.dump({"cfg": asdict(cfg), "criteria": CRITERIA, "backend": os.environ.get("LLM_BACKEND", "openrouter"),
                   "model": os.environ.get("GROQ_MODEL") or os.environ.get("OPENROUTER_MODEL"),
                   "provider": os.environ.get("OPENROUTER_PROVIDER"), "date": time.strftime("%Y-%m-%d")},
                  open(conf, "w"), indent=2)
    stats = stats[stats["rank"] <= cfg.BAND].sort_values("rank").reset_index(drop=True)
    agent = Agent(cfg, llm, retriever, out)
    basep = out / "base_rows.jsonl"
    if basep.exists():                                         # shared first pass is never redone
        base = {(r["gene"], r["criterion"]): r for r in map(json.loads, open(basep))}
    else:
        base = agent.base_pass(list(stats["gene"]))
        basep.write_text("".join(json.dumps(v) + "\n" for v in base.values()))
    panels = {}
    for arm in ("A1", "A2", "A3"):
        agent.arm = arm
        rows, chosen = copy.deepcopy(base), pick_recall(arm, stats, base, cfg)
        for g in chosen:
            agent.recall(g, rows)
        df = decide(stats, rows, set(chosen), cfg)
        df.to_csv(out / f"panel_{arm}.csv", index=False)
        (out / f"rows_{arm}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows.values()))
        panels[arm] = df
    return panels
