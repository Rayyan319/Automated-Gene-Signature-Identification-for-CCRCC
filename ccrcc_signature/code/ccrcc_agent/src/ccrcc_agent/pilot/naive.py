"""Naive run: one scoring pass, no recall, no disagreement rule. Writes naive_scores.csv and naive_panel.csv.
mode "no_lit": the model scores from its own knowledge, no documents (the no-retrieval naive arm of Khan et al.).
mode "lit"   : the model scores from retrieved passages, once, with the groundedness check (the A1 base pass)."""
import json
from pathlib import Path
import pandas as pd
from ..config import CRITERIA, RUBRIC
from ..chains import NAIVE_PROMPT, NAIVE_PARSER
from ..agent.agent import Agent
from ..agent.rules import mapped, decide


def _no_lit_rows(cfg, llm, genes, out):
    part = out / "naive_partial.jsonl"                    # one line per finished row, so a stopped run resumes
    rows = [json.loads(l) for l in part.read_text().splitlines()] if part.exists() else []
    done = {(r["gene"], r["criterion"]) for r in rows}
    for g in genes:
        for c in CRITERIA:
            if (g, c) in done:
                continue
            msgs = NAIVE_PROMPT.format_messages(rubric=RUBRIC, fmt=NAIVE_PARSER.get_format_instructions(),
                                                gene=g, criterion=c, definition=CRITERIA[c])
            sc, u = None, {"in": 0, "out": 0, "sec": 0}
            for _ in range(2):
                raw, u = llm.call(msgs)
                try:
                    sc = NAIVE_PARSER.parse(raw); break
                except Exception:
                    continue
            row = {"gene": g, "criterion": c, "score": sc.score if sc else None,
                   "reasoning": sc.reasoning if sc else "", **u}
            rows.append(row)
            with open(part, "a") as f:
                f.write(json.dumps(row) + "\n")
            with open(out / "naive_ledger.jsonl", "a") as f:
                f.write(json.dumps({"gene": g, "criterion": c, **u}) + "\n")
    return pd.DataFrame(rows)


def run_naive(cfg, llm, stats, out, mode="no_lit", retriever=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    stats = stats[stats["rank"] <= cfg.BAND].sort_values("rank").reset_index(drop=True)
    genes = list(stats["gene"])
    if mode == "lit":
        agent = Agent(cfg, llm, retriever, out); agent.arm = "naive"
        rows = agent.base_pass(genes)
        (out / "naive_rows.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows.values()))
        panel = decide(stats, rows, set(), cfg)
        panel.to_csv(out / "naive_panel.csv", index=False)
        return panel
    s = _no_lit_rows(cfg, llm, genes, out)
    s.to_csv(out / "naive_scores.csv", index=False)
    ev = s.groupby("gene")["score"].apply(lambda x: sum(mapped(v) for v in x.dropna()) / max(len(x.dropna()), 1))
    panel = stats.assign(ev_mean=stats["gene"].map(ev))
    panel["total"] = (panel["deg_score"] + panel["ev_mean"]) / 2
    panel = panel.sort_values("total", ascending=False).reset_index(drop=True)
    panel["in_panel"] = panel.index < cfg.K
    panel.to_csv(out / "naive_panel.csv", index=False)
    return panel
