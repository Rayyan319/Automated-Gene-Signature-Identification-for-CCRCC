"""The one agent. The model scores a criterion from passages and proposes queries. Nothing else."""
import json
from pathlib import Path
from ..config import CRITERIA, RUBRIC
from ..chains import SCORE_PROMPT, SCORE_PARSER, QUERY_PROMPT, QUERY_PARSER
from .grounding import grounded_share


class Agent:
    def __init__(self, cfg, llm, retriever, out):
        self.cfg, self.llm, self.ret, self.out, self.arm = cfg, llm, retriever, Path(out), "base"

    def _log(self, gene, crit, kind, u):
        cost = (u["in"] * self.cfg.PRICE_IN + u["out"] * self.cfg.PRICE_OUT) / 1e6
        with open(self.out / "ledger.jsonl", "a") as f:
            f.write(json.dumps({"arm": self.arm, "gene": gene, "criterion": crit, "kind": kind, **u, "usd_est": cost}) + "\n")

    def score_row(self, gene, crit, passages, rnd):
        text = "\n\n".join(f"[{p['pmcid']}] {p['text']}" for p in passages) or "(no passages found)"
        msgs = SCORE_PROMPT.format_messages(rubric=RUBRIC, fmt=SCORE_PARSER.get_format_instructions(),
                                            gene=gene, criterion=crit, definition=CRITERIA[crit], passages=text)
        sc = None
        for _ in range(2):                                   # one retry on a bad reply
            raw, u = self.llm.call(msgs); self._log(gene, crit, "score", u)
            try:
                sc = SCORE_PARSER.parse(raw); break
            except Exception:
                continue
        row = {"gene": gene, "criterion": crit, "round": rnd, "passages": passages, "score": None,
               "status": "parse_failed", "raw": sc.model_dump() if sc else None}
        if sc is None:
            return row
        share = grounded_share(sc.evidence, passages)
        if share is None:
            row["status"] = "no_evidence" if sc.score == 0 else "ungrounded"
        else:
            row["status"] = "grounded" if share >= self.cfg.GROUND_MIN else "ungrounded"
        if row["status"] in ("grounded", "no_evidence"):
            row["score"] = sc.score
        return row

    def base_pass(self, genes):
        rows = {}
        for g in genes:
            for c in CRITERIA:
                ps = self.ret.search(g, CRITERIA[c], self.cfg.PASSAGES, self.cfg.FETCH)
                rows[(g, c)] = self.score_row(g, c, ps, "base")
        return rows

    def recall(self, gene, rows):
        """Evidence recall: propose queries, retrieve again, score again."""
        for c in CRITERIA:
            r = rows[(gene, c)]
            if r["score"] is not None and r["score"] >= self.cfg.RECALL_BELOW:
                continue
            msgs = QUERY_PROMPT.format_messages(n=self.cfg.QUERIES, fmt=QUERY_PARSER.get_format_instructions(),
                gene=gene, criterion=c, definition=CRITERIA[c], previous=f"{r['status']}, score {r['score']}")
            raw, u = self.llm.call(msgs); self._log(gene, c, "queries", u)
            try:
                qs = QUERY_PARSER.parse(raw).queries[: self.cfg.QUERIES]
            except Exception:
                qs = []
            seen = {p["pmcid"]: p for p in r["passages"]}
            for q in qs:
                for p in self.ret.search(gene, q, self.cfg.PASSAGES, self.cfg.FETCH):
                    seen.setdefault(p["pmcid"], p)
            rows[(gene, c)] = self.score_row(gene, c, list(seen.values()), "recall")
