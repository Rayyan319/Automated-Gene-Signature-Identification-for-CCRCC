"""One entry point. Each subcommand is one step; nothing runs unless you call it.
  build-stats  cluster the up genes, test each cluster for pathways -> stats_table.csv
  naive        one scoring pass, no recall (--mode no_lit | lit)
  build-index  frozen corpus XML -> Chroma index
  pilot        run arms A1, A2, A3
  audit        write the blind audit sheet
  report       per-arm numbers
"""
import argparse
import pandas as pd
from .config import Cfg


def main():
    ap = argparse.ArgumentParser(prog="ccrcc-agent")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build-stats")
    a.add_argument("--deg"); a.add_argument("--expr"); a.add_argument("--split")
    a.add_argument("--hallmark"); a.add_argument("--reactome"); a.add_argument("--out")
    b = sp.add_parser("build-index"); b.add_argument("--xml"); b.add_argument("--index"); b.add_argument("--stats")
    c = sp.add_parser("pilot"); c.add_argument("--stats"); c.add_argument("--index"); c.add_argument("--out")
    d = sp.add_parser("audit"); d.add_argument("--out")
    e = sp.add_parser("report"); e.add_argument("--out")
    f = sp.add_parser("naive"); f.add_argument("--stats"); f.add_argument("--out"); f.add_argument("--mode", default="no_lit"); f.add_argument("--index")
    x, cfg = ap.parse_args(), Cfg()

    if x.cmd == "build-stats":
        from .stats.build_table import run
        t, en = run(x.deg, x.expr, x.split, x.hallmark, x.reactome, x.out)
        print("genes kept:", len(t), "| clusters:", t["cluster"].value_counts().sort_index().to_dict())
    elif x.cmd == "build-index":
        from .corpus.index import build_index
        genes = pd.read_csv(x.stats).query("rank <= @cfg.BAND")["gene"].tolist() if x.stats else None
        print("chunks indexed:", build_index(x.xml, x.index, genes))
    elif x.cmd == "pilot":
        from .llm import LLM
        from .corpus.retriever import Retriever
        from .pilot.run import run_pilot
        for arm, df in run_pilot(cfg, LLM(), Retriever(x.index), pd.read_csv(x.stats), x.out).items():
            print(arm, "panel:", int(df["in_panel"].sum()), "recalled:", int(df["recalled"].sum()))
    elif x.cmd == "naive":
        from .llm import LLM
        from .pilot.naive import run_naive
        ret = None
        if x.mode == "lit":
            from .corpus.retriever import Retriever
            ret = Retriever(x.index)
        p = run_naive(cfg, LLM(), pd.read_csv(x.stats), x.out, x.mode, ret)
        print("naive panel:", int(p["in_panel"].sum()), "genes")
    elif x.cmd == "audit":
        from .pilot.audit import build_audit
        print("audit cases:", build_audit(x.out, cfg))
    elif x.cmd == "report":
        from .pilot.report import arm_report
        r, ov = arm_report(x.out); print(r.to_string(index=False)); print(ov)


if __name__ == "__main__":
    main()
