"""Control-flow tests with a fake model and fake retriever. No network, no GPU."""
import json, random, numpy as np, pandas as pd
from ccrcc_agent.config import Cfg
from ccrcc_agent.corpus.chunk import chunk_xml
from ccrcc_agent.stats.build_table import build_table
from ccrcc_agent.stats.clusters import cluster_genes, cluster_enrichment, passing_clusters
from ccrcc_agent.pilot.naive import run_naive
from ccrcc_agent.pilot.run import run_pilot
from ccrcc_agent.pilot.audit import build_audit
from ccrcc_agent.pilot.report import arm_report


class FakeRet:
    def search(self, gene, query, k, fetch):
        return [{"pmcid": f"PMC{sum(map(ord, gene))}", "text": f"{gene} is upregulated in ccRCC and linked to hypoxia."}]


class FakeLLM:
    def __init__(self): self.r = random.Random(1)
    def call(self, msgs):
        t, u = msgs[-1].content, {"in": 100, "out": 20, "sec": 0.01}
        if "First-pass result" in t:
            return json.dumps({"queries": ["gene ccRCC survival"]}), u
        g = t.split("Gene: ")[1].split("\n")[0]
        if self.r.random() < 0.6:
            return json.dumps({"score": self.r.randint(4, 9), "reasoning": "x", "evidence": [
                {"pmcid": f"PMC{sum(map(ord, g))}", "quote": f"{g} is upregulated in ccRCC"}]}), u
        return json.dumps({"score": 0, "reasoning": "none", "evidence": []}), u


def stats40():
    return pd.DataFrame({"gene": [f"G{i}" for i in range(1, 41)], "rank": range(1, 41),
                         "deg_score": [1 - i / 50 for i in range(40)], "cluster": [1] * 40})


def test_arms_audit_report(tmp_path):
    cfg = Cfg()
    panels = run_pilot(cfg, FakeLLM(), FakeRet(), stats40(), tmp_path)
    assert all(int(p["in_panel"].sum()) == cfg.K for p in panels.values())
    assert panels["A1"]["recalled"].sum() == 0 and panels["A2"]["recalled"].sum() == cfg.CAP
    assert panels["A3"]["recalled"].sum() <= cfg.CAP
    assert build_audit(tmp_path, cfg) > 0
    sheet = pd.read_csv(tmp_path / "audit_sheet_blind.csv")
    assert "arm" not in sheet.columns                      # reviewer must not see the arm
    r, ov = arm_report(tmp_path)
    assert list(r["arm"]) == ["A1", "A2", "A3"] and r.loc[0, "recall_calls"] == 0


def test_base_pass_is_shared(tmp_path):
    run_pilot(Cfg(), FakeLLM(), FakeRet(), stats40(), tmp_path)
    n1 = sum(1 for _ in open(tmp_path / "ledger.jsonl"))
    run_pilot(Cfg(), FakeLLM(), FakeRet(), stats40(), tmp_path)   # second run must not redo the base pass
    base_calls = [json.loads(l) for l in open(tmp_path / "ledger.jsonl") if json.loads(l)["arm"] == "base"]
    assert len(base_calls) >= 35 * 8


def test_ungrounded_quote_is_not_scored(tmp_path):
    class Liar(FakeLLM):
        def call(self, msgs):
            t, u = msgs[-1].content, {"in": 1, "out": 1, "sec": 0}
            if "First-pass result" in t: return json.dumps({"queries": []}), u
            return json.dumps({"score": 9, "reasoning": "x", "evidence": [{"pmcid": "PMC1", "quote": "invented"}]}), u
    p = run_pilot(Cfg(), Liar(), FakeRet(), stats40(), tmp_path)
    assert not p["A1"]["has_evidence"].any()               # all rows ungrounded, all genes dropped


def test_chunk_xml(tmp_path):
    f = tmp_path / "a.xml"
    f.write_text("<article><front><article-id pub-id-type='pmcid'>PMC99</article-id></front>"
                 "<body><sec><title>Results</title><p>FGFR2 up.</p><p>CA9 high.</p></sec></body></article>")
    c = chunk_xml(f)
    assert c[0]["pmcid"] == "PMC99" and "CA9" in c[0]["text"]


def test_clusters_and_gate(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(60, 1)), rng.normal(size=(60, 1))
    X = np.hstack([a + 0.1 * rng.normal(size=(60, 12)), b + 0.1 * rng.normal(size=(60, 10)), rng.normal(size=(60, 3))])
    genes = [f"A{i}" for i in range(12)] + [f"B{i}" for i in range(10)] + ["N1", "N2", "N3"]
    cl = cluster_genes(X, genes, 0.5)
    assert cl.set_index("gene").loc["A0", "cluster"] == cl.set_index("gene").loc["A11", "cluster"]
    assert cl.set_index("gene").loc["A0", "cluster"] != cl.set_index("gene").loc["B0", "cluster"]
    assert cl["cluster"].min() == 1
    (tmp_path / "h.gmt").write_text("SET_A\tx\t" + "\t".join(genes[:12]) + "\n"); (tmp_path / "r.gmt").write_text("")
    cl2 = cl.assign(cluster=cl["cluster"].where(cl["cluster"] <= 5, 0))
    en = cluster_enrichment(cl2, tmp_path / "h.gmt", tmp_path / "r.gmt", top_n=3)
    deg = pd.DataFrame({"symbol": genes, "log2FoldChange": np.linspace(5, 1, len(genes))})
    t = build_table(deg, cl2, en)
    assert set(t["cluster"]) <= set(passing_clusters(en)) and t["rank"].tolist() == list(range(1, len(t) + 1))


def test_naive_no_lit(tmp_path):
    class Ask(FakeLLM):
        def call(self, msgs):
            return json.dumps({"score": 8, "reasoning": "known"}), {"in": 10, "out": 5, "sec": 0}
    p = run_naive(Cfg(), Ask(), stats40(), tmp_path, "no_lit")
    assert int(p["in_panel"].sum()) == Cfg().K and (tmp_path / "naive_scores.csv").exists()


def test_naive_lit(tmp_path):
    p = run_naive(Cfg(), FakeLLM(), stats40(), tmp_path, "lit", FakeRet())
    assert int(p["in_panel"].sum()) == Cfg().K
