"""All gates and rules. Plain code. Written before the run, frozen during it."""
import pandas as pd
from ..config import CRITERIA


def mapped(s):                       # same bins as the baseline: 7-10, 4-6, 0-3
    return 1.0 if s >= 7 else 0.7 if s >= 4 else 0.3


def gene_evidence(rows, gene, cfg):
    mine = [rows[(gene, c)] for c in CRITERIA]
    valid = [r["score"] for r in mine if r["score"] is not None]
    grounded = sum(1 for r in mine if r["status"] == "grounded")
    mean = sum(mapped(s) for s in valid) / len(valid) if valid else 0.0
    cat = "high" if mean >= cfg.HIGH else "low" if (mean <= cfg.LOW or grounded < cfg.MIN_GROUNDED) else "mid"
    return {"ev_mean": mean, "grounded": grounded, "has_evidence": grounded >= cfg.MIN_GROUNDED, "category": cat}


def disagrees(rank, category, cfg):
    """DRAFT test. A top-K gene with low evidence, or a gene below K with high evidence."""
    return (rank <= cfg.K and category == "low") or (rank > cfg.K and category == "high")


def pick_recall(arm, stats, base_rows, cfg):
    if arm == "A1":
        return []
    near = stats.assign(d=(stats["rank"] - cfg.K).abs()).sort_values(["d", "rank"])
    if arm == "A3":
        keep = [disagrees(r.rank, gene_evidence(base_rows, r.gene, cfg)["category"], cfg) for r in near.itertuples()]
        near = near[keep]
    return list(near["gene"].head(cfg.CAP))


def decide(stats, rows, recalled, cfg):
    out = []
    for r in stats.itertuples():
        ev = gene_evidence(rows, r.gene, cfg)
        total = (r.deg_score + ev["ev_mean"]) / 2   # two equal parts; the cluster test is a gate, not a score
        out.append({"gene": r.gene, "rank": r.rank, "deg": r.deg_score,
                    "cluster": r.cluster, **ev, "total": total, "recalled": r.gene in recalled})
    df = pd.DataFrame(out)
    kept = df[df["has_evidence"]].sort_values("total", ascending=False)        # no evidence = drop
    df["in_panel"] = df["gene"].isin(kept["gene"].head(cfg.K))
    s = kept["total"].to_numpy()[: 2 * cfg.K]
    df.attrs["largest_gap_after"] = int((s[:-1] - s[1:]).argmax() + 1) if len(s) > 1 else 0
    return df
