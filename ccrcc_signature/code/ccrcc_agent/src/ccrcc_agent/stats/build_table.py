"""Build the ranked stats table the agent reads.
Columns: gene, direction, log2fc, deg_score, cluster, rank
Only genes in the top clusters that share an enriched pathway are kept; the rest are excluded.
Rank = fold change (deg_score), highest first. Development patients only."""
import pandas as pd
from .clusters import expression_matrix, cluster_genes, cluster_enrichment, passing_clusters, TOP_N, MIN_R


def build_table(deg, clusters, enrich):
    """deg: the up-gene table (symbol, log2FoldChange). clusters: gene, cluster. enrich: cluster_enrichment output."""
    ok = passing_clusters(enrich)
    d = deg.rename(columns={"symbol": "gene", "log2FoldChange": "log2fc"})[["gene", "log2fc"]].copy()
    d = d.merge(clusters, on="gene")
    d["direction"] = d["log2fc"].map(lambda x: "up" if x > 0 else "down")
    d["deg_score"] = d["log2fc"].abs().rank(pct=True)                 # 0 to 1, stronger change = higher
    d = d[d["cluster"].isin(ok)].sort_values("deg_score", ascending=False).reset_index(drop=True)
    d["rank"] = d.index + 1
    return d[["gene", "direction", "log2fc", "deg_score", "cluster", "rank"]]


def run(deg_path, counts_path, split_path, hallmark_gmt, reactome_gmt, out_csv):
    deg = pd.read_csv(deg_path)
    expr = expression_matrix(counts_path, split_path, deg["Ensembl_ID"])
    clusters = cluster_genes(expr.values, deg["symbol"], MIN_R)
    clusters.loc[clusters["cluster"] > TOP_N, "cluster"] = 0           # 0 = outside the top clusters
    enrich = cluster_enrichment(clusters, hallmark_gmt, reactome_gmt)
    table = build_table(deg, clusters, enrich)
    base = str(out_csv).rsplit(".", 1)[0]
    clusters.to_csv(base + "_clusters.csv", index=False)
    enrich.to_csv(base + "_cluster_enrichment.csv", index=False)
    table.to_csv(out_csv, index=False)
    return table, enrich
