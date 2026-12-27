"""Cluster the up genes by correlation, then test each cluster for shared pathways.

Order (as in the FGFR2 thesis): cluster first, enrich second.
 1. expression_matrix : development tumours, one per patient, log2 counts per million
 2. cluster_genes     : Spearman correlation, average-linkage clustering, cut where mean r inside a cluster >= MIN_R
 3. cluster_enrichment: Fisher test of each cluster against the other up genes (background = all up genes),
                        Hallmark and Reactome sets of 10 to 500 genes, Benjamini-Hochberg within each cluster
Development patients only.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata, fisher_exact
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests

MIN_R = 0.5      # mean correlation inside a cluster
TOP_N = 5        # clusters kept, largest first
FDR = 0.05


def expression_matrix(counts_path, split_path, ensembl_ids):
    """Samples x genes, log2(CPM + 1). The Xena file holds log2(count+1), converted back to counts first."""
    m = pd.read_csv(counts_path, sep="\t", index_col=0, compression="infer")
    counts = np.rint(np.power(2.0, m) - 1).clip(lower=0)
    split = pd.read_csv(split_path).set_index("patient")
    tum = pd.DataFrame({"sample": [c for c in counts.columns if c[13:15] == "01"]})
    tum["patient"] = tum["sample"].str[:12]
    tum = tum.drop_duplicates("patient")
    tum = tum[tum["patient"].map(split["set"]) == "development"]
    lib = counts[tum["sample"]].sum(axis=0)                          # library size over all genes
    return np.log2(counts.loc[list(ensembl_ids), tum["sample"]] / lib * 1e6 + 1).T


def cluster_genes(expr, genes, min_r=MIN_R):
    """expr: samples x genes (numpy). Returns one cluster label per gene, 1 = largest cluster."""
    ranks = np.apply_along_axis(rankdata, 0, np.asarray(expr))
    r = np.corrcoef(ranks, rowvar=False).clip(-1, 1)
    d = 1 - r
    np.fill_diagonal(d, 0)
    lab = fcluster(linkage(squareform((d + d.T) / 2, checks=False), "average"), t=1 - min_r, criterion="distance")
    order = pd.Series(lab).value_counts().index
    new = {old: i + 1 for i, old in enumerate(order)}
    return pd.DataFrame({"gene": list(genes), "cluster": [new[x] for x in lab]})


def read_gmt(path, source):
    return {(source, l.split("\t")[0]): set(l.rstrip("\n").split("\t")[2:]) for l in open(path)}


def cluster_enrichment(clusters, hallmark_gmt, reactome_gmt, top_n=TOP_N):
    sets = {**read_gmt(hallmark_gmt, "Hallmark"), **read_gmt(reactome_gmt, "Reactome")}
    bg = set(clusters["gene"])
    sets = {k: v & bg for k, v in sets.items()}
    sets = {k: v for k, v in sets.items() if 10 <= len(v) <= 500}
    rows = []
    for c in range(1, top_n + 1):
        g = set(clusters.loc[clusters["cluster"] == c, "gene"])
        res = []
        for (src, name), s in sets.items():
            a = len(g & s)
            if a == 0:
                continue
            _, p = fisher_exact([[a, len(g) - a], [len(s) - a, len(bg) - len(g) - len(s) + a]], alternative="greater")
            res.append((c, len(g), src, name, a, len(s), a / len(g), p))
        d = pd.DataFrame(res, columns=["cluster", "cluster_size", "source", "pathway", "overlap",
                                       "set_size", "share_of_cluster", "p"])
        if len(d):
            d["fdr"] = multipletests(d["p"], method="fdr_bh")[1]
        rows.append(d)
    return pd.concat(rows, ignore_index=True).sort_values(["cluster", "fdr"])


def passing_clusters(enrich, fdr=FDR):
    """A cluster passes when at least one pathway is enriched in it at FDR below `fdr`."""
    return sorted(enrich.loc[enrich["fdr"] < fdr, "cluster"].unique())
