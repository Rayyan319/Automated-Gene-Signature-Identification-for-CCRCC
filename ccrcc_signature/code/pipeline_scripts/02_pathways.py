"""Step 2: pathway over-representation on the paired DEG genes (development split).

Inputs : deg_dev_paired.csv, gencode probemap, Hallmark GMT, Reactome GMT
Outputs: deg_with_symbols.csv, pathway_ora.csv
Run    : python3 -I 02_pathways.py <deg.csv> <probemap> <hallmark.gmt> <reactome.gmt> <outdir>
Method : Fisher exact test (one-sided) per gene set, Benjamini-Hochberg FDR per group.
         Background = all genes tested in the DEG. Gene sets are cut to the background.
         Reactome sets are kept at 10 to 500 genes after the cut.
"""
import sys, pandas as pd, numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

deg_p, map_p, hm_p, re_p, out = sys.argv[1:6]

deg = pd.read_csv(deg_p, index_col=0)
mp = pd.read_csv(map_p, sep="\t").set_index("id")["gene"]
deg["symbol"] = deg.index.map(mp)
deg = deg.dropna(subset=["symbol"]).sort_values("padj")
deg = deg.drop_duplicates("symbol")               # one row per symbol, best padj kept
deg.to_csv(f"{out}/deg_with_symbols.csv")

def read_gmt(path, source):
    sets = {}
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        sets[(source, p[0])] = set(p[2:])
    return sets

sets = {**read_gmt(hm_p, "Hallmark"), **read_gmt(re_p, "Reactome")}
bg = set(deg["symbol"])
sets = {k: v & bg for k, v in sets.items()}
sets = {k: v for k, v in sets.items()
        if (k[0] == "Hallmark" and len(v) >= 10) or (k[0] == "Reactome" and 10 <= len(v) <= 500)}

groups = {
    "all_significant": deg[deg["significant"]]["symbol"],
    "up_in_tumour":    deg[deg["significant"] & (deg["log2FoldChange"] > 0)]["symbol"],
    "down_in_tumour":  deg[deg["significant"] & (deg["log2FoldChange"] < 0)]["symbol"],
}
rows = []
for gname, g in groups.items():
    g = set(g); n_bg = len(bg); n_g = len(g)
    res = []
    for (src, name), s in sets.items():
        a = len(g & s); b = n_g - a; c = len(s) - a; d = n_bg - n_g - c
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        res.append((gname, src, name, a, len(s), n_g, a / len(s), odds, p,
                    ";".join(sorted(g & s)) if a <= 30 else ""))
    df = pd.DataFrame(res, columns=["group", "source", "pathway", "overlap", "set_size",
                                    "group_size", "fraction_of_set", "odds_ratio", "p", "genes"])
    df["fdr"] = multipletests(df["p"], method="fdr_bh")[1]
    rows.append(df)
ora = pd.concat(rows).sort_values(["group", "fdr", "p"])
ora.to_csv(f"{out}/pathway_ora.csv", index=False)
for gname in groups:
    t = ora[(ora.group == gname) & (ora.fdr < 0.05)]
    print(gname, "genes:", len(set(groups[gname])), "| pathways FDR<0.05:", len(t),
          "(Hallmark", int((t.source == "Hallmark").sum()), ")")
