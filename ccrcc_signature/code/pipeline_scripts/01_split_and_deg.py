"""Step 1: patient split (70/30) and paired tumour-vs-normal DEG on the development split.

Inputs : Xena TCGA-KIRC STAR counts (log2(count+1)), GDC clinical.tsv (vital status)
Outputs: split.csv, deg_dev_paired.csv  (written next to this script)
Run    : python3 -I 01_split_and_deg.py <counts.tsv.gz> <clinical.tsv> <outdir>
"""
import sys, gzip, csv, numpy as np, pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

counts_path, clin_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, DEV_FRAC = 42, 0.70
FDR_CUT, LFC_CUT = 0.05, 1.0          # starting cutoffs, frozen before the run

# ---- load counts and convert log2(count+1) back to raw counts ----
m = pd.read_csv(counts_path, sep="\t", index_col=0, compression="gzip")
counts = np.rint(np.power(2.0, m) - 1).clip(lower=0).astype(int)

# ---- sample table: 01 = primary tumour, 11 = solid tissue normal (05 excluded) ----
s = pd.DataFrame({"sample": counts.columns})
s["patient"] = s["sample"].str[:12]
s["code"] = s["sample"].str[13:15]
s = s[s["code"].isin(["01", "11"])].copy()
s["condition"] = np.where(s["code"] == "01", "tumour", "normal")

# ---- patient table with vital status from GDC clinical ----
c = pd.read_csv(clin_path, sep="\t", dtype=str)
vital = (c.drop_duplicates("cases.submitter_id")
           .set_index("cases.submitter_id")["demographic.vital_status"])
p = pd.DataFrame({"patient": sorted(s["patient"].unique())})
p["vital"] = p["patient"].map(vital).fillna("Unknown")
p["paired"] = p["patient"].isin(s.loc[s["condition"] == "normal", "patient"])

# ---- 70/30 split by patient, stratified by paired status and vital status ----
rng = np.random.default_rng(SEED)
p["set"] = "test"
for _, g in p.groupby(["paired", "vital"]):
    idx = rng.permutation(g.index.to_numpy())
    p.loc[idx[: int(round(DEV_FRAC * len(idx)))], "set"] = "development"
p.to_csv(f"{out}/split.csv", index=False)
print(p.groupby(["set", "paired"]).size())

# ---- paired DEG on development patients that have both samples ----
dev_pairs = p[(p["set"] == "development") & p["paired"]]["patient"]
d = s[s["patient"].isin(dev_pairs)].copy()
cm = counts[d["sample"]].T                      # samples x genes
meta = d.set_index("sample")[["patient", "condition"]]
keep = (cm >= 10).sum(axis=0) >= 10             # expressed: >=10 counts in >=10 samples
cm = cm.loc[:, keep]
print("pairs:", len(dev_pairs), "samples:", len(d), "genes tested:", cm.shape[1])

dds = DeseqDataSet(counts=cm, metadata=meta, design="~ patient + condition", quiet=True)
dds.deseq2()
st = DeseqStats(dds, contrast=["condition", "tumour", "normal"], quiet=True)
st.summary()
res = st.results_df.dropna(subset=["padj"]).sort_values("padj")
res["significant"] = (res["padj"] < FDR_CUT) & (res["log2FoldChange"].abs() >= LFC_CUT)
res.to_csv(f"{out}/deg_dev_paired.csv")
print("significant:", int(res["significant"].sum()),
      "up:", int((res["significant"] & (res["log2FoldChange"] > 0)).sum()),
      "down:", int((res["significant"] & (res["log2FoldChange"] < 0)).sum()))
