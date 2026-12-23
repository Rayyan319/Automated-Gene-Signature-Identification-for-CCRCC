"""Export the authors' row-level results (upstream/data/PS1_rago4_phi4_ss.pkl) to CSV.

The pickle is loaded with an import allowlist (pandas, numpy, llama_index.core.schema), so it cannot
run arbitrary code. Retrieved passages are reduced to their node IDs and PubMed IDs.
The upstream repository has no licence file, so the CSV is not committed; rerun this script to make it.

Usage: venv/bin/python -I code/export_authors_rows.py
Output: runs/authors_reference/authors_PS1_rows.csv
"""
import os, pickle

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "upstream", "data", "PS1_rago4_phi4_ss.pkl")
OUT = os.path.join(BASE, "runs", "authors_reference", "authors_PS1_rows.csv")
ALLOW = ("pandas", "numpy", "llama_index.core.schema", "builtins", "datetime", "collections", "enum", "copyreg")
BLOCK = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "system"}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name in BLOCK or not any(module == a or module.startswith(a + ".") for a in ALLOW):
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


df = SafeUnpickler(open(SRC, "rb")).load()
out = df.drop(columns=["rag_noderetrived", "rag_node_score"], errors="ignore").copy()
out["n_passages"] = df.rag_noderetrived.apply(len)
out["passage_pmids"] = df.rag_noderetrived.apply(lambda ns: ";".join(str(n.node.metadata.get("pubmed_id", "")) for n in ns))
out["passage_ids"] = df.rag_noderetrived.apply(lambda ns: ";".join(n.node.node_id for n in ns))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
out.to_csv(OUT, index=False)
print(f"{len(out)} rows -> {OUT}")
