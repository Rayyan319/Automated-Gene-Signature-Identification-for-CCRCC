"""Per-arm report: supported inclusions, coverage, overlap, calls, tokens, time, cost."""
import json
import pandas as pd
from pathlib import Path
from ..config import CRITERIA


def arm_report(out):
    out = Path(out)
    led = pd.DataFrame(map(json.loads, open(out / "ledger.jsonl")))
    base_cost = led[led["arm"] == "base"][["in", "out", "sec", "usd_est"]].sum()
    panels, rep = {}, []
    for a in ("A1", "A2", "A3"):
        p = pd.read_csv(out / f"panel_{a}.csv"); panels[a] = p
        inc = p[p["in_panel"]]
        l = led[led["arm"] == a]
        rep.append({"arm": a, "panel_size": len(inc),
                    "supported_inclusions": int((inc["grounded"] >= 4).sum()),
                    "coverage_grounded_criteria": round(inc["grounded"].sum() / (len(inc) * len(CRITERIA)), 3),
                    "genes_dropped_no_evidence": int((~p["has_evidence"]).sum()),
                    "recall_calls": len(l), "recall_tokens": int(l["in"].sum() + l["out"].sum()),
                    "recall_seconds": round(float(l["sec"].sum()), 1), "recall_usd": round(float(l["usd_est"].sum()), 4)})
    r = pd.DataFrame(rep)
    sets = {a: set(p.loc[p["in_panel"], "gene"]) for a, p in panels.items()}
    ov = {f"{a}_vs_{b}": len(sets[a] & sets[b]) for a, b in (("A1", "A2"), ("A1", "A3"), ("A2", "A3"))}
    r.to_csv(out / "report_arms.csv", index=False)
    json.dump({"shared_first_pass": {k: float(v) for k, v in base_cost.items()}, "panel_overlap": ov},
              open(out / "report_shared.json", "w"), indent=2)
    return r, ov
