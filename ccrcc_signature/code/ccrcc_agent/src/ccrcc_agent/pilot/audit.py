"""Independent audit sheet. The reviewer never sees which arm produced a case."""
import hashlib, json, random
import pandas as pd
from pathlib import Path


def build_audit(out, cfg):
    out = Path(out)
    panels = {a: pd.read_csv(out / f"panel_{a}.csv") for a in ("A1", "A2", "A3")}
    union = set().union(*[set(p.loc[p["in_panel"], "gene"]) for p in panels.values()])
    band = set(panels["A1"]["gene"])
    skipped = sorted(band - union)
    random.Random(cfg.SEED).shuffle(skipped)
    genes = union | set(skipped[: cfg.AUDIT_SKIPPED_SAMPLE])
    cases, key = {}, []
    for arm in panels:
        for r in map(json.loads, open(out / f"rows_{arm}.jsonl")):
            if r["gene"] not in genes:
                continue
            ev = (r["raw"] or {}).get("evidence", [])
            cid = hashlib.sha1(json.dumps([r["gene"], r["criterion"], r["score"], r["status"],
                              sorted(p["pmcid"] for p in r["passages"]), ev], sort_keys=True).encode()).hexdigest()[:10]
            key.append({"case_id": cid, "arm": arm, "gene": r["gene"]})
            cases.setdefault(cid, {"case_id": cid, "gene": r["gene"], "criterion": r["criterion"],
                "score": r["score"], "status": r["status"], "claim": (r["raw"] or {}).get("reasoning", ""),
                "quotes": " | ".join(f"[{e['pmcid']}] {e['quote']}" for e in ev),
                "passages": " || ".join(f"[{p['pmcid']}] {p['text']}" for p in r["passages"]),
                "auditor_verdict": "", "auditor_note": ""})
    sheet = pd.DataFrame(cases.values()).sample(frac=1, random_state=cfg.SEED)
    sheet.to_csv(out / "audit_sheet_blind.csv", index=False)
    pd.DataFrame(key).to_csv(out / "audit_key_DO_NOT_OPEN.csv", index=False)
    return len(sheet)
