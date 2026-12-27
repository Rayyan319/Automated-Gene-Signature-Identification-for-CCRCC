"""Groundedness check (IAN style): every cited quote must be found in the passage it cites.
Pure code. Catches invented items, not wrong meaning, which is why the independent audit stays."""
import re


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def grounded_share(evidence, passages):
    by_id = {p["pmcid"]: norm(p["text"]) for p in passages}
    if not evidence:
        return None
    ok = sum(1 for c in evidence if c.pmcid in by_id and norm(c.quote) in by_id[c.pmcid])
    return ok / len(evidence)
