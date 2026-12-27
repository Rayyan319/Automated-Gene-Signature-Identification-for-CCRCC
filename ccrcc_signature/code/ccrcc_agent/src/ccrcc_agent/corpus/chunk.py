"""Europe PMC / PMC full-text XML (JATS) to text chunks. Pure code, no model."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def _text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def chunk_xml(path, max_chars=1200):
    """Returns a list of {pmcid, section, text}. Paragraphs are merged up to max_chars."""
    root = ET.parse(path).getroot()
    pmcid = None
    for a in root.iter("article-id"):
        if a.get("pub-id-type") in ("pmcid", "pmc"):
            v = (a.text or "").strip()
            pmcid = v if v.startswith("PMC") else f"PMC{v}"
    pmcid = pmcid or Path(path).stem
    out = []
    for body in root.iter("body"):
        for sec in body.iter("sec"):
            title = _text(sec.find("title")) if sec.find("title") is not None else ""
            buf = ""
            for p in sec.findall("p"):
                t = _text(p)
                if not t:
                    continue
                if buf and len(buf) + len(t) > max_chars:
                    out.append({"pmcid": pmcid, "section": title, "text": buf}); buf = ""
                buf = f"{buf} {t}".strip()
            if buf:
                out.append({"pmcid": pmcid, "section": title, "text": buf})
    return out
