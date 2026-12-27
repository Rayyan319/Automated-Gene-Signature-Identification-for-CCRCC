"""Build and open the Chroma index of the frozen corpus."""
import os, re
from pathlib import Path
from .chunk import chunk_xml

EMBED = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


def _store(persist_dir):
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    return Chroma(persist_directory=str(persist_dir), collection_name="ccrcc",
                  embedding_function=HuggingFaceEmbeddings(model_name=EMBED))


def build_index(xml_dir, persist_dir, genes=None, batch=500):
    """genes: if given, only chunks that mention one of these gene symbols are indexed.
    The corpus itself stays the same frozen set; this only keeps the index small."""
    pat = re.compile(r"\b(" + "|".join(map(re.escape, genes)) + r")\b") if genes else None
    vs, texts, metas, n = _store(persist_dir), [], [], 0
    for f in sorted(Path(xml_dir).glob("*.xml")):
        try:
            chunks = chunk_xml(f)
        except Exception:
            continue
        for c in chunks:
            if pat and not pat.search(c["text"]):
                continue
            texts.append(c["text"]); metas.append({"pmcid": c["pmcid"], "section": c["section"]})
            if len(texts) >= batch:
                vs.add_texts(texts, metas); n += len(texts); texts, metas = [], []
    if texts:
        vs.add_texts(texts, metas); n += len(texts)
    return n
