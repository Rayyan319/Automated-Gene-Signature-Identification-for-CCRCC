"""Retrieval tool: similarity search, then keep only passages that name the gene."""
import re
from .index import _store


class Retriever:
    def __init__(self, persist_dir):
        self.vs = _store(persist_dir)

    def search(self, gene, query, k, fetch):
        docs = self.vs.similarity_search(f"{gene} {query}", k=fetch)
        pat = re.compile(rf"\b{re.escape(gene)}\b")
        return [{"pmcid": d.metadata["pmcid"], "text": d.page_content}
                for d in docs if pat.search(d.page_content)][:k]
