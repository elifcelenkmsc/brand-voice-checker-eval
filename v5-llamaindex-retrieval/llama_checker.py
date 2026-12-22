"""Version 5: the version 3 checker with LlamaIndex doing the retrieval.

Only the retriever changes. LlamaIndex builds a vector index over the same 23 guideline
chunks and answers queries by embedding similarity, instead of the keyword (BM25)
retriever in version 3. Everything else is reused from version 3: the test set, the review
rules, the tools, the scoring and the way the model returns its verdict. The model calls
still go through the Anthropic API directly; LlamaIndex is used for indexing and retrieval.
"""
from __future__ import annotations

import sys
from pathlib import Path

V3 = Path(__file__).resolve().parent.parent / "v3-rag-tool-use"
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from bvc.checker import Checker  # noqa: E402  (version 3)
from bvc.retriever import Chunk  # noqa: E402
from bvc.tools import make_tools  # noqa: E402

from llama_index.core import VectorStoreIndex  # noqa: E402
from llama_index.core.schema import TextNode  # noqa: E402

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to embed a search query with this prefix; chunks get none.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_embed_model(dry_run: bool = False):
    """A small local embedding model (no API key, no cost). Dry runs use a fake one."""
    if dry_run:
        from llama_index.core.embeddings import MockEmbedding
        return MockEmbedding(embed_dim=64)
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(model_name=EMBED_MODEL, query_instruction=QUERY_PREFIX)


class LlamaIndexRetriever:
    """Same interface as version 3's Retriever: .chunks, .search(query, k), .get(id)."""

    def __init__(self, chunks: list[Chunk], embed_model):
        self.chunks = chunks
        by_id = {c.id: c for c in chunks}
        self._by_id = by_id
        nodes = [TextNode(id_=c.id, text=f"{c.title}\n{c.text}") for c in chunks]
        self.index = VectorStoreIndex(nodes, embed_model=embed_model)
        # Ask for every chunk, then cut to k, so one retriever serves any k.
        self._retriever = self.index.as_retriever(similarity_top_k=len(chunks))

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        hits = self._retriever.retrieve(query)
        return [(self._by_id[h.node.node_id], float(h.score or 0.0)) for h in hits[:k]]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)


class LlamaIndexChecker(Checker):
    """The version 3 checker with its retriever swapped for the LlamaIndex one."""

    def __init__(self, client, guidelines_path, embed_model, k: int = 4):
        super().__init__(client, guidelines_path, k=k)
        self.retriever = LlamaIndexRetriever(self.chunks, embed_model)
        self.schemas, self.dispatch = make_tools(self.retriever)
        self.submit_schema = next(s for s in self.schemas if s["name"] == "submit_review")
