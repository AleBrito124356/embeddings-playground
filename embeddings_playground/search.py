"""Semantic search over the corpus, with a lexical BM25 baseline for contrast.

The point of running both side by side: BM25 rewards exact word overlap, while
embeddings reward meaning. Queries that share no vocabulary with the answer are
where embeddings pull ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .corpus import Document, load_corpus
from .embed import EmbeddingProvider, get_provider
from .lexical import BM25
from .metrics import cosine_similarity_matrix, top_k


@dataclass
class SearchHit:
    """One ranked result."""

    rank: int
    document: Document
    score: float


class SemanticSearch:
    """Embed the corpus once, then answer queries by cosine similarity."""

    def __init__(self, provider: EmbeddingProvider, documents: Sequence[Document]) -> None:
        self.provider = provider
        self.documents = list(documents)
        self.doc_embeddings = provider.embed_documents([d.text for d in self.documents])

    def search(self, query: str, k: int = 5) -> List[SearchHit]:
        query_vec = self.provider.embed_queries([query])
        sims = cosine_similarity_matrix(query_vec, self.doc_embeddings)[0]
        idx, scores = top_k(sims, k)
        return [
            SearchHit(rank=rank, document=self.documents[i], score=float(score))
            for rank, (i, score) in enumerate(zip(idx, scores), start=1)
        ]


class LexicalSearch:
    """BM25 keyword search over the same corpus."""

    def __init__(self, documents: Sequence[Document]) -> None:
        self.documents = list(documents)
        self.bm25 = BM25.from_texts([d.text for d in self.documents])

    def search(self, query: str, k: int = 5) -> List[SearchHit]:
        ranked = self.bm25.rank(query, k=k)
        return [
            SearchHit(rank=rank, document=self.documents[i], score=float(score))
            for rank, (i, score) in enumerate(ranked, start=1)
        ]


def run_search(
    query: str,
    provider_name: str = "nim",
    k: int = 5,
    with_bm25: bool = True,
    documents: Optional[Sequence[Document]] = None,
    use_cache: bool = True,
) -> None:
    """CLI entry point: run semantic (and optionally BM25) search and print it."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    console.print(
        f"\n[bold]Query:[/bold] {query}   "
        f"[dim](provider: {provider.name} / {provider.model})[/dim]\n"
    )

    semantic = SemanticSearch(provider, documents)
    _render_hits(console, Table, f"Semantic search  (cosine)", semantic.search(query, k))

    if with_bm25:
        lexical = LexicalSearch(documents)
        _render_hits(console, Table, "Lexical baseline  (BM25)", lexical.search(query, k))


def _render_hits(console, table_cls, title: str, hits: List[SearchHit]) -> None:
    table = table_cls(title=title, title_justify="left", header_style="bold cyan")
    table.add_column("#", justify="right", width=3)
    table.add_column("score", justify="right", width=8)
    table.add_column("label", width=12)
    table.add_column("id", width=10)
    table.add_column("text")
    for hit in hits:
        table.add_row(
            str(hit.rank),
            f"{hit.score:.3f}",
            hit.document.label,
            hit.document.id,
            hit.document.text,
        )
    console.print(table)
    console.print()
