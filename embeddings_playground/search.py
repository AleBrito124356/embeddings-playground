"""Semantic search over the corpus, with a lexical BM25 baseline for contrast.

The point of running both side by side: BM25 rewards exact word overlap, while
embeddings reward meaning. Queries that share no vocabulary with the answer are
where embeddings pull ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from rich.markup import escape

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
) -> Tuple[List[SearchHit], List[SearchHit]]:
    """CLI entry point: run semantic (and optionally BM25) search and print it.

    Returns ``(semantic_hits, bm25_hits)`` so callers and tests can inspect the
    exact rows that were printed.
    """
    from rich.console import Console
    from rich.table import Table

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    console.print()
    console.print(
        f"[bold]Query:[/bold] {escape(query)}   "
        f"[dim](provider: {provider.name} / {escape(provider.model)}, "
        f"{len(documents)} docs)[/dim]"
    )
    console.print()

    semantic = SemanticSearch(provider, documents)
    semantic_hits = semantic.search(query, k)
    _render_hits(console, Table, "Semantic search  (cosine)", semantic_hits)

    lexical_hits: List[SearchHit] = []
    if with_bm25:
        lexical = LexicalSearch(documents)
        # A BM25 score of 0 means "shares no token with the query" -- listing
        # those rows as results would be noise dressed up as a ranking.
        lexical_hits = [h for h in lexical.search(query, k) if h.score > 0]
        if lexical_hits:
            _render_hits(console, Table, "Lexical baseline  (BM25)", lexical_hits)
        else:
            console.print("[bold]Lexical baseline  (BM25)[/bold]")
            console.print("  [yellow]no document shares a single word with the query[/yellow]")
            console.print()
    return semantic_hits, lexical_hits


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
            escape(hit.document.label or "-"),
            escape(hit.document.id),
            escape(hit.document.text),
        )
    console.print(table)
    console.print()
