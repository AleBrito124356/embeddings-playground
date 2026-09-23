"""Model bake-off: evaluate several embedding providers on a retrieval set.

For each provider we embed the corpus once, rank every eval query against it,
and score the ranking with recall@k and MRR. Queries are grouped into tasks by
the topic of their relevant document, so we can also declare a winner per task,
not just overall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .corpus import Document, EvalQuery, load_corpus, load_eval
from .embed import EmbeddingProvider, canonical_provider_name, get_provider
from .errors import EmbeddingsPlaygroundError
from .metrics import (
    average_recall_at_k,
    cosine_similarity_matrix,
    mean_reciprocal_rank,
    rank_indices,
)


def _topic_of(query: EvalQuery, doc_by_id: Dict[str, Document]) -> str:
    """Task label for a query: the label of its first relevant document."""
    for doc_id in query.relevant:
        if doc_id in doc_by_id:
            return doc_by_id[doc_id].label or "unlabeled"
    return "other"


def rank_documents(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    queries: Sequence[EvalQuery],
) -> List[List[str]]:
    """Return, for each query, the full list of doc ids ranked by cosine."""
    doc_ids = [d.id for d in documents]
    doc_embeddings = provider.embed_documents([d.text for d in documents])
    query_embeddings = provider.embed_queries([q.text for q in queries])
    sims = cosine_similarity_matrix(query_embeddings, doc_embeddings)
    ranked: List[List[str]] = []
    for row in sims:
        order = rank_indices(row)
        ranked.append([doc_ids[i] for i in order])
    return ranked


@dataclass
class ProviderScore:
    """Aggregate metrics for one provider across the whole eval set."""

    provider: str
    model: str
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    per_topic_mrr: Dict[str, float] = field(default_factory=dict)


def evaluate_provider(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    queries: Sequence[EvalQuery],
    ks: Sequence[int] = (1, 3, 5),
) -> ProviderScore:
    """Score one provider on the eval set, overall and per topic."""
    doc_by_id = {d.id: d for d in documents}
    ranked_lists = rank_documents(provider, documents, queries)
    relevant_lists = [q.relevant for q in queries]

    recall = {k: average_recall_at_k(ranked_lists, relevant_lists, k) for k in ks}
    overall_mrr = mean_reciprocal_rank(ranked_lists, relevant_lists)

    topics: Dict[str, List[int]] = {}
    for i, query in enumerate(queries):
        topics.setdefault(_topic_of(query, doc_by_id), []).append(i)
    per_topic = {
        topic: mean_reciprocal_rank(
            [ranked_lists[i] for i in idxs], [relevant_lists[i] for i in idxs]
        )
        for topic, idxs in topics.items()
    }

    return ProviderScore(
        provider=provider.name,
        model=provider.model,
        recall_at_k=recall,
        mrr=overall_mrr,
        per_topic_mrr=per_topic,
    )


@dataclass
class BakeoffResult:
    """The full comparison across providers."""

    ks: List[int]
    scores: List[ProviderScore]
    skipped: Dict[str, str]

    def overall_winner(self) -> Optional[str]:
        if not self.scores:
            return None
        return max(self.scores, key=lambda s: s.mrr).provider

    def topic_winners(self) -> Dict[str, str]:
        winners: Dict[str, str] = {}
        topics = {t for s in self.scores for t in s.per_topic_mrr}
        for topic in sorted(topics):
            best = max(
                self.scores,
                key=lambda s: s.per_topic_mrr.get(topic, -1.0),
            )
            winners[topic] = best.provider
        return winners


def run_bakeoff(
    provider_names: Sequence[str],
    ks: Sequence[int] = (1, 3, 5),
    documents: Optional[Sequence[Document]] = None,
    queries: Optional[Sequence[EvalQuery]] = None,
    use_cache: bool = True,
) -> BakeoffResult:
    """Evaluate every requested provider and compute results. Skips failures."""
    documents = list(documents) if documents is not None else load_corpus()
    queries = list(queries) if queries is not None else load_eval(documents=documents)
    ks = list(ks)
    # Unknown names are a usage error, not something to skip silently.
    names = list(dict.fromkeys(canonical_provider_name(n) for n in provider_names))

    scores: List[ProviderScore] = []
    skipped: Dict[str, str] = {}
    for name in names:
        try:
            provider = get_provider(name, use_cache=use_cache)
            scores.append(evaluate_provider(provider, documents, queries, ks))
        except EmbeddingsPlaygroundError as exc:  # unavailable / no key / offline
            skipped[name] = str(exc).splitlines()[0]

    return BakeoffResult(ks=ks, scores=scores, skipped=skipped)


def render_bakeoff(result: BakeoffResult) -> None:
    """Pretty-print a bake-off result with a per-task winner breakdown."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    console = Console()

    for name, reason in result.skipped.items():
        console.print(f"[yellow]skipped {name}:[/yellow] {escape(reason)}")

    if not result.scores:
        console.print("[red]No providers were available to evaluate.[/red]")
        return

    table = Table(
        title="Embedding model bake-off",
        title_justify="left",
        header_style="bold cyan",
    )
    table.add_column("provider", style="bold")
    table.add_column("model")
    for k in result.ks:
        table.add_column(f"recall@{k}", justify="right")
    table.add_column("MRR", justify="right")

    best_mrr = max(s.mrr for s in result.scores)
    for score in result.scores:
        mrr_cell = f"{score.mrr:.3f}"
        if score.mrr == best_mrr:
            mrr_cell = f"[green]{mrr_cell}[/green]"
        table.add_row(
            score.provider,
            score.model,
            *[f"{score.recall_at_k[k]:.3f}" for k in result.ks],
            mrr_cell,
        )
    console.print()
    console.print(table)

    winner = result.overall_winner()
    console.print(f"\n[bold]Overall winner:[/bold] [green]{winner}[/green] (by MRR)")

    topic_winners = result.topic_winners()
    if topic_winners:
        wtable = Table(title="Winner per task", title_justify="left", header_style="bold cyan")
        wtable.add_column("task / topic")
        for score in result.scores:
            wtable.add_column(score.provider, justify="right")
        wtable.add_column("winner", style="green")
        for topic in sorted(topic_winners):
            row = [topic]
            for score in result.scores:
                row.append(f"{score.per_topic_mrr.get(topic, 0.0):.3f}")
            row.append(topic_winners[topic])
            wtable.add_row(*row)
        console.print()
        console.print(wtable)
    console.print()
