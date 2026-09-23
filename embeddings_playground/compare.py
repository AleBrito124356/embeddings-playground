"""Model bake-off: evaluate embedding providers (and BM25) on a retrieval set.

Every system is a :class:`Ranker` that turns (documents, queries) into one
ranked list of document ids per query. Embedding providers rank by cosine;
the built-in ``bm25`` ranker is the lexical baseline every embedding model has
to beat. Rankings are scored with recall@k, nDCG@k and MRR -- overall, per
query ``kind`` (e.g. ``lexical`` vs ``paraphrase``) and per topic.

With a few dozen queries most MRR gaps are noise, so the winner is compared to
every other system with a seeded paired bootstrap (:mod:`.stats`): the report
says "significantly better" only when the 95% interval of the difference
excludes zero, and "not distinguishable on this eval" otherwise.

Ties in a ranking (e.g. every BM25 score is 0 because the query shares no
word with any document) are broken by a per-query pseudo-random order derived
from the query id -- not by file order, which would hand a free rank-1 to
whatever document happens to come first.
"""

from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .corpus import Document, EvalQuery, load_corpus, load_eval
from .embed import PROVIDER_CHOICES, EmbeddingProvider, canonical_provider_name, get_provider
from .errors import EmbeddingsPlaygroundError, UsageError
from .lexical import BM25
from .metrics import (
    cosine_similarity_matrix,
    first_relevant_rank,
    ndcg_at_k,
    recall_at_k,
)
from .stats import BootstrapResult, paired_bootstrap

BM25_NAME = "bm25"
RANKER_CHOICES = PROVIDER_CHOICES + [BM25_NAME]
DEFAULT_RANKERS = ["nim", "ollama", "st", "hash", BM25_NAME]


# ---------------------------------------------------------------------------
# Rankers
# ---------------------------------------------------------------------------


def _tiebreak(query_id: str, n: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(query_id.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed).random(n)


def rank_by_scores(scores: Sequence[float], doc_ids: Sequence[str], query_id: str) -> List[str]:
    """Doc ids sorted by score (descending); exact ties in a seeded order."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    order = np.lexsort((_tiebreak(query_id, len(doc_ids)), -scores))
    return [doc_ids[i] for i in order]


class Ranker(ABC):
    """Anything that can rank a corpus for a list of queries."""

    name: str = "ranker"
    model: str = ""

    @abstractmethod
    def rank(self, documents: Sequence[Document], queries: Sequence[EvalQuery]) -> List[List[str]]:
        """One full ranking of document ids per query."""


class EmbeddingRanker(Ranker):
    """Cosine similarity between query and passage embeddings."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self.provider = provider
        self.name = provider.name
        self.model = provider.model

    def rank(self, documents, queries):
        doc_ids = [d.id for d in documents]
        doc_embeddings = self.provider.embed_documents([d.text for d in documents])
        query_embeddings = self.provider.embed_queries([q.text for q in queries])
        sims = cosine_similarity_matrix(query_embeddings, doc_embeddings)
        return [rank_by_scores(row, doc_ids, q.id) for row, q in zip(sims, queries)]


class BM25Ranker(Ranker):
    """The lexical baseline: Okapi BM25 over the same documents."""

    name = BM25_NAME

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.model = f"Okapi BM25 (k1={k1}, b={b})"

    def rank(self, documents, queries):
        doc_ids = [d.id for d in documents]
        bm25 = BM25.from_texts([d.text for d in documents], k1=self.k1, b=self.b)
        return [rank_by_scores(bm25.scores(q.text), doc_ids, q.id) for q in queries]


def canonical_ranker_name(name: str) -> str:
    """``bm25`` or a canonical embedding-provider name. Raises UsageError."""
    if name.strip().lower() == BM25_NAME:
        return BM25_NAME
    try:
        return canonical_provider_name(name)
    except UsageError as exc:
        raise UsageError(f"{exc} For the bake-off, '{BM25_NAME}' is also available.") from exc


def get_ranker(name: str, use_cache: bool = True) -> Ranker:
    """Build a ranker by name: ``bm25`` or any embedding provider (or alias)."""
    key = canonical_ranker_name(name)
    if key == BM25_NAME:
        return BM25Ranker()
    return EmbeddingRanker(get_provider(key, use_cache=use_cache))


def rank_documents(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    queries: Sequence[EvalQuery],
) -> List[List[str]]:
    """Return, for each query, the full list of doc ids ranked by cosine."""
    return EmbeddingRanker(provider).rank(documents, queries)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def _topic_of(query: EvalQuery, doc_by_id: Dict[str, Document]) -> str:
    """Task label for a query: the label of its first relevant document."""
    for doc_id in query.relevant:
        if doc_id in doc_by_id:
            return doc_by_id[doc_id].label or "unlabeled"
    return "other"


@dataclass
class QueryResult:
    """How one system did on one query."""

    id: str
    kind: Optional[str]
    topic: str
    first_relevant_rank: Optional[int]
    reciprocal_rank: float
    recall: Dict[int, float]
    ndcg: Dict[int, float]


@dataclass
class ProviderScore:
    """Aggregate metrics for one system across the whole eval set."""

    provider: str
    model: str
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    per_topic_mrr: Dict[str, float] = field(default_factory=dict)
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    per_kind: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_query: List[QueryResult] = field(default_factory=list)

    def values(self, metric: str) -> List[float]:
        """Per-query values of ``MRR``, ``recall@k`` or ``nDCG@k`` (query order)."""
        if metric.lower() == "mrr":
            return [q.reciprocal_rank for q in self.per_query]
        name, _, k = metric.partition("@")
        if name.lower() == "recall":
            return [q.recall[int(k)] for q in self.per_query]
        if name.lower() == "ndcg":
            return [q.ndcg[int(k)] for q in self.per_query]
        raise ValueError(f"unknown metric '{metric}'")


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def evaluate_ranker(
    ranker: Ranker,
    documents: Sequence[Document],
    queries: Sequence[EvalQuery],
    ks: Sequence[int] = (1, 3, 5),
) -> ProviderScore:
    """Score one system on the eval set: overall, per kind, per topic, per query."""
    doc_by_id = {d.id: d for d in documents}
    ranked_lists = ranker.rank(documents, queries)
    ks = list(ks)

    per_query: List[QueryResult] = []
    for query, ranked in zip(queries, ranked_lists):
        rank = first_relevant_rank(ranked, query.relevant)
        per_query.append(
            QueryResult(
                id=query.id,
                kind=query.kind,
                topic=_topic_of(query, doc_by_id),
                first_relevant_rank=rank,
                reciprocal_rank=1.0 / rank if rank else 0.0,
                recall={k: recall_at_k(ranked, query.relevant, k) for k in ks},
                ndcg={k: ndcg_at_k(ranked, query.relevant, k) for k in ks},
            )
        )

    def group_mrr(key) -> Dict[str, float]:
        groups: Dict[str, List[float]] = {}
        for q in per_query:
            groups.setdefault(key(q), []).append(q.reciprocal_rank)
        return {g: _mean(v) for g, v in groups.items()}

    per_kind: Dict[str, Dict[str, float]] = {}
    if any(q.kind for q in per_query):
        groups: Dict[str, List[QueryResult]] = {}
        for q in per_query:
            groups.setdefault(q.kind or "untagged", []).append(q)
        for kind, members in groups.items():
            stats = {"n": float(len(members)), "mrr": _mean([m.reciprocal_rank for m in members])}
            for k in ks:
                stats[f"recall@{k}"] = _mean([m.recall[k] for m in members])
            per_kind[kind] = stats

    return ProviderScore(
        provider=ranker.name,
        model=ranker.model,
        recall_at_k={k: _mean([q.recall[k] for q in per_query]) for k in ks},
        mrr=_mean([q.reciprocal_rank for q in per_query]),
        per_topic_mrr=group_mrr(lambda q: q.topic),
        ndcg_at_k={k: _mean([q.ndcg[k] for q in per_query]) for k in ks},
        per_kind=per_kind,
        per_query=per_query,
    )


def evaluate_provider(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    queries: Sequence[EvalQuery],
    ks: Sequence[int] = (1, 3, 5),
) -> ProviderScore:
    """Score one embedding provider (kept for backwards compatibility)."""
    return evaluate_ranker(EmbeddingRanker(provider), documents, queries, ks)


# ---------------------------------------------------------------------------
# Bake-off
# ---------------------------------------------------------------------------


@dataclass
class BakeoffResult:
    """The full comparison across systems."""

    ks: List[int]
    scores: List[ProviderScore]
    skipped: Dict[str, str]
    comparisons: List[BootstrapResult] = field(default_factory=list)
    n_queries: int = 0
    n_documents: int = 0
    bootstrap: int = 0
    seed: int = 0

    def ranked(self) -> List[ProviderScore]:
        """Systems sorted by MRR, best first (stable for ties)."""
        return sorted(self.scores, key=lambda s: -s.mrr)

    def overall_winner(self) -> Optional[str]:
        if not self.scores:
            return None
        return self.ranked()[0].provider

    def topic_winners(self) -> Dict[str, str]:
        """Best system per topic by MRR; exact ties are reported as ties."""
        winners: Dict[str, str] = {}
        topics = {t for s in self.scores for t in s.per_topic_mrr}
        for topic in sorted(topics):
            best = max(s.per_topic_mrr.get(topic, -1.0) for s in self.scores)
            leaders = [s.provider for s in self.scores if s.per_topic_mrr.get(topic, -1.0) == best]
            winners[topic] = leaders[0] if len(leaders) == 1 else "tie: " + ", ".join(leaders)
        return winners

    def kinds(self) -> List[str]:
        return sorted({k for s in self.scores for k in s.per_kind})

    # -- reports -------------------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        def score_dict(s: ProviderScore) -> Dict[str, object]:
            data = asdict(s)
            data["recall_at_k"] = {str(k): v for k, v in s.recall_at_k.items()}
            data["ndcg_at_k"] = {str(k): v for k, v in s.ndcg_at_k.items()}
            data["per_query"] = [
                {
                    **{key: val for key, val in asdict(q).items() if key not in ("recall", "ndcg")},
                    "recall": {str(k): v for k, v in q.recall.items()},
                    "ndcg": {str(k): v for k, v in q.ndcg.items()},
                }
                for q in s.per_query
            ]
            return data

        return {
            "config": {
                "ks": self.ks,
                "n_queries": self.n_queries,
                "n_documents": self.n_documents,
                "bootstrap_resamples": self.bootstrap,
                "seed": self.seed,
                "ranking": "by MRR; ties inside a ranking broken by a per-query seeded order",
            },
            "winner": self.overall_winner(),
            "scores": [score_dict(s) for s in self.ranked()],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "per_kind": {
                kind: {s.provider: s.per_kind[kind] for s in self.scores if kind in s.per_kind}
                for kind in self.kinds()
            },
            "topic_winners": self.topic_winners(),
            "skipped": self.skipped,
        }

    def to_markdown(self) -> str:
        ks, kmax = self.ks, max(self.ks)
        lines = [
            "# Embedding bake-off",
            "",
            f"{self.n_documents} documents, {self.n_queries} queries, k = {', '.join(map(str, ks))}. "
            f"Paired bootstrap: {self.bootstrap} resamples, seed {self.seed}.",
            "",
            "| rank | system | model | "
            + " | ".join(f"recall@{k}" for k in ks)
            + f" | nDCG@{kmax} | MRR |",
            "|---:|---|---|" + "---:|" * (len(ks) + 2),
        ]
        for i, s in enumerate(self.ranked(), start=1):
            cells = [f"{s.recall_at_k[k]:.3f}" for k in ks]
            lines.append(
                f"| {i} | {s.provider} | {s.model} | "
                + " | ".join(cells)
                + f" | {s.ndcg_at_k[kmax]:.3f} | {s.mrr:.3f} |"
            )
        if self.scores:
            lines += ["", f"**Overall winner (by MRR): {self.overall_winner()}**"]
        if self.comparisons:
            lines += [
                "",
                "## Is the winner really better?",
                "",
                "| winner vs | metric | difference | 95% CI | p | verdict |",
                "|---|---|---:|---|---:|---|",
            ]
            for c in self.comparisons:
                lines.append(
                    f"| {c.b} | {c.metric} | {c.diff:+.3f} | [{c.ci_low:+.3f}, {c.ci_high:+.3f}] "
                    f"| {c.p_value:.3f} | {c.verdict} |"
                )
        kinds = self.kinds()
        if kinds:
            lines += [
                "",
                "## MRR by query kind",
                "",
                "| kind | n | " + " | ".join(s.provider for s in self.ranked()) + " |",
                "|---|---:|" + "---:|" * len(self.scores),
            ]
            for kind in kinds:
                n = next(int(s.per_kind[kind]["n"]) for s in self.scores if kind in s.per_kind)
                row = [f"{s.per_kind.get(kind, {}).get('mrr', 0.0):.3f}" for s in self.ranked()]
                lines.append(f"| {kind} | {n} | " + " | ".join(row) + " |")
        winners = self.topic_winners()
        if winners:
            lines += [
                "",
                "## MRR by topic",
                "",
                "| topic | " + " | ".join(s.provider for s in self.ranked()) + " | winner |",
                "|---|" + "---:|" * len(self.scores) + "---|",
            ]
            for topic, winner in winners.items():
                row = [f"{s.per_topic_mrr.get(topic, 0.0):.3f}" for s in self.ranked()]
                lines.append(f"| {topic} | " + " | ".join(row) + f" | {winner} |")
        if self.skipped:
            lines += ["", "## Skipped", ""]
            lines += [f"- **{name}**: {reason}" for name, reason in self.skipped.items()]
        return "\n".join(lines) + "\n"

    def write_report(self, prefix: str) -> Tuple[str, str]:
        """Write ``PREFIX.json`` and ``PREFIX.md``. Returns both paths."""
        json_path, md_path = f"{prefix}.json", f"{prefix}.md"
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(self.to_markdown())
        return json_path, md_path


def compare_to_winner(
    scores: Sequence[ProviderScore],
    ks: Sequence[int],
    n_resamples: int = 2000,
    seed: int = 0,
) -> List[BootstrapResult]:
    """Paired bootstrap of the winner against every other system (MRR and recall@k_min)."""
    ranked = sorted(scores, key=lambda s: -s.mrr)
    if len(ranked) < 2 or n_resamples <= 0:
        return []
    winner = ranked[0]
    metrics = ["MRR", f"recall@{min(ks)}"]
    results = []
    for other in ranked[1:]:
        for metric in metrics:
            results.append(
                paired_bootstrap(
                    winner.values(metric),
                    other.values(metric),
                    n_resamples=n_resamples,
                    seed=seed,
                    metric=metric,
                    names=(winner.provider, other.provider),
                )
            )
    return results


def run_bakeoff(
    provider_names: Sequence[str],
    ks: Sequence[int] = (1, 3, 5),
    documents: Optional[Sequence[Document]] = None,
    queries: Optional[Sequence[EvalQuery]] = None,
    use_cache: bool = True,
    bootstrap: int = 2000,
    seed: int = 0,
) -> BakeoffResult:
    """Evaluate every requested system. Unavailable providers are skipped with
    the reason; unknown names raise :class:`UsageError`."""
    documents = list(documents) if documents is not None else load_corpus()
    queries = list(queries) if queries is not None else load_eval(documents=documents)
    ks = sorted(set(int(k) for k in ks))
    if not ks or ks[0] < 1:
        raise UsageError("k values must be whole numbers >= 1")
    names = list(dict.fromkeys(canonical_ranker_name(n) for n in provider_names))

    scores: List[ProviderScore] = []
    skipped: Dict[str, str] = {}
    for name in names:
        try:
            ranker = get_ranker(name, use_cache=use_cache)
            scores.append(evaluate_ranker(ranker, documents, queries, ks))
        except EmbeddingsPlaygroundError as exc:  # unavailable / no key / offline
            skipped[name] = str(exc).strip().splitlines()[0]

    return BakeoffResult(
        ks=ks,
        scores=scores,
        skipped=skipped,
        comparisons=compare_to_winner(scores, ks, n_resamples=bootstrap, seed=seed),
        n_queries=len(queries),
        n_documents=len(documents),
        bootstrap=bootstrap,
        seed=seed,
    )


def render_bakeoff(result: BakeoffResult) -> None:
    """Pretty-print a bake-off: scores, significance, per-kind and per-topic."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    console = Console()

    for name, reason in result.skipped.items():
        console.print(f"[yellow]skipped {name}:[/yellow] {escape(reason)}")

    if not result.scores:
        console.print("[red]No providers were available to evaluate.[/red]")
        return

    kmax = max(result.ks)
    table = Table(
        title=f"Retrieval bake-off  ({result.n_queries} queries, {result.n_documents} docs)",
        title_justify="left",
        header_style="bold cyan",
    )
    table.add_column("system", style="bold")
    table.add_column("model")
    for k in result.ks:
        table.add_column(f"R@{k}", justify="right")
    table.add_column(f"nDCG@{kmax}", justify="right")
    table.add_column("MRR", justify="right")

    best_mrr = max(s.mrr for s in result.scores)
    for score in result.ranked():
        mrr_cell = f"{score.mrr:.3f}"
        if score.mrr == best_mrr:
            mrr_cell = f"[green]{mrr_cell}[/green]"
        table.add_row(
            escape(score.provider),
            escape(score.model),
            *[f"{score.recall_at_k[k]:.3f}" for k in result.ks],
            f"{score.ndcg_at_k[kmax]:.3f}",
            mrr_cell,
        )
    console.print()
    console.print(table)

    winner = result.overall_winner()
    console.print(f"\n[bold]Overall winner:[/bold] [green]{escape(winner or '')}[/green] (by MRR)")

    if result.comparisons:
        stable = Table(
            title=f"Is it really better?  paired bootstrap, {result.bootstrap} resamples, "
            f"seed {result.seed}, 95% CI",
            title_justify="left",
            header_style="bold cyan",
        )
        stable.add_column(f"{winner} vs")
        stable.add_column("metric")
        stable.add_column("diff", justify="right")
        stable.add_column("95% CI", justify="right")
        stable.add_column("p", justify="right")
        stable.add_column("verdict")
        for c in result.comparisons:
            colour = "green" if c.significant else "yellow"
            stable.add_row(
                escape(c.b),
                c.metric,
                f"{c.diff:+.3f}",
                escape(f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}]"),
                f"{c.p_value:.3f}",
                f"[{colour}]{escape(c.verdict)}[/{colour}]",
            )
        console.print()
        console.print(stable)
    elif len(result.scores) == 1:
        console.print("[dim]Only one system was evaluated, so there is nothing to test against.[/dim]")

    kinds = result.kinds()
    if kinds:
        ktable = Table(title="MRR by query kind", title_justify="left", header_style="bold cyan")
        ktable.add_column("kind")
        ktable.add_column("n", justify="right")
        for score in result.ranked():
            ktable.add_column(escape(score.provider), justify="right")
        for kind in kinds:
            n = next(int(s.per_kind[kind]["n"]) for s in result.scores if kind in s.per_kind)
            row = [escape(kind), str(n)]
            row += [f"{s.per_kind.get(kind, {}).get('mrr', 0.0):.3f}" for s in result.ranked()]
            ktable.add_row(*row)
        console.print()
        console.print(ktable)

    topic_winners = result.topic_winners()
    if topic_winners:
        wtable = Table(title="MRR by topic", title_justify="left", header_style="bold cyan")
        wtable.add_column("topic")
        for score in result.ranked():
            wtable.add_column(escape(score.provider), justify="right")
        wtable.add_column("winner", style="green")
        for topic, winner_name in topic_winners.items():
            row = [escape(topic)]
            row += [f"{s.per_topic_mrr.get(topic, 0.0):.3f}" for s in result.ranked()]
            row.append(escape(winner_name))
            wtable.add_row(*row)
        console.print()
        console.print(wtable)
    console.print()
