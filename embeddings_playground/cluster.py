"""KMeans clustering with automatic k, then a human-readable label per cluster.

The number of clusters is chosen by maximizing the silhouette score. Each
cluster is then named by handing its most representative members to a NIM chat
model; if no API key is set we fall back to the majority ground-truth label so
the report is still useful offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .corpus import Document, load_corpus
from .embed import EmbeddingProvider, get_provider
from .metrics import l2_normalize


def choose_k(
    embeddings: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    seed: int = 42,
) -> Tuple[int, Dict[int, float]]:
    """Pick the number of clusters that maximizes the silhouette score."""
    embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    n = len(embeddings)
    k_max = min(k_max, n - 1)
    if k_max < k_min:
        return max(1, min(k_min, n)), {}

    scores: Dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        scores[k] = float(silhouette_score(embeddings, labels, metric="cosine"))
    if not scores:
        return k_min, scores
    best_k = max(scores, key=scores.get)
    return best_k, scores


def kmeans_cluster(
    embeddings: np.ndarray, k: int, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster embeddings into k groups. Returns (labels, centroids)."""
    embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = model.fit_predict(embeddings)
    return labels, model.cluster_centers_


def representative_members(
    embeddings: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    texts: Sequence[str],
    top_n: int = 5,
) -> Dict[int, List[str]]:
    """For each cluster, the texts whose embeddings are closest to the centroid."""
    embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    result: Dict[int, List[str]] = {}
    for cluster_id in sorted(set(int(x) for x in labels)):
        member_idx = np.where(labels == cluster_id)[0]
        centroid = centroids[cluster_id]
        dists = np.linalg.norm(embeddings[member_idx] - centroid, axis=1)
        ordered = member_idx[np.argsort(dists)]
        result[cluster_id] = [texts[i] for i in ordered[:top_n]]
    return result


def label_cluster_with_nim(members: Sequence[str], model: Optional[str] = None) -> str:
    """Ask NIM for a short label describing a cluster from its member texts."""
    from .llm import nim_chat

    joined = "\n".join(f"- {m}" for m in members)
    messages = [
        {
            "role": "system",
            "content": (
                "You name clusters of documents. Reply with a short topic label of "
                "two to four words, in title case. Reply with only the label, no "
                "punctuation, no quotes, no explanation."
            ),
        },
        {"role": "user", "content": f"Documents in this cluster:\n{joined}\n\nLabel:"},
    ]
    label = nim_chat(messages, model=model, max_tokens=16)
    return label.splitlines()[0].strip().strip('"').strip(".") or "Unnamed Cluster"


def _majority_label(indices: Sequence[int], documents: Sequence[Document]) -> str:
    counts: Dict[str, int] = {}
    for i in indices:
        label = documents[i].label
        if label:
            counts[label] = counts.get(label, 0) + 1
    return max(counts, key=counts.get) if counts else "unlabeled"


@dataclass
class ClusterInfo:
    """A single cluster in the final report."""

    id: int
    size: int
    label: str
    members: List[str] = field(default_factory=list)
    doc_ids: List[str] = field(default_factory=list)


@dataclass
class ClusterResult:
    """Everything cluster_corpus produced, ready to render or inspect."""

    k: int
    silhouette: Optional[float]
    labels: np.ndarray
    clusters: List[ClusterInfo]


def cluster_corpus(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    k: Optional[int] = None,
    use_nim: bool = True,
    top_n: int = 5,
    seed: int = 42,
) -> ClusterResult:
    """Full pipeline: embed, choose k, cluster, and label each cluster."""
    documents = list(documents)
    texts = [d.text for d in documents]
    embeddings = provider.embed_documents(texts)

    silhouette: Optional[float] = None
    if k is None:
        k, scores = choose_k(embeddings)
        silhouette = scores.get(k)

    labels, centroids = kmeans_cluster(embeddings, k, seed=seed)
    reps = representative_members(embeddings, labels, centroids, texts, top_n=top_n)

    clusters: List[ClusterInfo] = []
    for cluster_id in sorted(reps):
        member_idx = [int(i) for i in np.where(labels == cluster_id)[0]]
        if use_nim:
            try:
                name = label_cluster_with_nim(reps[cluster_id])
            except Exception:
                name = _majority_label(member_idx, documents)
        else:
            name = _majority_label(member_idx, documents)
        clusters.append(
            ClusterInfo(
                id=cluster_id,
                size=len(member_idx),
                label=name,
                members=reps[cluster_id],
                doc_ids=[documents[i].id for i in member_idx],
            )
        )

    return ClusterResult(k=k, silhouette=silhouette, labels=labels, clusters=clusters)


def run_cluster(
    provider_name: str = "nim",
    k: Optional[int] = None,
    use_nim: bool = True,
    documents: Optional[Sequence[Document]] = None,
    use_cache: bool = True,
) -> ClusterResult:
    """CLI entry point: cluster the corpus and print a report."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    result = cluster_corpus(provider, documents, k=k, use_nim=use_nim)

    sil = f"{result.silhouette:.3f}" if result.silhouette is not None else "n/a"
    console.print(
        f"\n[bold]Clustered {len(documents)} docs into k={result.k}[/bold] "
        f"[dim](silhouette {sil}, provider {provider.name})[/dim]\n"
    )
    table = Table(header_style="bold cyan")
    table.add_column("cluster", justify="right", width=7)
    table.add_column("size", justify="right", width=4)
    table.add_column("auto-label", style="green", width=22)
    table.add_column("representative document")
    for info in result.clusters:
        table.add_row(
            str(info.id),
            str(info.size),
            info.label,
            info.members[0] if info.members else "",
        )
    console.print(table)
    console.print()
    return result
