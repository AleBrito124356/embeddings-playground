"""KMeans clustering with automatic k, then a human-readable name per cluster.

The number of clusters is chosen by maximizing the silhouette score (or fixed
with ``k``). Each cluster is then named by one of three labelers:

* ``keywords`` -- class-based TF-IDF (c-TF-IDF): the words that are frequent
  inside a cluster and rare in the others, e.g. ``sleep / brain / memories``.
  Works offline on unlabeled data; this is the default without a NIM key.
* ``nim`` -- a NIM chat model reads the most central members and names the
  cluster. Names are cached in ``.cache/labels.json``. If NIM is unavailable
  the run falls back to keywords *and says so*.
* ``majority`` -- the most common value of the corpus's own ``label`` column
  (needs labeled data; it names clusters with ground truth, it does not
  discover anything).

When the documents carry ground-truth labels, the clustering is also scored
against them (purity, adjusted Rand index, NMI), so labels measure the
clustering instead of propping it up.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .corpus import Document, has_labels, load_corpus
from .embed import EmbeddingProvider, get_provider
from .errors import EmbeddingsPlaygroundError, UsageError
from .lexical import content_words
from .metrics import l2_normalize

LABELERS = ("nim", "keywords", "majority")


# ---------------------------------------------------------------------------
# Choosing k and clustering
# ---------------------------------------------------------------------------


def _distinct_rows(embeddings: np.ndarray) -> int:
    return int(np.unique(np.round(embeddings, 12), axis=0).shape[0])


def choose_k(
    embeddings: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    seed: int = 42,
) -> Tuple[int, Dict[int, float]]:
    """Pick the number of clusters that maximizes the (cosine) silhouette score."""
    embeddings = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    n = len(embeddings)
    # More clusters than distinct points only produces empty/duplicate clusters.
    k_max = min(k_max, n - 1, _distinct_rows(embeddings) if n else 0)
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
        ordered = member_idx[np.argsort(dists, kind="stable")]
        result[cluster_id] = [texts[i] for i in ordered[:top_n]]
    return result


# ---------------------------------------------------------------------------
# Labelers
# ---------------------------------------------------------------------------


def ctfidf_keywords(
    texts_by_cluster: Dict[int, Sequence[str]], top_n: int = 3
) -> Dict[int, List[str]]:
    """Class-based TF-IDF keywords per cluster.

    Each cluster is treated as one big document. A word's weight in cluster
    ``c`` is ``tf(w, c) * log(1 + A / f(w))`` where ``tf`` is the share of the
    cluster's words that are ``w``, ``f(w)`` is how often ``w`` occurs across
    all clusters and ``A`` the average number of words per cluster (the
    BERTopic formulation). Words are counted once per document, so one long
    document cannot dominate its cluster, and stopwords are ignored. Ties go
    to the word found in more documents, then alphabetical order.
    """
    counts: Dict[int, Counter] = {}
    for cid, texts in texts_by_cluster.items():
        bag: Counter = Counter()
        for text in texts:
            bag.update({w for w in content_words(text) if not w.isdigit()})
        counts[cid] = bag
    totals = {cid: sum(bag.values()) for cid, bag in counts.items()}
    if not counts or not any(totals.values()):
        return {cid: [] for cid in texts_by_cluster}
    avg_words = sum(totals.values()) / len(counts)
    global_freq: Counter = Counter()
    for bag in counts.values():
        global_freq.update(bag)

    keywords: Dict[int, List[str]] = {}
    for cid, bag in counts.items():
        total = totals[cid] or 1
        scored = [
            (bag[w] / total * math.log(1.0 + avg_words / global_freq[w]), bag[w], w) for w in bag
        ]
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        keywords[cid] = [w for _, _, w in scored[:top_n]]
    return keywords


def _clean_llm_label(text: str) -> str:
    """First non-empty line of a model reply, without quotes or trailing dots."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[0].strip(" \t\"'`*.:")


def label_cluster_with_nim(
    members: Sequence[str], model: Optional[str] = None, client=None, cache=None
) -> str:
    """Ask NIM for a short label describing a cluster from its member texts.

    Returns "Unnamed Cluster" when the model replies with nothing usable.
    Raises an EmbeddingsPlaygroundError subclass if NIM cannot be used.
    """
    from .llm import chat_model, nim_chat

    model = model or chat_model()
    members = list(members)
    if cache is not None:
        hit = cache.get(model, members)
        if hit:
            return hit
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
    label = _clean_llm_label(nim_chat(messages, model=model, max_tokens=16, client=client))
    label = label or "Unnamed Cluster"
    if cache is not None and label != "Unnamed Cluster":
        cache.put(model, members, label)
    return label


def _majority(indices: Sequence[int], documents: Sequence[Document]) -> Tuple[str, int]:
    counts = Counter(documents[i].label for i in indices if documents[i].label)
    if not counts:
        return "unlabeled", 0
    label, count = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return label, count


def _majority_label(indices: Sequence[int], documents: Sequence[Document]) -> str:
    return _majority(indices, documents)[0]


# ---------------------------------------------------------------------------
# Agreement with ground truth
# ---------------------------------------------------------------------------


def purity_score(truth: Sequence[str], predicted: Sequence[int]) -> float:
    """Share of documents whose cluster's majority label equals their own label."""
    if not truth:
        return 0.0
    by_cluster: Dict[int, Counter] = {}
    for t, p in zip(truth, predicted):
        by_cluster.setdefault(int(p), Counter())[t] += 1
    return sum(c.most_common(1)[0][1] for c in by_cluster.values()) / len(truth)


def agreement_scores(truth: Sequence[str], predicted: Sequence[int]) -> Dict[str, float]:
    """Purity, adjusted Rand index and normalized mutual information."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    return {
        "purity": purity_score(truth, predicted),
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass
class ClusterInfo:
    """A single cluster in the final report."""

    id: int
    size: int
    label: str
    members: List[str] = field(default_factory=list)
    doc_ids: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    majority_label: Optional[str] = None
    majority_share: Optional[float] = None


@dataclass
class ClusterResult:
    """Everything cluster_corpus produced, ready to render or inspect."""

    k: int
    silhouette: Optional[float]
    labels: np.ndarray
    clusters: List[ClusterInfo]
    labeler: str = "keywords"
    notes: List[str] = field(default_factory=list)
    auto_k: bool = False
    k_scores: Dict[int, float] = field(default_factory=dict)
    agreement: Optional[Dict[str, float]] = None


def _resolve_labeler(labeler: Optional[str], use_nim: bool, labeled: bool) -> Tuple[str, List[str]]:
    notes: List[str] = []
    if labeler is None or labeler == "auto":
        if not use_nim:
            return ("majority" if labeled else "keywords"), notes
        from .llm import nim_available

        if nim_available():
            return "nim", notes
        notes.append("NVIDIA_API_KEY is not set, so clusters are named by keywords (c-TF-IDF).")
        return "keywords", notes
    if labeler not in LABELERS:
        raise UsageError(f"Unknown labeler '{labeler}'. Choose one of: {', '.join(LABELERS)}.")
    if labeler == "majority" and not labeled:
        raise UsageError(
            "The majority labeler needs a label on every document; this corpus has none "
            "(or some are missing). Use --labeler keywords."
        )
    return labeler, notes


def cluster_corpus(
    provider: EmbeddingProvider,
    documents: Sequence[Document],
    k: Optional[int] = None,
    use_nim: bool = True,
    top_n: int = 5,
    seed: int = 42,
    labeler: Optional[str] = None,
    nim_client=None,
    label_cache=None,
) -> ClusterResult:
    """Full pipeline: embed, choose k, cluster, name each cluster, score it.

    ``labeler`` is ``nim``, ``keywords``, ``majority`` or ``None``/``"auto"``
    (NIM when a key is set, else keywords; ``use_nim=False`` keeps the old
    meaning of ``--no-nim``: majority labels when every document has one).
    """
    documents = list(documents)
    n = len(documents)
    if n < 3:
        raise UsageError(f"Clustering needs at least 3 documents; got {n}.")
    if k is not None and not 2 <= k <= n - 1:
        raise UsageError(f"-k {k} is out of range: {n} documents allow 2 to {n - 1} clusters.")

    labeled = has_labels(documents)
    chosen, notes = _resolve_labeler(labeler, use_nim, labeled)

    texts = [d.text for d in documents]
    embeddings = provider.embed_documents(texts)
    normalized = l2_normalize(embeddings)

    auto_k = k is None
    k_scores: Dict[int, float] = {}
    if auto_k:
        k, k_scores = choose_k(embeddings, seed=seed)
        if k_scores and k == max(k_scores) and len(k_scores) > 1:
            notes.append(
                f"auto-k stopped at the top of its search range (k={k}): the silhouette was "
                "still rising, which usually means this model sees no clear cluster "
                "structure here. Treat the grouping as weak, or fix k with -k."
            )
    distinct = _distinct_rows(normalized)
    if k > distinct:
        raise UsageError(
            f"-k {k} is larger than the number of distinct embeddings ({distinct}); "
            "several documents are identical to the model."
        )

    labels, centroids = kmeans_cluster(embeddings, k, seed=seed)
    silhouette: Optional[float] = None
    if len(set(labels.tolist())) >= 2 and len(set(labels.tolist())) < n:
        silhouette = float(silhouette_score(normalized, labels, metric="cosine"))
    reps = representative_members(embeddings, labels, centroids, texts, top_n=top_n)

    members_by_cluster: Dict[int, List[int]] = {
        cid: [int(i) for i in np.where(labels == cid)[0]] for cid in sorted(reps)
    }
    keywords = ctfidf_keywords(
        {cid: [texts[i] for i in idx] for cid, idx in members_by_cluster.items()}
    )

    names: Dict[int, str] = {}
    if chosen == "nim":
        from .llm import LabelCache

        cache = label_cache if label_cache is not None else LabelCache()
        try:
            for cid in sorted(reps):
                names[cid] = label_cluster_with_nim(reps[cid], client=nim_client, cache=cache)
        except EmbeddingsPlaygroundError as exc:
            reason = str(exc).strip().splitlines()[0]
            notes.append(f"NIM naming failed ({reason}); fell back to keywords (c-TF-IDF).")
            chosen, names = "keywords", {}
        finally:
            cache.flush()

    clusters: List[ClusterInfo] = []
    for cid in sorted(reps):
        idx = members_by_cluster[cid]
        majority, count = _majority(idx, documents) if labeled else (None, 0)
        if chosen == "nim":
            name = names[cid]
        elif chosen == "majority":
            name = majority or "unlabeled"
        else:
            name = " / ".join(keywords[cid]) or f"cluster {cid}"
        clusters.append(
            ClusterInfo(
                id=cid,
                size=len(idx),
                label=name,
                members=reps[cid],
                doc_ids=[documents[i].id for i in idx],
                keywords=keywords[cid],
                majority_label=majority,
                majority_share=(count / len(idx)) if labeled and idx else None,
            )
        )

    agreement = (
        agreement_scores([d.label for d in documents], labels.tolist()) if labeled else None
    )
    return ClusterResult(
        k=k,
        silhouette=silhouette,
        labels=labels,
        clusters=clusters,
        labeler=chosen,
        notes=notes,
        auto_k=auto_k,
        k_scores=k_scores,
        agreement=agreement,
    )


_LABELER_DESCRIPTION = {
    "nim": "NIM chat model",
    "keywords": "keywords (c-TF-IDF)",
    "majority": "majority of the corpus's own label column",
}


def write_assignments(result: ClusterResult, documents: Sequence[Document], path: str) -> str:
    """Write one row per document: id, cluster, cluster name, label, text."""
    import csv
    import os

    names = {c.id: c.label for c in result.clusters}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "cluster", "cluster_name", "label", "text"])
        for doc, cid in zip(documents, result.labels.tolist()):
            writer.writerow([doc.id, cid, names[cid], doc.label or "", doc.text])
    return path


def run_cluster(
    provider_name: str = "nim",
    k: Optional[int] = None,
    use_nim: bool = True,
    documents: Optional[Sequence[Document]] = None,
    use_cache: bool = True,
    labeler: Optional[str] = None,
    output: Optional[str] = None,
    seed: int = 42,
) -> ClusterResult:
    """CLI entry point: cluster the corpus and print a report."""
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    result = cluster_corpus(provider, documents, k=k, use_nim=use_nim, labeler=labeler, seed=seed)

    sil = f"{result.silhouette:.3f}" if result.silhouette is not None else "n/a"
    how = "auto-k by silhouette" if result.auto_k else "fixed k"
    console.print(
        f"\n[bold]Clustered {len(documents)} docs into k={result.k}[/bold] "
        f"[dim]({how}; silhouette {sil}; provider {provider.name})[/dim]"
    )
    console.print(f"[dim]cluster names: {_LABELER_DESCRIPTION[result.labeler]}[/dim]")
    for note in result.notes:
        console.print(f"[yellow]note:[/yellow] {escape(note)}")
    console.print()

    labeled = result.agreement is not None
    table = Table(header_style="bold cyan")
    table.add_column("cluster", justify="right", width=7)
    table.add_column("size", justify="right", width=4)
    table.add_column("name", style="green")
    if labeled:
        table.add_column("true label (share)")
    table.add_column("most central document")
    for info in result.clusters:
        row = [str(info.id), str(info.size), escape(info.label)]
        if labeled:
            row.append(f"{escape(info.majority_label or '-')} ({info.majority_share:.0%})")
        row.append(escape(info.members[0] if info.members else ""))
        table.add_row(*row)
    console.print(table)
    if result.agreement is not None:
        a = result.agreement
        console.print(
            f"\n[bold]Agreement with the label column:[/bold] purity {a['purity']:.3f}, "
            f"adjusted Rand {a['ari']:.3f}, NMI {a['nmi']:.3f} "
            "[dim](1.0 = the clusters reproduce the labels exactly; ARI ~0 = chance)[/dim]"
        )
    if output:
        write_assignments(result, documents, output)
        console.print(f"\nAssignments written to [green]{escape(output)}[/green]")
    console.print()
    return result
