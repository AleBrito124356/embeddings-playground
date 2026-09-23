"""Near-duplicate detection over a text column at a cosine threshold.

Rows whose embeddings are more similar than the threshold are grouped with a
union-find pass, so a chain of paraphrases lands in one group. The result is the
input table plus a few annotation columns, written back to CSV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .embed import EmbeddingProvider, get_provider
from .metrics import cosine_similarity_matrix


def pairwise_duplicate_pairs(
    embeddings: np.ndarray, threshold: float
) -> List[Tuple[int, int, float]]:
    """All (i, j, similarity) pairs with i < j and cosine >= threshold."""
    sims = cosine_similarity_matrix(embeddings, embeddings)
    n = sims.shape[0]
    pairs: List[Tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sims[i, j])
            if sim >= threshold:
                pairs.append((i, j, sim))
    return pairs


def group_duplicates(n: int, pairs: Sequence[Tuple[int, int, float]]) -> List[int]:
    """Union-find grouping. Returns a contiguous group id per element 0..n-1."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, j, _ in pairs:
        union(i, j)

    roots: dict = {}
    labels = [0] * n
    next_id = 0
    for i in range(n):
        root = find(i)
        if root not in roots:
            roots[root] = next_id
            next_id += 1
        labels[i] = roots[root]
    return labels


@dataclass
class DuplicateReport:
    """Per-row duplicate annotations, aligned to the input order."""

    group_id: List[int]
    is_near_duplicate: List[bool]
    nearest_index: List[int]
    nearest_similarity: List[float]


def find_near_duplicates(embeddings: np.ndarray, threshold: float) -> DuplicateReport:
    """Group rows by near-duplication and compute each row's nearest neighbor."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    n = embeddings.shape[0]
    if n == 0:
        return DuplicateReport([], [], [], [])

    sims = cosine_similarity_matrix(embeddings, embeddings)
    np.fill_diagonal(sims, -np.inf)

    pairs = [
        (i, j, float(sims[i, j]))
        for i in range(n)
        for j in range(i + 1, n)
        if sims[i, j] >= threshold
    ]
    group_id = group_duplicates(n, pairs)

    group_sizes: dict = {}
    for g in group_id:
        group_sizes[g] = group_sizes.get(g, 0) + 1

    nearest_index: List[int] = []
    nearest_similarity: List[float] = []
    for i in range(n):
        j = int(np.argmax(sims[i]))
        nearest_index.append(j)
        nearest_similarity.append(float(sims[i, j]))

    is_dup = [group_sizes[g] > 1 for g in group_id]
    return DuplicateReport(group_id, is_dup, nearest_index, nearest_similarity)


def dedup_dataframe(
    df,
    text_column: str,
    provider: EmbeddingProvider,
    threshold: float = 0.9,
):
    """Return a copy of ``df`` with duplicate-annotation columns added."""
    if text_column not in df.columns:
        raise KeyError(
            f"Column '{text_column}' not found. Available: {list(df.columns)}"
        )
    texts = df[text_column].astype(str).tolist()
    embeddings = provider.embed_documents(texts)
    report = find_near_duplicates(embeddings, threshold)

    out = df.copy()
    out["dup_group"] = report.group_id
    out["is_near_duplicate"] = report.is_near_duplicate
    out["nearest_row"] = report.nearest_index
    out["nearest_similarity"] = [round(s, 4) for s in report.nearest_similarity]
    return out


def dedup_csv(
    input_path: str,
    output_path: str,
    text_column: str = "text",
    provider_name: str = "nim",
    threshold: float = 0.9,
    use_cache: bool = True,
) -> None:
    """CLI entry point: read a CSV, annotate near-duplicates, write a new CSV."""
    import os

    import pandas as pd
    from rich.console import Console

    console = Console()
    df = pd.read_csv(input_path)
    provider = get_provider(provider_name, use_cache=use_cache)
    annotated = dedup_dataframe(df, text_column, provider, threshold=threshold)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    annotated.to_csv(output_path, index=False)

    n_dup = int(annotated["is_near_duplicate"].sum())
    n_groups = annotated.loc[annotated["is_near_duplicate"], "dup_group"].nunique()
    console.print(
        f"\n[bold]{n_dup}[/bold] of {len(annotated)} rows are near-duplicates "
        f"in [bold]{n_groups}[/bold] group(s) at cosine >= {threshold:.2f} "
        f"[dim](provider {provider.name})[/dim]"
    )
    _print_duplicate_groups(console, annotated, text_column)
    console.print(f"\nAnnotated CSV written to [green]{output_path}[/green]\n")


def _print_duplicate_groups(console, df, text_column: str) -> None:
    from rich.table import Table

    dup = df[df["is_near_duplicate"]]
    if dup.empty:
        console.print("[dim]No near-duplicates found.[/dim]")
        return
    table = Table(header_style="bold cyan")
    table.add_column("group", justify="right", width=6)
    table.add_column("sim", justify="right", width=7)
    table.add_column("text")
    for group_id, chunk in dup.groupby("dup_group"):
        for _, row in chunk.iterrows():
            table.add_row(
                str(int(group_id)),
                f"{row['nearest_similarity']:.3f}",
                str(row[text_column]),
            )
    console.print(table)
