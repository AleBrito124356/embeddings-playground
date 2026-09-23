"""Near-duplicate detection over a text column at a cosine threshold.

Rows whose embeddings are more similar than the threshold are grouped into
connected components, so a chain of paraphrases lands in one group. The
result is the input table plus a few annotation columns, written back to CSV.

Scales to large inputs: vectors are L2-normalised once, then compared in row
blocks (``block_size`` rows against all rows per matrix product). Only pairs
at or above the threshold are kept, so memory is O(n * block_size + pairs)
instead of the O(n^2) full similarity matrix, and there is no Python loop over
pairs. Each row's nearest neighbour comes from a per-block argmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .embed import EmbeddingProvider, get_provider
from .errors import DataError, UsageError
from .metrics import l2_normalize

#: Upper bound on the similarity block held in memory (float64 cells), ~128 MB.
_BLOCK_CELLS = 16_000_000


def auto_block_size(n: int, cap: int = 1024) -> int:
    """Rows per block so one ``block x n`` float64 slab stays around 128 MB."""
    if n <= 0:
        return 1
    return int(max(1, min(cap, _BLOCK_CELLS // n)))


@dataclass
class _SearchResult:
    pair_i: np.ndarray
    pair_j: np.ndarray
    pair_sim: np.ndarray
    nearest: np.ndarray
    nearest_sim: np.ndarray


def _blocked_search(
    embeddings: np.ndarray, threshold: float, block_size: Optional[int] = None
) -> _SearchResult:
    """Pairs (i < j) with cosine >= threshold, plus every row's nearest neighbour."""
    x = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    n = x.shape[0]
    block = int(block_size) if block_size else auto_block_size(n)
    if block < 1:
        raise UsageError("block_size must be >= 1")

    nearest = np.full(n, -1, dtype=np.int64)
    nearest_sim = np.full(n, np.nan, dtype=np.float64)
    parts_i: List[np.ndarray] = []
    parts_j: List[np.ndarray] = []
    parts_s: List[np.ndarray] = []

    for start in range(0, n, block):
        stop = min(start + block, n)
        sims = x[start:stop] @ x.T  # (b, n)
        local = np.arange(stop - start)
        sims[local, start + local] = -np.inf  # a row is not its own neighbour
        if n > 1:
            best = np.argmax(sims, axis=1)
            nearest[start:stop] = best
            nearest_sim[start:stop] = sims[local, best]
        # Pairs: only columns j > i, i.e. the upper triangle of this slab.
        upper = sims[:, start:]
        rows, cols = np.nonzero(upper >= threshold)
        cols = cols + start
        rows = rows + start
        keep = cols > rows
        if keep.any():
            parts_i.append(rows[keep])
            parts_j.append(cols[keep])
            parts_s.append(sims[rows[keep] - start, cols[keep]])

    def cat(parts, dtype):
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)

    return _SearchResult(
        pair_i=cat(parts_i, np.int64),
        pair_j=cat(parts_j, np.int64),
        pair_sim=cat(parts_s, np.float64),
        nearest=nearest,
        nearest_sim=nearest_sim,
    )


def pairwise_duplicate_pairs(
    embeddings: np.ndarray, threshold: float, block_size: Optional[int] = None
) -> List[Tuple[int, int, float]]:
    """All (i, j, similarity) pairs with i < j and cosine >= threshold, sorted."""
    found = _blocked_search(embeddings, threshold, block_size)
    return [
        (int(i), int(j), float(s)) for i, j, s in zip(found.pair_i, found.pair_j, found.pair_sim)
    ]


def group_duplicates(n: int, pairs: Sequence[Tuple[int, int, float]]) -> List[int]:
    """Union-find grouping. Returns a contiguous group id per element 0..n-1.

    Group ids are numbered in order of each group's smallest member.
    """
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


def _components(n: int, pair_i: np.ndarray, pair_j: np.ndarray) -> np.ndarray:
    """Connected components of the duplicate graph, numbered like
    :func:`group_duplicates` (by each component's smallest member)."""
    if n == 0:
        return np.empty(0, dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(pair_i.size, dtype=np.int8), (pair_i, pair_j)), shape=(n, n))
    _, raw = connected_components(graph, directed=False)
    _, first_seen = np.unique(raw, return_index=True)
    order = np.argsort(first_seen)  # component ids by smallest member
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size)
    return remap[raw].astype(np.int64)


@dataclass
class DuplicateReport:
    """Per-row duplicate annotations, aligned to the input order.

    ``nearest_index`` is -1 and ``nearest_similarity`` NaN when a row has no
    other row to compare with.
    """

    group_id: List[int]
    is_near_duplicate: List[bool]
    nearest_index: List[int]
    nearest_similarity: List[float]


def find_near_duplicates(
    embeddings: np.ndarray, threshold: float, block_size: Optional[int] = None
) -> DuplicateReport:
    """Group rows by near-duplication and compute each row's nearest neighbour."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    n = embeddings.shape[0]
    if n == 0:
        return DuplicateReport([], [], [], [])

    found = _blocked_search(embeddings, threshold, block_size)
    groups = _components(n, found.pair_i, found.pair_j)
    sizes = np.bincount(groups)
    is_dup = sizes[groups] > 1
    return DuplicateReport(
        group_id=groups.tolist(),
        is_near_duplicate=[bool(v) for v in is_dup],
        nearest_index=found.nearest.tolist(),
        nearest_similarity=found.nearest_sim.tolist(),
    )


def dedup_dataframe(
    df,
    text_column: str,
    provider: EmbeddingProvider,
    threshold: float = 0.9,
    block_size: Optional[int] = None,
):
    """Return a copy of ``df`` with duplicate-annotation columns added.

    Rows whose text is empty are not embedded; they get ``dup_group`` -1,
    ``nearest_row`` -1 and an empty ``nearest_similarity``.
    """
    if text_column not in df.columns:
        raise DataError(f"Column '{text_column}' not found. Available: {list(df.columns)}")
    texts = df[text_column].fillna("").astype(str).str.strip().tolist()
    keep = [i for i, t in enumerate(texts) if t]

    n = len(texts)
    group_id = [-1] * n
    is_dup = [False] * n
    nearest_row = [-1] * n
    nearest_sim = [float("nan")] * n
    if keep:
        embeddings = provider.embed_documents([texts[i] for i in keep])
        report = find_near_duplicates(embeddings, threshold, block_size=block_size)
        for local, row in enumerate(keep):
            group_id[row] = report.group_id[local]
            is_dup[row] = report.is_near_duplicate[local]
            j = report.nearest_index[local]
            nearest_row[row] = keep[j] if j >= 0 else -1
            nearest_sim[row] = report.nearest_similarity[local]

    out = df.copy()
    out["dup_group"] = group_id
    out["is_near_duplicate"] = is_dup
    out["nearest_row"] = nearest_row
    out["nearest_similarity"] = [round(s, 4) if s == s else float("nan") for s in nearest_sim]
    out.attrs["skipped_empty"] = n - len(keep)
    return out


def dedup_csv(
    input_path: str,
    output_path: str,
    text_column: str = "text",
    provider_name: str = "nim",
    threshold: float = 0.9,
    use_cache: bool = True,
    block_size: Optional[int] = None,
):
    """CLI entry point: read a CSV, annotate near-duplicates, write a new CSV."""
    import os

    import pandas as pd
    from rich.console import Console
    from rich.markup import escape

    console = Console()
    if not os.path.isfile(input_path):
        raise DataError(f"File not found: {input_path}")
    try:
        df = pd.read_csv(input_path)
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataError(f"{input_path}: could not read CSV ({exc}).") from exc
    if df.empty:
        raise DataError(f"{input_path}: no rows to deduplicate.")
    if text_column not in df.columns:
        raise DataError(
            f"{input_path}: column '{text_column}' not found. Available: {list(df.columns)}. "
            "Pick one with --column."
        )
    provider = get_provider(provider_name, use_cache=use_cache)
    annotated = dedup_dataframe(df, text_column, provider, threshold=threshold, block_size=block_size)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    annotated.to_csv(output_path, index=False)

    n_dup = int(annotated["is_near_duplicate"].sum())
    n_groups = annotated.loc[annotated["is_near_duplicate"], "dup_group"].nunique()
    console.print(
        f"\n[bold]{n_dup}[/bold] of {len(annotated)} rows are near-duplicates "
        f"in [bold]{n_groups}[/bold] group(s) at cosine >= {threshold:.2f} "
        f"[dim](provider {provider.name})[/dim]"
    )
    skipped = annotated.attrs.get("skipped_empty", 0)
    if skipped:
        console.print(f"[yellow]note:[/yellow] {skipped} row(s) with empty text were not compared.")
    _print_duplicate_groups(console, annotated, text_column)
    console.print(f"\nAnnotated CSV written to [green]{escape(output_path)}[/green]\n")
    return annotated


def _print_duplicate_groups(console, df, text_column: str, max_rows: int = 40) -> None:
    from rich.markup import escape
    from rich.table import Table

    dup = df[df["is_near_duplicate"]]
    if dup.empty:
        console.print("[dim]No near-duplicates found.[/dim]")
        return
    table = Table(header_style="bold cyan")
    table.add_column("group", justify="right", width=6)
    table.add_column("row", justify="right", width=5)
    table.add_column("sim", justify="right", width=7)
    table.add_column("text")
    shown = 0
    for group_id, chunk in dup.groupby("dup_group"):
        for row_index, row in chunk.iterrows():
            if shown >= max_rows:
                break
            table.add_row(
                str(int(group_id)),
                str(row_index),
                f"{row['nearest_similarity']:.3f}",
                escape(str(row[text_column])),
            )
            shown += 1
    console.print(table)
    if len(dup) > shown:
        console.print(f"[dim]... {len(dup) - shown} more duplicate rows in the CSV.[/dim]")
