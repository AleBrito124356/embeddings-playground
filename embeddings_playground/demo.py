"""``embeddings-playground demo``: the whole tour, offline, in one command.

Runs search, cluster, compare, viz and dedup on the bundled data with the
deterministic ``hash`` provider, so it needs no API key, no local model server
and no download, and writes every artifact under one folder. The numbers are
the ones a lexical/subword baseline earns -- the point of the demo is to show
every pipeline working end to end and to leave a baseline to beat.
"""

from __future__ import annotations

import os
from typing import Dict

# One query that shares words with its answer (space-03) and one that shares
# none with its answer (prog-04): lexical methods only solve the first.
DEMO_QUERIES = (
    "the biggest volcano in the solar system",
    "how do I stop my code from breaking",
)
# Cosine scales are model-specific. Hashed n-gram vectors of two different
# sentences rarely exceed ~0.5, so 0.25 is the "shares a lot of wording" line
# for this provider (semantic models typically need ~0.8-0.9).
DEMO_DEDUP_THRESHOLD = 0.25


def run_demo(out_dir: str = "results/demo", method: str = "pca") -> Dict[str, str]:
    """Run every pipeline with the hash provider. Returns the written paths."""
    from rich.console import Console

    from .cluster import run_cluster
    from .compare import render_bakeoff, run_bakeoff
    from .corpus import DEDUP_SAMPLE_PATH
    from .dedup import dedup_csv
    from .search import run_search
    from .visualize import visualize_corpus

    console = Console()
    out_dir = os.path.normpath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    def section(title: str) -> None:
        console.rule(f"[bold]{title}[/bold]")

    console.print(
        "\n[bold]embeddings-playground demo[/bold] -- provider [green]hash[/green] "
        "(offline, deterministic, lexical/subword baseline; no key, no download)\n"
    )

    section("1/5  search: embeddings vs BM25")
    for query in DEMO_QUERIES:
        run_search(query, provider_name="hash", k=3)
    console.print(
        "[dim]The second query shares no content word with its answer (prog-04, unit "
        "tests): hashed n-grams and BM25 both miss it. Closing that gap is what a "
        "semantic model (nim / ollama / st) is for.[/dim]"
    )
    console.print()

    section("2/5  cluster: auto-k KMeans, keyword names, scored against the labels")
    clusters_csv = os.path.join(out_dir, "clusters.csv")
    run_cluster(provider_name="hash", labeler="keywords", output=clusters_csv)
    paths["clusters_csv"] = clusters_csv

    section("3/5  compare: retrieval bake-off on the bundled eval set")
    result = run_bakeoff(["hash", "bm25"])
    render_bakeoff(result)
    paths["bakeoff_json"], paths["bakeoff_md"] = result.write_report(
        os.path.join(out_dir, "bakeoff")
    )

    section("4/5  viz: 2D map")
    png, html = visualize_corpus(
        provider_name="hash", out_prefix=os.path.join(out_dir, "corpus_map"), method=method
    )
    paths["map_png"], paths["map_html"] = png, html

    section("5/5  dedup: near-duplicate rows")
    dedup_out = os.path.join(out_dir, "dedup_annotated.csv")
    dedup_csv(
        input_path=DEDUP_SAMPLE_PATH,
        output_path=dedup_out,
        provider_name="hash",
        threshold=DEMO_DEDUP_THRESHOLD,
    )
    paths["dedup_csv"] = dedup_out

    console.print(f"[bold]Done.[/bold] Artifacts in [green]{out_dir}[/green]:")
    for key, path in paths.items():
        console.print(f"  {key:<12} {path}")
    console.print(
        "\nNext: add a real embedding model and rerun the bake-off, e.g.\n"
        "  embeddings-playground compare --providers nim,ollama,st,hash,bm25\n"
    )
    return paths
