#!/usr/bin/env python3
"""Command-line interface for embeddings-playground.

Subcommands:
  search    semantic search over the corpus, with a BM25 baseline
  viz       project the corpus to 2D and write a PNG + interactive HTML
  cluster   auto-k KMeans with NIM-named clusters
  compare   bake-off across providers on the labeled retrieval set
  dedup     near-duplicate detection over a CSV text column

Run `embeddings-playground <command> --help` (or `python cli.py <command>
--help` from a checkout) for per-command options.
"""

from __future__ import annotations

import argparse
import sys

from .corpus import DEDUP_SAMPLE_PATH
from .embed import PROVIDER_CHOICES
from .errors import EmbeddingsPlaygroundError


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embeddings-playground",
        description="Compare, visualize and stress-test text embeddings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # search -----------------------------------------------------------------
    p_search = sub.add_parser("search", help="semantic search + BM25 baseline")
    p_search.add_argument("query", help="the search query")
    p_search.add_argument("--provider", default="nim", choices=PROVIDER_CHOICES)
    p_search.add_argument("-k", "--k", type=int, default=5, help="results to show")
    p_search.add_argument("--no-bm25", action="store_true", help="skip the lexical baseline")
    p_search.add_argument("--no-cache", action="store_true", help="ignore the on-disk cache")

    # viz --------------------------------------------------------------------
    p_viz = sub.add_parser("viz", help="project the corpus to a 2D map")
    p_viz.add_argument("--provider", default="nim", choices=PROVIDER_CHOICES)
    p_viz.add_argument("--out", default="results/corpus_map", help="output path prefix")
    p_viz.add_argument("--method", default="umap", choices=["umap", "pca"])
    p_viz.add_argument("--color-by", default="label", choices=["label", "cluster"])
    p_viz.add_argument("--no-cache", action="store_true")

    # cluster ----------------------------------------------------------------
    p_cluster = sub.add_parser("cluster", help="auto-k clustering with named clusters")
    p_cluster.add_argument("--provider", default="nim", choices=PROVIDER_CHOICES)
    p_cluster.add_argument("-k", "--k", type=int, default=None, help="fix k (default: auto)")
    p_cluster.add_argument("--no-nim", action="store_true", help="skip NIM auto-labeling")
    p_cluster.add_argument("--no-cache", action="store_true")

    # compare ----------------------------------------------------------------
    p_compare = sub.add_parser("compare", help="bake-off across embedding providers")
    p_compare.add_argument(
        "--providers",
        default="nim,ollama,st",
        help="comma-separated provider list (unavailable ones are skipped)",
    )
    p_compare.add_argument("--k", default="1,3,5", help="comma-separated k values for recall@k")
    p_compare.add_argument("--no-cache", action="store_true")

    # dedup ------------------------------------------------------------------
    p_dedup = sub.add_parser("dedup", help="near-duplicate detection over a CSV column")
    p_dedup.add_argument(
        "--input", default=DEDUP_SAMPLE_PATH, help="input CSV path (default: bundled sample)"
    )
    p_dedup.add_argument("--output", default="results/dedup_annotated.csv", help="output CSV path")
    p_dedup.add_argument("--column", default="text", help="text column to compare")
    p_dedup.add_argument("--provider", default="nim", choices=PROVIDER_CHOICES)
    p_dedup.add_argument("--threshold", type=float, default=0.9, help="cosine threshold")
    p_dedup.add_argument("--no-cache", action="store_true")

    return parser


def _parse_int_list(text: str) -> list:
    return [int(x) for x in text.split(",") if x.strip()]


def main(argv=None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    use_cache = not getattr(args, "no_cache", False)

    try:
        if args.command == "search":
            from .search import run_search

            run_search(
                args.query,
                provider_name=args.provider,
                k=args.k,
                with_bm25=not args.no_bm25,
                use_cache=use_cache,
            )
        elif args.command == "viz":
            from .visualize import visualize_corpus

            visualize_corpus(
                provider_name=args.provider,
                out_prefix=args.out,
                method=args.method,
                color_by=args.color_by,
                use_cache=use_cache,
            )
        elif args.command == "cluster":
            from .cluster import run_cluster

            run_cluster(
                provider_name=args.provider,
                k=args.k,
                use_nim=not args.no_nim,
                use_cache=use_cache,
            )
        elif args.command == "compare":
            from .compare import render_bakeoff, run_bakeoff

            providers = [p.strip() for p in args.providers.split(",") if p.strip()]
            result = run_bakeoff(providers, ks=_parse_int_list(args.k), use_cache=use_cache)
            render_bakeoff(result)
        elif args.command == "dedup":
            from .dedup import dedup_csv

            dedup_csv(
                input_path=args.input,
                output_path=args.output,
                text_column=args.column,
                provider_name=args.provider,
                threshold=args.threshold,
                use_cache=use_cache,
            )
    except EmbeddingsPlaygroundError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
