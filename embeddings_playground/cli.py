"""Command-line interface for embeddings-playground.

Subcommands:
  search    semantic search over a corpus, with a BM25 baseline
  viz       project a corpus to 2D and write a PNG + interactive HTML
  cluster   auto-k KMeans with named clusters
  compare   bake-off across providers on a labeled retrieval set
  dedup     near-duplicate detection over a CSV text column
  demo      run all of the above offline (hash provider) into results/demo/

Every command works on the bundled data by default and on your own file with
--corpus (and --eval for compare). Run `embeddings-playground <command> --help`
(or `python cli.py <command> --help` from a checkout) for per-command options.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from .corpus import CORPUS_PATH, DEDUP_SAMPLE_PATH, Document, load_documents
from .embed import PROVIDER_CHOICES, canonical_provider_name
from .errors import EmbeddingsPlaygroundError, UsageError


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# argparse value types: bad input fails at parse time with a clear message
# ---------------------------------------------------------------------------


def _provider_arg(value: str) -> str:
    try:
        return canonical_provider_name(value)
    except UsageError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a whole number, got '{value}'") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _k_list(value: str) -> List[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected comma-separated whole numbers, e.g. 1,3,5")
    ks = []
    for part in parts:
        try:
            k = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"'{part}' is not a whole number (expected e.g. 1,3,5)"
            ) from exc
        if k < 1:
            raise argparse.ArgumentTypeError(f"k values must be >= 1, got {k}")
        ks.append(k)
    return sorted(set(ks))


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a whole number, got '{value}'") from exc
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {number}")
    return number


def _unit_interval(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got '{value}'") from exc
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {number}")
    return number


def _default_provider() -> str:
    return os.getenv("EMBEDDINGS_PROVIDER") or "nim"


def _add_provider(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        type=_provider_arg,
        default=_default_provider(),
        metavar="{" + ",".join(PROVIDER_CHOICES) + "}",
        help="embedding provider (default: $EMBEDDINGS_PROVIDER or nim). "
        "'hash' runs offline with zero setup.",
    )
    parser.add_argument("--no-cache", action="store_true", help="ignore the on-disk cache")


def _add_corpus_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("your own data")
    group.add_argument(
        "--corpus",
        default=None,
        help="documents file: .json, .jsonl, .csv or .tsv (default: bundled 40-doc corpus)",
    )
    group.add_argument("--text-column", default="text", help="text field (default: text)")
    group.add_argument(
        "--id-column", default=None, help="id field (default: 'id' if present, else generated)"
    )
    group.add_argument(
        "--label-column",
        default=None,
        help="optional label field (default: 'label' if present; labels are optional)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embeddings-playground",
        description="Compare, visualize and stress-test text embeddings.",
        epilog="Zero-setup tour: embeddings-playground demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # search -----------------------------------------------------------------
    p_search = sub.add_parser("search", help="semantic search + BM25 baseline")
    p_search.add_argument("query", help="the search query")
    _add_provider(p_search)
    p_search.add_argument("-k", "--k", type=_positive_int, default=5, help="results to show")
    p_search.add_argument("--no-bm25", action="store_true", help="skip the lexical baseline")
    _add_corpus_args(p_search)

    # viz --------------------------------------------------------------------
    p_viz = sub.add_parser("viz", help="project the corpus to a 2D map")
    _add_provider(p_viz)
    p_viz.add_argument("--out", default="results/corpus_map", help="output path prefix")
    p_viz.add_argument("--method", default="umap", choices=["umap", "pca"])
    p_viz.add_argument(
        "--color-by",
        default="label",
        choices=["label", "cluster"],
        help="unlabeled corpora are colored by cluster automatically",
    )
    _add_corpus_args(p_viz)

    # cluster ----------------------------------------------------------------
    p_cluster = sub.add_parser("cluster", help="auto-k clustering with named clusters")
    _add_provider(p_cluster)
    p_cluster.add_argument(
        "-k", "--k", type=_positive_int, default=None, help="fix k (default: auto)"
    )
    p_cluster.add_argument(
        "--labeler",
        default="auto",
        choices=["auto", "nim", "keywords", "majority"],
        help="how clusters are named: nim (LLM), keywords (c-TF-IDF, offline) or majority "
        "(the corpus's own label column). auto = nim if NVIDIA_API_KEY is set, else keywords",
    )
    p_cluster.add_argument(
        "--no-nim",
        action="store_true",
        help="never call NIM: majority labels on labeled data, keywords otherwise",
    )
    p_cluster.add_argument("--seed", type=int, default=42, help="KMeans seed (default: 42)")
    p_cluster.add_argument(
        "--output", default=None, help="also write per-document assignments to this CSV"
    )
    _add_corpus_args(p_cluster)

    # compare ----------------------------------------------------------------
    p_compare = sub.add_parser("compare", help="bake-off across embedding providers")
    p_compare.add_argument(
        "--providers",
        default="nim,ollama,st,hash,bm25",
        help="comma-separated systems: nim, ollama, st, hash and the bm25 baseline "
        "(unavailable providers are skipped with the reason)",
    )
    p_compare.add_argument(
        "--k", type=_k_list, default=[1, 3, 5], help="comma-separated k values for recall@k"
    )
    p_compare.add_argument("--no-cache", action="store_true")
    _add_corpus_args(p_compare)
    p_compare.add_argument(
        "--eval",
        default=None,
        help="eval queries file: .json, .jsonl or .csv with text + relevant ids "
        "(';'-separated in CSV). Required with --corpus.",
    )
    p_compare.add_argument(
        "--bootstrap",
        type=_non_negative_int,
        default=2000,
        help="paired-bootstrap resamples for the winner-vs-others CIs (0 disables)",
    )
    p_compare.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    p_compare.add_argument(
        "--report",
        default=None,
        metavar="PREFIX",
        help="also write PREFIX.json (every number, per query) and PREFIX.md",
    )

    # dedup ------------------------------------------------------------------
    p_dedup = sub.add_parser("dedup", help="near-duplicate detection over a CSV column")
    p_dedup.add_argument(
        "--input", default=DEDUP_SAMPLE_PATH, help="input CSV path (default: bundled sample)"
    )
    p_dedup.add_argument("--output", default="results/dedup_annotated.csv", help="output CSV path")
    p_dedup.add_argument("--column", default="text", help="text column to compare")
    _add_provider(p_dedup)
    p_dedup.add_argument(
        "--threshold", type=_unit_interval, default=0.9, help="cosine threshold in (0, 1]"
    )
    p_dedup.add_argument(
        "--block-size",
        type=_positive_int,
        default=None,
        help="rows compared per matrix block (default: auto, ~128 MB per block)",
    )

    # demo -------------------------------------------------------------------
    p_demo = sub.add_parser(
        "demo", help="offline tour: search, cluster, compare, viz and dedup with --provider hash"
    )
    p_demo.add_argument("--out", default="results/demo", help="output folder")
    p_demo.add_argument(
        "--method",
        default="pca",
        choices=["umap", "pca"],
        help="2D projection for the map (pca is instant; umap JIT-compiles on first use)",
    )

    return parser


def _load_docs(args: argparse.Namespace) -> Optional[List[Document]]:
    """Documents for commands that accept --corpus (None -> the bundled corpus)."""
    custom = (
        args.corpus is not None
        or args.text_column != "text"
        or args.id_column is not None
        or args.label_column is not None
    )
    if not custom:
        return None
    return load_documents(
        args.corpus or CORPUS_PATH,
        text_column=args.text_column,
        id_column=args.id_column,
        label_column=args.label_column,
    )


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
                documents=_load_docs(args),
                use_cache=use_cache,
            )
        elif args.command == "viz":
            from .visualize import visualize_corpus

            visualize_corpus(
                provider_name=args.provider,
                out_prefix=args.out,
                method=args.method,
                color_by=args.color_by,
                documents=_load_docs(args),
                use_cache=use_cache,
            )
        elif args.command == "cluster":
            from .cluster import run_cluster

            labeler = None if args.labeler == "auto" else args.labeler
            if args.no_nim and labeler == "nim":
                raise UsageError("--no-nim contradicts --labeler nim; drop one of them.")
            run_cluster(
                provider_name=args.provider,
                k=args.k,
                use_nim=not args.no_nim,
                documents=_load_docs(args),
                use_cache=use_cache,
                labeler=labeler,
                output=args.output,
                seed=args.seed,
            )
        elif args.command == "compare":
            from .compare import render_bakeoff, run_bakeoff
            from .corpus import load_corpus, load_eval

            providers = [p.strip() for p in args.providers.split(",") if p.strip()]
            documents = _load_docs(args)
            if documents is not None and not args.eval:
                raise UsageError(
                    "--corpus needs a matching --eval file for compare "
                    "(queries plus the ids of the documents that answer them)."
                )
            docs_for_eval = documents if documents is not None else load_corpus()
            queries = load_eval(args.eval, documents=docs_for_eval)
            result = run_bakeoff(
                providers,
                ks=args.k,
                documents=docs_for_eval,
                queries=queries,
                use_cache=use_cache,
                bootstrap=args.bootstrap,
                seed=args.seed,
            )
            render_bakeoff(result)
            if args.report and result.scores:
                json_path, md_path = result.write_report(args.report)
                print(f"Report written to {json_path} and {md_path}")
                print()
            if not result.scores:
                return 1
        elif args.command == "dedup":
            from .dedup import dedup_csv

            dedup_csv(
                input_path=args.input,
                output_path=args.output,
                text_column=args.column,
                provider_name=args.provider,
                threshold=args.threshold,
                use_cache=use_cache,
                block_size=args.block_size,
            )
        elif args.command == "demo":
            from .demo import run_demo

            run_demo(out_dir=args.out, method=args.method)
    except EmbeddingsPlaygroundError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
