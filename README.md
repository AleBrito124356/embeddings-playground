# embeddings-playground

**Compare, visualize and stress-test text embeddings** — semantic search, 2D maps, clustering with auto-labels, near-duplicate detection and a model bake-off (recall@k, MRR) — across NVIDIA NIM, Ollama and local models.

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-free%20tier-76B900)
![Providers](https://img.shields.io/badge/providers-NIM%20%7C%20Ollama%20%7C%20local-informational)

Pick an embedding model with evidence instead of vibes. Point three providers at the *same* corpus and eval set, and the same five commands tell you which one actually retrieves better, how the documents cluster, and where the near-duplicates hide.

---

## Why

Every RAG or search pipeline starts with one quiet decision: which embedding model. That choice sets your recall ceiling, your latency, and your bill — and most teams make it by copying whatever was in a blog post. This repo turns the decision into a measurement. It bundles a labeled corpus and a retrieval eval set, wraps NVIDIA NIM, Ollama and `sentence-transformers` behind one cached interface, and gives you search, 2D maps, clustering, dedup and a scored bake-off out of the box. Swap in your own CSV and the same tools grade *your* data.

## What are embeddings (in 8 lines)

1. An embedding maps a piece of text to a vector of numbers — usually a few hundred to a couple thousand of them.
2. The model is trained so that texts with similar meaning land close together in that space.
3. "Close" is measured with **cosine similarity**: the angle between two vectors, from `-1` to `1`.
4. So "how do I stop my code breaking" sits near "unit tests catch regressions" even with zero shared words.
5. That is the trick keyword search misses — it only matches literal tokens, not meaning.
6. Once text is a vector you can *search* it, *cluster* it, *deduplicate* it, and *classify* it with plain geometry.
7. Retrieval models like `nv-embedqa-e5-v5` embed a **query** and a **passage** differently on purpose, for asymmetric search.
8. Different models use different dimensions and training data, so on your data they genuinely disagree — which is why you benchmark.

## Architecture

```mermaid
flowchart TD
    A[Bundled corpus and eval set] --> B[Embedding provider interface]
    Q[Your query or CSV] --> B
    B --> C{Provider}
    C -->|cloud| N[NVIDIA NIM nv-embedqa-e5-v5]
    C -->|local| O[Ollama nomic-embed-text]
    C -->|local| S[sentence-transformers MiniLM]
    N --> D[On-disk embedding cache]
    O --> D
    S --> D
    D --> E[Vectors]
    E --> F[search: cosine top-k vs BM25]
    E --> G[viz: UMAP or PCA to 2D]
    E --> H[cluster: KMeans auto-k plus NIM labels]
    E --> I[compare: recall@k and MRR bake-off]
    E --> J[dedup: cosine threshold grouping]
```

Every provider goes through the same `embed_documents` / `embed_queries` interface, and every vector is cached on disk keyed by text, model and input type — so the second run of any command is instant and spends zero API calls.

## Quickstart

```bash
git clone https://github.com/AleBrito124356/embeddings-playground.git
cd embeddings-playground
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                                   # then edit .env
```

Then choose at least one provider:

- **NVIDIA NIM (cloud, free tier).** Get a key in ~2 minutes at [build.nvidia.com](https://build.nvidia.com) — sign in, click *Get API Key*. It starts with `nvapi-`. Paste it into `.env` as `NVIDIA_API_KEY`. NIM is also what names your clusters.
- **Ollama (fully local).** Install [Ollama](https://ollama.com), then `ollama pull nomic-embed-text`. No key, no network.
- **sentence-transformers (fully local, optional).** `pip install sentence-transformers` — the model downloads on first use.

No key at all? Everything except NIM-based cluster naming runs with `--provider ollama` or `--provider st`.

## Usage

The CLI has five subcommands. `--provider` is one of `nim` (default), `ollama`, `st`.

### Semantic search vs a keyword baseline

```bash
python cli.py search "how do I stop my code from breaking" --provider nim -k 3
```

```
Query: how do I stop my code from breaking   (provider: nim / nvidia/nv-embedqa-e5-v5)

Semantic search  (cosine)
  #   score   label        id        text
  1   0.71    programming  prog-04   Unit tests catch regressions early by asserting ...
  2   0.55    programming  prog-05   Static type checking with a tool like mypy ...
  3   0.49    programming  prog-01   Python list comprehensions build a new list ...

Lexical baseline  (BM25)
  1   3.10    health       health-07 Chronic stress keeps cortisol elevated ...   <- "breaking" ~ nothing relevant
```

The contrast is the point: BM25 latches onto the literal word "breaking"; the embedding model understands the *intent* and returns the unit-testing document.

### Project the corpus to a 2D map

```bash
python cli.py viz --provider nim --color-by label --method umap --out results/corpus_map
```

Writes `results/corpus_map.png` (static) and `results/corpus_map.html` (interactive, self-contained). If `umap-learn` is not installed it falls back to PCA automatically.

### Cluster with automatic k and NIM-named clusters

```bash
python cli.py cluster --provider nim
```

```
Clustered 40 docs into k=5   (silhouette 0.41, provider nim)

  cluster  size   auto-label            representative document
  0        8      Software Engineering  Unit tests catch regressions early by ...
  1        8      Space And Astronomy   A black hole's event horizon is the ...
  2        8      Cooking Techniques    Searing meat over high heat triggers ...
  3        8      Personal Finance      Compound interest grows savings faster ...
  4        8      Health And Wellness   Regular aerobic exercise strengthens ...
```

`k` is chosen by maximizing the silhouette score; pass `-k 6` to fix it, or `--no-nim` to skip the LLM labels and use the majority ground-truth label instead.

### Bake-off across providers

```bash
python cli.py compare --providers nim,ollama,st --k 1,3,5
```

```
Embedding model bake-off
  provider   model                        recall@1  recall@3  recall@5   MRR
  nim        nvidia/nv-embedqa-e5-v5       0.857     1.000     1.000      0.914
  ollama     nomic-embed-text              0.786     0.929     1.000      0.855
  st         all-MiniLM-L6-v2              0.714     0.929     0.929      0.808

Overall winner: nim (by MRR)

Winner per task
  task / topic   nim     ollama  st      winner
  cooking        1.000   0.833   0.833   nim
  finance        0.875   0.917   0.750   ollama
  ...
```

Unavailable providers (no key, Ollama not running, package missing) are skipped with a note instead of crashing, so the table always renders for whatever you have.

### Near-duplicate detection

```bash
python cli.py dedup --input data/dedup_sample.csv --column text --threshold 0.9 --output results/dedup_annotated.csv
```

Reads a CSV, embeds one text column, groups rows above the cosine threshold with union-find, and writes the table back with four new columns: `dup_group`, `is_near_duplicate`, `nearest_row`, `nearest_similarity`.

## Choosing a model

| Model | Provider | Dimensions | Where it runs | Notes |
|---|---|---|---|---|
| `nvidia/nv-embedqa-e5-v5` | NIM | 1024 | Cloud, free tier | Retrieval-tuned, separate query/passage input type. Strong default for search and RAG. |
| `nomic-embed-text` | Ollama | 768 | Local | Excellent quality for a fully offline model; uses `search_query` / `search_document` prefixes. |
| `all-MiniLM-L6-v2` | sentence-transformers | 384 | Local | Tiny and fast. Great for large-scale dedup and clustering where throughput beats top-end recall. |

Rules of thumb:

- **More dimensions ≠ automatically better.** They cost more memory and storage per vector; a 1024-d index is ~2.7× the size of a 384-d one. Benchmark before you pay for the extra width.
- **Cloud vs local is a privacy and latency call.** NIM is highest quality with no GPU needed; local models keep every byte on your machine and have no per-call cost.
- **Use a retrieval model for search.** Symmetric models (MiniLM) treat queries and documents the same; asymmetric ones (`nv-embedqa`, `nomic`) embed them differently and usually win on asymmetric search — this repo sets the right input type for you.
- **Let `compare` decide.** The numbers on *your* data beat any table, including this one.

## Visualization gallery

- **Static PNG** — a matplotlib scatter of the 2D projection, colored by label or cluster, with a legend and a colorblind-friendly palette. Good for READMEs and slides.
- **Interactive HTML** — a single self-contained file: inline CSS and JS, no CDN, no build step. Hover any point to see its full text and label, click a legend chip to toggle a group on and off, and it adapts to light or dark mode. Open it straight from disk or drop it into a docs site.
- **Color by cluster** — pass `--color-by cluster` to paint points by the KMeans assignment instead of the ground-truth label, so you can *see* where the model's grouping agrees or disagrees with reality.

## Use cases

- **Semantic search / RAG retrieval** — find the right passage by meaning; the BM25 baseline shows exactly where embeddings earn their keep.
- **Clustering and topic discovery** — group unlabeled text and get a readable name for each cluster automatically.
- **Deduplication** — collapse paraphrased FAQ entries, duplicate support tickets, or scraped rows before they pollute an index or a training set.
- **Classification** — nearest-centroid or k-NN over embeddings is a strong, cheap baseline classifier with no training loop.
- **Anomaly detection** — a point far from every cluster centroid, or with a low best-neighbor similarity, is your outlier to review.

## Project structure

```
embeddings-playground/
├── cli.py                 # search | viz | cluster | compare | dedup
├── src/
│   ├── embed.py           # provider interface + on-disk cache (NIM, Ollama, ST)
│   ├── metrics.py         # cosine, recall@k, MRR, top-k  (pure NumPy)
│   ├── lexical.py         # dependency-free BM25 baseline
│   ├── search.py          # semantic search + BM25 side by side
│   ├── visualize.py       # UMAP/PCA -> PNG + self-contained interactive HTML
│   ├── cluster.py         # KMeans auto-k (silhouette) + NIM cluster naming
│   ├── compare.py         # provider bake-off: recall@k, MRR, winner per task
│   ├── dedup.py           # near-duplicate grouping over a CSV column
│   ├── llm.py             # NIM chat helper (cluster labels)
│   ├── corpus.py          # corpus / eval loading
│   └── errors.py          # typed errors + friendly NIM signup message
├── data/
│   ├── corpus.json        # 40 labeled docs across 5 topics
│   ├── eval.json          # 14 query -> relevant-id retrieval eval
│   └── dedup_sample.csv   # near-duplicate demo rows
├── tests/                 # cosine / recall / MRR math, cluster shapes, dedup thresholds
├── requirements.txt
├── .env.example
└── LICENSE
```

## Running the tests

```bash
pip install -r requirements.txt
pytest -q
```

The suite mocks embeddings with preset vectors, so it is fast, deterministic and needs no API key or network. It pins down the cosine / recall@k / MRR math, the clustering shapes and auto-k, and the dedup thresholding and union-find grouping.

## Related projects

Part of a larger catalog of AI engineering repos by the same author:

- [**rag-blueprints**](https://github.com/AleBrito124356/rag-blueprints) — 8 RAG architectures from naive to agentic; retrieval quality here is exactly what these blueprints depend on.
- [**ollama-local-llm-kit**](https://github.com/AleBrito124356/ollama-local-llm-kit) — run LLMs locally with Ollama and switch to free cloud NIM with one flag; pairs with the local embedding providers.
- [**llm-eval-toolkit**](https://github.com/AleBrito124356/llm-eval-toolkit) — prompt regression testing and LLM evaluation, the same measure-don't-guess philosophy applied to generation.
- [**nim-free-api-quickstarts**](https://github.com/AleBrito124356/nim-free-api-quickstarts) — minimal quickstarts for every free NVIDIA NIM capability, including embeddings.

## License

MIT © 2026 Alejandro Brito. See [LICENSE](LICENSE).
