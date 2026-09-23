"""Project embeddings to 2D and render them two ways.

* A static matplotlib PNG, colored by label or cluster.
* A self-contained interactive HTML scatter -- inline CSS and JS, no CDN, no
  build step -- with hover tooltips showing each point's text and label.

Dimensionality reduction uses UMAP when ``umap-learn`` is installed and falls
back to PCA otherwise. Both paths produce the same downstream artifacts.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .corpus import Document, has_labels, load_corpus
from .embed import EmbeddingProvider, get_provider
from .metrics import l2_normalize

# A colorblind-friendly qualitative palette (Okabe-Ito plus a couple extras).
PALETTE = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#F0E442", "#999999", "#8C564B", "#17BECF",
]


def reduce_2d(
    embeddings: np.ndarray, method: str = "umap", seed: int = 42
) -> Tuple[np.ndarray, str]:
    """Reduce embeddings to 2D. Returns (coords, method_actually_used)."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    n = len(embeddings)
    if n < 2:
        return np.zeros((n, 2), dtype=np.float64), "none"

    if method == "umap":
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(15, n - 1),
                min_dist=0.1,
                metric="cosine",
                random_state=seed,
            )
            return np.asarray(reducer.fit_transform(embeddings)), "umap"
        except Exception:
            # umap-learn missing or failed; fall through to PCA.
            pass

    from sklearn.decomposition import PCA

    coords = PCA(n_components=2, random_state=seed).fit_transform(l2_normalize(embeddings))
    return np.asarray(coords), "pca"


def scatter_png(
    coords: np.ndarray,
    labels: Sequence[str],
    out_path: str,
    title: str = "Embedding map",
    method: str = "",
) -> str:
    """Save a matplotlib scatter colored by label. Returns the output path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = np.asarray(coords, dtype=np.float64)
    unique = sorted(set(labels))
    color_for = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(unique)}

    fig, ax = plt.subplots(figsize=(9, 7))
    for lab in unique:
        idx = [i for i, l in enumerate(labels) if l == lab]
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=70,
            c=color_for[lab],
            label=lab,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
        )
    subtitle = f"  ({method.upper()})" if method else ""
    ax.set_title(f"{title}{subtitle}", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(title="label", loc="best", frameon=True, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f1116; color: #e7e9ee;
  }
  header { padding: 18px 22px 6px; }
  h1 { font-size: 18px; margin: 0 0 2px; font-weight: 650; }
  .sub { font-size: 13px; color: #9aa1ad; }
  #legend { display: flex; flex-wrap: wrap; gap: 6px 14px; padding: 10px 22px 4px; }
  .chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12px;
          cursor: pointer; user-select: none; opacity: 1; transition: opacity .15s; }
  .chip.off { opacity: .3; }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
  #wrap { position: relative; padding: 8px 12px 20px; }
  canvas { width: 100%; height: auto; display: block; border-radius: 10px;
           background: #151823; touch-action: none; }
  #tip { position: absolute; pointer-events: none; max-width: 320px; padding: 8px 10px;
         font-size: 12.5px; line-height: 1.35; background: rgba(20,23,32,.97);
         border: 1px solid #2b303c; border-radius: 8px; box-shadow: 0 6px 20px rgba(0,0,0,.4);
         opacity: 0; transform: translateY(-4px); transition: opacity .1s; z-index: 5; }
  #tip .lab { color: #7cc4ff; font-weight: 600; display: block; margin-bottom: 3px; }
  footer { padding: 4px 22px 24px; font-size: 12px; color: #7a818d; }
  @media (prefers-color-scheme: light) {
    body { background: #ffffff; color: #1b1f27; }
    .sub { color: #5b6472; }
    canvas { background: #f4f6fb; }
    #tip { background: rgba(255,255,255,.98); border-color: #d7dbe4; color: #1b1f27; }
    #tip .lab { color: #0b62c4; }
    footer { color: #6b7280; }
  }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="sub">__SUBTITLE__</div>
</header>
<div id="legend"></div>
<div id="wrap">
  <canvas id="scatter" width="1200" height="820"></canvas>
  <div id="tip"></div>
</div>
<footer>Hover a point for its text. Click a legend chip to toggle a group. Generated by embeddings-playground.</footer>
<script>
const POINTS = __DATA__;
const PALETTE = __PALETTE__;
const labels = [...new Set(POINTS.map(p => p.label))];
const colorFor = {};
labels.forEach((l, i) => { colorFor[l] = PALETTE[i % PALETTE.length]; });
const hidden = new Set();

const canvas = document.getElementById('scatter');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
const wrap = document.getElementById('wrap');
const PAD = 46;
let dpr = 1, view = [];

function bounds() {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of POINTS) {
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 1; maxY += 1; }
  return { minX, maxX, minY, maxY };
}

function layout() {
  const cssW = canvas.clientWidth || 1000;
  const cssH = Math.max(460, Math.round(cssW * 0.62));
  dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const b = bounds();
  const w = canvas.width, h = canvas.height, pad = PAD * dpr;
  view = POINTS.map(p => ({
    px: pad + (p.x - b.minX) / (b.maxX - b.minX) * (w - 2 * pad),
    py: h - pad - (p.y - b.minY) / (b.maxY - b.minY) * (h - 2 * pad),
    ref: p
  }));
  draw();
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const r = 6 * dpr;
  for (const v of view) {
    if (hidden.has(v.ref.label)) continue;
    ctx.beginPath();
    ctx.arc(v.px, v.py, r, 0, Math.PI * 2);
    ctx.fillStyle = colorFor[v.ref.label];
    ctx.globalAlpha = 0.9;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1.2 * dpr;
    ctx.strokeStyle = 'rgba(255,255,255,0.55)';
    ctx.stroke();
  }
}

function nearest(mx, my) {
  const r = 12 * dpr;
  let best = null, bestD = r * r;
  for (const v of view) {
    if (hidden.has(v.ref.label)) continue;
    const dx = v.px - mx, dy = v.py - my, d = dx * dx + dy * dy;
    if (d < bestD) { bestD = d; best = v; }
  }
  return best;
}

canvas.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const my = (e.clientY - rect.top) * (canvas.height / rect.height);
  const hit = nearest(mx, my);
  if (!hit) { tip.style.opacity = 0; return; }
  tip.innerHTML = '<span class="lab">' + hit.ref.label + ' &middot; ' + hit.ref.id +
                  '</span>' + hit.ref.text;
  const wrapRect = wrap.getBoundingClientRect();
  let left = e.clientX - wrapRect.left + 14;
  let topPos = e.clientY - wrapRect.top + 14;
  if (left + 330 > wrapRect.width) left -= 344;
  tip.style.left = left + 'px';
  tip.style.top = topPos + 'px';
  tip.style.opacity = 1;
});
canvas.addEventListener('mouseleave', () => { tip.style.opacity = 0; });

const legend = document.getElementById('legend');
labels.forEach(l => {
  const chip = document.createElement('div');
  chip.className = 'chip';
  chip.innerHTML = '<span class="dot" style="background:' + colorFor[l] + '"></span>' + l;
  chip.onclick = () => {
    if (hidden.has(l)) { hidden.delete(l); chip.classList.remove('off'); }
    else { hidden.add(l); chip.classList.add('off'); }
    draw();
  };
  legend.appendChild(chip);
});

window.addEventListener('resize', layout);
layout();
</script>
</body>
</html>
"""


def interactive_html(
    coords: np.ndarray,
    documents: Sequence[Document],
    out_path: str,
    title: str = "Embedding map",
    method: str = "",
) -> str:
    """Write a self-contained interactive HTML scatter. Returns the path."""
    coords = np.asarray(coords, dtype=np.float64)
    points = [
        {
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "label": documents[i].label,
            "id": documents[i].id,
            "text": documents[i].text,
        }
        for i in range(len(documents))
    ]
    subtitle = f"{len(documents)} documents, projected with {method.upper() or 'a 2D reducer'}"
    html = (
        _HTML_TEMPLATE.replace("__TITLE__", _escape(title))
        .replace("__SUBTITLE__", _escape(subtitle))
        .replace("__DATA__", json.dumps(points))
        .replace("__PALETTE__", json.dumps(PALETTE))
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_path


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def visualize_corpus(
    provider_name: str = "nim",
    out_prefix: str = "results/corpus_map",
    method: str = "umap",
    color_by: str = "label",
    documents: Optional[Sequence[Document]] = None,
    use_cache: bool = True,
) -> Tuple[str, str]:
    """CLI entry point: embed, reduce, and write both the PNG and the HTML."""
    from rich.console import Console

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    embeddings = provider.embed_documents([d.text for d in documents])
    coords, used = reduce_2d(embeddings, method=method)

    if color_by == "label" and not has_labels(documents):
        console.print(
            "[yellow]note:[/yellow] the corpus has no labels (or not on every document), "
            "so points are colored by KMeans cluster instead."
        )
        color_by = "cluster"

    if color_by == "cluster":
        from .cluster import choose_k, kmeans_cluster

        k, _ = choose_k(embeddings)
        cluster_labels, _ = kmeans_cluster(embeddings, k)
        color_docs = [
            Document(id=d.id, text=d.text, label=f"cluster {int(cluster_labels[i])}")
            for i, d in enumerate(documents)
        ]
        labels = [doc.label for doc in color_docs]
    else:
        color_docs = list(documents)
        labels = [d.label for d in documents]

    png_path = f"{out_prefix}.png"
    html_path = f"{out_prefix}.html"
    scatter_png(coords, labels, png_path, title="Embedding map", method=used)
    interactive_html(coords, color_docs, html_path, title="Embedding map", method=used)

    console.print(
        f"\nProjected {len(documents)} docs to 2D with [bold]{used.upper()}[/bold] "
        f"[dim](provider {provider.name}, colored by {color_by})[/dim]"
    )
    console.print(f"  static  -> [green]{png_path}[/green]")
    console.print(f"  interactive -> [green]{html_path}[/green]\n")
    return png_path, html_path
