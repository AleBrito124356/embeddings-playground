"""Project embeddings to 2D and render them two ways.

* A static matplotlib PNG, colored by label or cluster.
* A self-contained interactive HTML scatter -- inline CSS and JS, no CDN, no
  build step -- with tooltips (hover with a mouse, tap on touch screens),
  toggleable legend chips and an accessible table of every point.

Document text is untrusted input (bring-your-own data), so it is embedded as
JSON with ``<``, ``>``, ``&``, U+2028 and U+2029 escaped -- a ``</script>``
inside a document cannot end the script block -- and it only ever reaches the
page through ``textContent``, never ``innerHTML``.

Dimensionality reduction uses UMAP when ``umap-learn`` is installed and falls
back to PCA otherwise. Both paths produce the same downstream artifacts.
"""

from __future__ import annotations

import html as _html
import json
import os
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .corpus import Document, has_labels, load_corpus
from .embed import get_provider
from .metrics import l2_normalize

# A colorblind-friendly qualitative palette (Okabe-Ito plus a couple extras).
PALETTE = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#F0E442", "#999999", "#8C564B", "#17BECF",
]

UNLABELED = "unlabeled"


def reduce_2d(
    embeddings: np.ndarray, method: str = "umap", seed: int = 42
) -> Tuple[np.ndarray, str]:
    """Reduce embeddings to 2D. Returns (coords, method_actually_used)."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    n = len(embeddings)
    if n < 3:
        # Too few points for a projection to mean anything; lay them on a line.
        return np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n)]), "none"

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
    labels: Sequence[Optional[str]],
    out_path: str,
    title: str = "Embedding map",
    method: str = "",
) -> str:
    """Save a matplotlib scatter colored by label. Returns the output path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = np.asarray(coords, dtype=np.float64)
    labels = [lab or UNLABELED for lab in labels]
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
  :root {
    color-scheme: light dark;
    --bg: #0f1116; --fg: #e7e9ee; --muted: #9aa1ad; --panel: #151823;
    --tip-bg: rgba(20,23,32,.97); --tip-border: #2b303c; --accent: #7cc4ff;
    --stroke: rgba(255,255,255,.55); --focus: #7cc4ff;
  }
  @media (prefers-color-scheme: light) {
    :root {
      --bg: #ffffff; --fg: #1b1f27; --muted: #5b6472; --panel: #f4f6fb;
      --tip-bg: rgba(255,255,255,.98); --tip-border: #d7dbe4; --accent: #0b62c4;
      --stroke: rgba(255,255,255,.95); --focus: #0b62c4;
    }
  }
  * { box-sizing: border-box; }
  html, body { overflow-x: hidden; }
  body {
    margin: 0; background: var(--bg); color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  header { padding: 18px 16px 6px; }
  h1 { font-size: 18px; margin: 0 0 2px; font-weight: 650; }
  .sub { font-size: 13px; color: var(--muted); }
  #legend { display: flex; flex-wrap: wrap; gap: 6px 8px; padding: 10px 16px 4px; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; font: inherit; font-size: 12px;
    color: inherit; background: transparent; border: 1px solid var(--tip-border);
    border-radius: 999px; padding: 6px 10px; min-height: 32px; cursor: pointer;
    transition: opacity .15s;
  }
  .chip[aria-pressed="false"] { opacity: .35; }
  .chip:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex: none; }
  #wrap { position: relative; padding: 8px 12px 16px; }
  canvas {
    width: 100%; height: auto; display: block; border-radius: 10px;
    background: var(--panel); touch-action: manipulation;
  }
  #tip {
    position: absolute; left: 0; top: 0; pointer-events: none;
    max-width: min(320px, calc(100% - 24px)); padding: 8px 10px;
    font-size: 12.5px; line-height: 1.35; overflow-wrap: anywhere;
    background: var(--tip-bg); color: var(--fg); border: 1px solid var(--tip-border);
    border-radius: 8px; box-shadow: 0 6px 20px rgba(0,0,0,.35);
    opacity: 0; visibility: hidden; transition: opacity .1s; z-index: 5;
  }
  #tip.on { opacity: 1; visibility: visible; }
  #tip .lab { color: var(--accent); font-weight: 600; display: block; margin-bottom: 3px; }
  details { padding: 0 16px 8px; font-size: 13px; }
  summary { cursor: pointer; color: var(--muted); padding: 6px 0; }
  .table-wrap { overflow-x: auto; max-width: 100%; }
  table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
  th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--tip-border);
           vertical-align: top; }
  footer { padding: 4px 16px 24px; font-size: 12px; color: var(--muted); }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="sub">__SUBTITLE__</div>
</header>
<div id="legend" role="group" aria-label="Toggle groups"></div>
<div id="wrap">
  <canvas id="scatter" width="1200" height="820" role="img" aria-label="__ARIA__"></canvas>
  <div id="tip" role="status" aria-live="polite"></div>
</div>
<details id="points">
  <summary>All points as a table</summary>
  <div class="table-wrap"><table><thead><tr><th>group</th><th>id</th><th>text</th></tr></thead>
  <tbody id="rows"></tbody></table></div>
</details>
<footer>Hover (or tap) a point for its text. Click a legend chip to toggle a group.
Generated by embeddings-playground.</footer>
<script>
const POINTS = __DATA__;
const PALETTE = __PALETTE__;
const labels = [...new Set(POINTS.map(p => p.label))].sort();
const colorFor = {};
labels.forEach((l, i) => { colorFor[l] = PALETTE[i % PALETTE.length]; });
const counts = {};
POINTS.forEach(p => { counts[p.label] = (counts[p.label] || 0) + 1; });
const hidden = new Set();

const canvas = document.getElementById('scatter');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
const wrap = document.getElementById('wrap');
const PAD = 30;
let dpr = 1, view = [], active = null;

function bounds() {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of POINTS) {
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  if (!isFinite(minX)) { minX = -1; maxX = 1; minY = -1; maxY = 1; }
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 1; maxY += 1; }
  return { minX, maxX, minY, maxY };
}

function layout() {
  const cssW = canvas.clientWidth || 1000;
  const cssH = Math.max(320, Math.min(820, Math.round(cssW * 0.62)));
  dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = cssH + 'px';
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
  const stroke = getComputedStyle(document.documentElement).getPropertyValue('--stroke').trim();
  for (const v of view) {
    if (hidden.has(v.ref.label)) continue;
    ctx.beginPath();
    ctx.arc(v.px, v.py, v === active ? r * 1.5 : r, 0, Math.PI * 2);
    ctx.fillStyle = colorFor[v.ref.label];
    ctx.globalAlpha = 0.9;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1.2 * dpr;
    ctx.strokeStyle = stroke || 'rgba(255,255,255,0.55)';
    ctx.stroke();
  }
}

function nearest(mx, my, radiusCss) {
  const r = radiusCss * dpr;
  let best = null, bestD = r * r;
  for (const v of view) {
    if (hidden.has(v.ref.label)) continue;
    const dx = v.px - mx, dy = v.py - my, d = dx * dx + dy * dy;
    if (d < bestD) { bestD = d; best = v; }
  }
  return best;
}

function hideTip() {
  tip.classList.remove('on');
  if (active) { active = null; draw(); }
}

function showTip(hit, clientX, clientY) {
  const head = document.createElement('span');
  head.className = 'lab';
  head.textContent = hit.ref.label + ' \\u00b7 ' + hit.ref.id;
  tip.replaceChildren(head, document.createTextNode(hit.ref.text));
  tip.classList.add('on');
  const wr = wrap.getBoundingClientRect();
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let left = clientX - wr.left + 14;
  let top = clientY - wr.top + 14;
  if (left + tw > wr.width - 8) left = clientX - wr.left - tw - 14;
  left = Math.max(8, Math.min(left, wr.width - tw - 8));
  if (top + th > wr.height - 8) top = clientY - wr.top - th - 14;
  top = Math.max(8, top);
  tip.style.left = left + 'px';
  tip.style.top = top + 'px';
  if (active !== hit) { active = hit; draw(); }
}

function handle(e, radiusCss) {
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const my = (e.clientY - rect.top) * (canvas.height / rect.height);
  const hit = nearest(mx, my, radiusCss);
  if (hit) showTip(hit, e.clientX, e.clientY); else hideTip();
}

// Pointer events cover mouse, pen and touch. Mice get hover; touch and pen
// get tap-to-inspect with a larger target (a finger is not a cursor).
canvas.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') handle(e, 12); });
canvas.addEventListener('pointerdown', (e) => { handle(e, e.pointerType === 'mouse' ? 12 : 24); });
canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hideTip(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTip(); });

const legend = document.getElementById('legend');
labels.forEach(l => {
  const chip = document.createElement('button');
  chip.type = 'button';
  chip.className = 'chip';
  chip.setAttribute('aria-pressed', 'true');
  const dot = document.createElement('span');
  dot.className = 'dot';
  dot.style.background = colorFor[l];
  chip.append(dot, document.createTextNode(l + ' (' + counts[l] + ')'));
  chip.addEventListener('click', () => {
    if (hidden.has(l)) hidden.delete(l); else hidden.add(l);
    chip.setAttribute('aria-pressed', hidden.has(l) ? 'false' : 'true');
    hideTip();
    draw();
  });
  legend.appendChild(chip);
});

// The table is built on first open so huge corpora cost nothing up front.
const details = document.getElementById('points');
details.addEventListener('toggle', () => {
  const body = document.getElementById('rows');
  if (!details.open || body.childElementCount) return;
  const frag = document.createDocumentFragment();
  for (const p of POINTS) {
    const tr = document.createElement('tr');
    for (const value of [p.label, p.id, p.text]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.appendChild(td);
    }
    frag.appendChild(tr);
  }
  body.appendChild(frag);
});

window.addEventListener('resize', () => { hideTip(); layout(); });
layout();
</script>
</body>
</html>
"""


def json_for_script(obj: Any) -> str:
    """Serialise ``obj`` as JSON that is safe to paste inside ``<script>``.

    ``json.dumps`` leaves ``</script>``, ``<!--`` and the JS line terminators
    U+2028/U+2029 untouched; each is replaced by its ``\\uXXXX`` escape, which
    JSON and JavaScript both decode back to the same string.
    """
    text = json.dumps(obj, ensure_ascii=False)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def interactive_html(
    coords: np.ndarray,
    documents: Sequence[Document],
    out_path: str,
    title: str = "Embedding map",
    method: str = "",
) -> str:
    """Write a self-contained interactive HTML scatter. Returns the path."""
    coords = np.asarray(coords, dtype=np.float64)
    points: List[dict] = [
        {
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "label": documents[i].label or UNLABELED,
            "id": documents[i].id,
            "text": documents[i].text,
        }
        for i in range(len(documents))
    ]
    n_groups = len({p["label"] for p in points})
    projected = method.upper() if method and method != "none" else "a 2D layout"
    subtitle = f"{len(documents)} documents in {n_groups} groups, projected with {projected}"
    aria = f"Scatter plot of {len(documents)} documents in {n_groups} groups"
    page = (
        _HTML_TEMPLATE.replace("__TITLE__", _html.escape(title))
        .replace("__SUBTITLE__", _html.escape(subtitle))
        .replace("__ARIA__", _html.escape(aria, quote=True))
        .replace("__PALETTE__", json_for_script(PALETTE))
        .replace("__DATA__", json_for_script(points))
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return out_path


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
    from rich.markup import escape

    console = Console()
    documents = list(documents) if documents is not None else load_corpus()
    provider = get_provider(provider_name, use_cache=use_cache)

    embeddings = provider.embed_documents([d.text for d in documents])
    coords, used = reduce_2d(embeddings, method=method)
    if method == "umap" and used == "pca":
        hint = escape('pip install "embeddings-playground[umap]"')
        console.print(
            "[yellow]note:[/yellow] umap-learn is not installed (or failed), so the map "
            f"uses PCA. {hint} for UMAP."
        )

    if color_by == "label" and not has_labels(documents):
        console.print(
            "[yellow]note:[/yellow] the corpus has no labels (or not on every document), "
            "so points are colored by KMeans cluster instead."
        )
        color_by = "cluster"

    if color_by == "cluster" and len(documents) >= 3:
        from .cluster import choose_k, kmeans_cluster

        k, _ = choose_k(embeddings)
        cluster_labels, _ = kmeans_cluster(embeddings, k)
        color_docs = [
            Document(id=d.id, text=d.text, label=f"cluster {int(cluster_labels[i])}")
            for i, d in enumerate(documents)
        ]
    else:
        color_docs = list(documents)
    labels = [doc.label for doc in color_docs]

    png_path = f"{out_prefix}.png"
    html_path = f"{out_prefix}.html"
    scatter_png(coords, labels, png_path, title="Embedding map", method=used)
    interactive_html(coords, color_docs, html_path, title="Embedding map", method=used)

    console.print(
        f"\nProjected {len(documents)} docs to 2D with [bold]{used.upper()}[/bold] "
        f"[dim](provider {provider.name}, colored by {color_by})[/dim]"
    )
    console.print(f"  static      -> [green]{escape(png_path)}[/green]")
    console.print(f"  interactive -> [green]{escape(html_path)}[/green]")
    console.print()
    return png_path, html_path
