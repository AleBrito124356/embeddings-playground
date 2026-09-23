"""2D projection, the PNG and the self-contained HTML map (including escaping)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from embeddings_playground.corpus import Document
from embeddings_playground.visualize import (
    interactive_html,
    json_for_script,
    reduce_2d,
    scatter_png,
    visualize_corpus,
)

HOSTILE = [
    Document("a", "</script><script>document.title='PWNED'</script>", "x"),
    Document("b", "<img src=x onerror=alert(1)> & <b>bold</b>", "<i>label</i>"),
    Document("c", "line\u2028separator and paragraph\u2029separator", "x"),
    Document("d", "<!-- not a comment --> `${1+1}`", None),
]


def _points_from_html(page: str):
    match = re.search(r"const POINTS = (.*?);\nconst PALETTE", page, re.S)
    assert match, "POINTS payload not found"
    return json.loads(match.group(1))


def test_json_for_script_escapes_breakout_characters():
    raw = json_for_script({"t": "</script><!-- & \u2028\u2029"})
    for bad in ("<", ">", "&", "\u2028", "\u2029"):
        assert bad not in raw
    assert json.loads(raw) == {"t": "</script><!-- & \u2028\u2029"}


def test_hostile_text_cannot_break_out_of_the_script_block(tmp_path):
    out = tmp_path / "map.html"
    coords = np.arange(8, dtype=float).reshape(4, 2)
    interactive_html(coords, HOSTILE, str(out))
    page = out.read_text(encoding="utf-8")
    assert page.lower().count("</script>") == 1  # only the template's own
    assert page.lower().count("<script") == 1
    assert "<img" not in page and "<b>bold" not in page
    assert "\u2028" not in page and "\u2029" not in page
    # ...and the data still decodes to exactly the original text.
    points = _points_from_html(page)
    assert [p["text"] for p in points] == [d.text for d in HOSTILE]
    assert [p["label"] for p in points] == ["x", "<i>label</i>", "x", "unlabeled"]


def test_html_uses_text_nodes_and_pointer_events(tmp_path):
    out = tmp_path / "map.html"
    interactive_html(np.zeros((1, 2)), [Document("a", "hello", "x")], str(out))
    page = out.read_text(encoding="utf-8")
    assert "innerHTML" not in page
    assert "textContent" in page
    assert "pointerdown" in page and "pointermove" in page
    assert "prefers-reduced-motion" in page
    assert "https://" not in page.split("<script>")[1]  # no CDN, fully self-contained


def test_png_is_written(tmp_path):
    out = tmp_path / "sub" / "map.png"
    scatter_png(np.random.default_rng(0).normal(size=(6, 2)), ["a", "a", "b", "b", None, None], str(out))
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 5_000


def test_reduce_2d_pca_shape_and_tiny_inputs():
    emb = np.random.default_rng(1).normal(size=(10, 16))
    coords, used = reduce_2d(emb, method="pca")
    assert coords.shape == (10, 2) and used == "pca"
    coords, used = reduce_2d(emb[:2], method="umap")
    assert coords.shape == (2, 2) and used == "none"


def test_visualize_corpus_end_to_end_with_hash(tmp_path, capsys):
    png, html = visualize_corpus(
        provider_name="hash", out_prefix=str(tmp_path / "corpus_map"), method="pca"
    )
    assert open(png, "rb").read(4) == b"\x89PNG"
    points = _points_from_html(open(html, encoding="utf-8").read())
    assert len(points) == 40
    assert {p["label"] for p in points} == {"programming", "space", "cooking", "finance", "health"}
    assert "colored by label" in capsys.readouterr().out


def test_unlabeled_corpus_is_colored_by_cluster(tmp_path, capsys):
    words = ["rocket", "orbit", "planet", "bread", "flour", "oven"]
    docs = [
        Document(f"d{i}", f"{words[i % 6]} {words[(i + 1) % 6]} note{i}") for i in range(12)
    ]
    _, html = visualize_corpus(
        provider_name="hash", out_prefix=str(tmp_path / "m"), method="pca", documents=docs
    )
    labels = {p["label"] for p in _points_from_html(open(html, encoding="utf-8").read())}
    assert all(label.startswith("cluster ") for label in labels)
    assert "no labels" in capsys.readouterr().out


@pytest.mark.parametrize("method", ["pca"])
def test_color_by_cluster(tmp_path, method):
    _, html = visualize_corpus(
        provider_name="hash", out_prefix=str(tmp_path / "m"), method=method, color_by="cluster"
    )
    labels = {p["label"] for p in _points_from_html(open(html, encoding="utf-8").read())}
    assert len(labels) >= 2 and all(label.startswith("cluster ") for label in labels)


def test_umap_fallback_note_keeps_the_extra_name(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "umap", None)  # simulate umap-learn missing
    visualize_corpus(provider_name="hash", out_prefix=str(tmp_path / "m"), method="umap")
    out = capsys.readouterr().out
    assert 'pip install "embeddings-playground[umap]"' in out  # not eaten as rich markup
    assert "with PCA" in out
