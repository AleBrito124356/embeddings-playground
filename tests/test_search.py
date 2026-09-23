"""Semantic search, the BM25 panel and rich-markup safety."""

from __future__ import annotations

from embeddings_playground.corpus import Document
from embeddings_playground.search import LexicalSearch, SemanticSearch, run_search
from tests.conftest import ArrayProvider

DOCS = [
    Document("a", "unit tests catch regressions", "programming"),
    Document("b", "comets grow tails", "space"),
    Document("c", "[bold]markup[/] in user text [/x]", None),
]
VECTORS = {
    "unit tests catch regressions": [1.0, 0.0, 0.0],
    "comets grow tails": [0.0, 1.0, 0.0],
    "[bold]markup[/] in user text [/x]": [0.0, 0.0, 1.0],
    "stop my code from breaking": [0.9, 0.1, 0.0],
}


def test_semantic_search_ranks_by_cosine():
    hits = SemanticSearch(ArrayProvider(VECTORS), DOCS).search("stop my code from breaking", k=2)
    assert [h.document.id for h in hits] == ["a", "b"]
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score > hits[1].score


def test_lexical_search_uses_literal_words():
    hits = LexicalSearch(DOCS).search("comets", k=3)
    assert hits[0].document.id == "b"


def test_run_search_hides_zero_score_bm25_rows(monkeypatch, capsys):
    import embeddings_playground.search as search_mod

    monkeypatch.setattr(search_mod, "get_provider", lambda *a, **k: ArrayProvider(VECTORS))
    semantic, lexical = run_search("stop my code from breaking", k=3, documents=DOCS)
    out = capsys.readouterr().out
    assert semantic[0].document.id == "a"
    assert lexical == []  # no document shares a word with the query
    assert "no document shares a single word with the query" in out


def test_run_search_prints_user_markup_literally(monkeypatch, capsys):
    import embeddings_playground.search as search_mod

    monkeypatch.setattr(search_mod, "get_provider", lambda *a, **k: ArrayProvider(VECTORS))
    # "[/x]" would make rich raise MarkupError if it were not escaped.
    run_search("stop my code from breaking", k=3, documents=DOCS, with_bm25=False)
    out = capsys.readouterr().out
    assert "[bold]markup[/] in user text [/x]" in out
    assert "-" in out  # unlabeled document shows a dash, not "None"


def test_run_search_with_hash_provider_end_to_end(capsys):
    semantic, lexical = run_search("the biggest volcano in the solar system", provider_name="hash", k=3)
    assert semantic[0].document.id == "space-03"
    assert lexical[0].document.id == "space-03"
