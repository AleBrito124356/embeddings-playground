"""The bundled eval set is what it claims to be.

"paraphrase" queries must share no content word -- and no 5-letter word stem
-- with the document that answers them, so neither BM25 nor subword hashing
can solve them by string matching. "lexical" queries must share at least one.
"""

from __future__ import annotations

from collections import Counter

import pytest

from embeddings_playground.corpus import load_corpus, load_eval
from embeddings_playground.lexical import content_words

DOCS = {d.id: d for d in load_corpus()}
QUERIES = load_eval(documents=list(DOCS.values()))


def _stem_clashes(a, b):
    return {(x, y) for x in a for y in b if len(x) >= 5 and len(y) >= 5 and x[:5] == y[:5]}


def test_every_query_is_tagged():
    kinds = Counter(q.kind for q in QUERIES)
    assert set(kinds) == {"lexical", "paraphrase"}
    assert kinds["paraphrase"] >= 16
    assert len({q.id for q in QUERIES}) == len(QUERIES)


@pytest.mark.parametrize("query", [q for q in QUERIES if q.kind == "paraphrase"], ids=lambda q: q.id)
def test_paraphrase_queries_share_no_content_word(query):
    words = set(content_words(query.text))
    for doc_id in query.relevant:
        doc_words = set(content_words(DOCS[doc_id].text))
        assert not words & doc_words, f"{query.id} shares {words & doc_words} with {doc_id}"
        assert not _stem_clashes(words, doc_words), f"{query.id} shares a stem with {doc_id}"


@pytest.mark.parametrize("query", [q for q in QUERIES if q.kind == "lexical"], ids=lambda q: q.id)
def test_lexical_queries_share_a_content_word(query):
    words = set(content_words(query.text))
    assert any(words & set(content_words(DOCS[d].text)) for d in query.relevant)
