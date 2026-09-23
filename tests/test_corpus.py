"""Bring-your-own data: document and eval loaders for JSON, JSONL and CSV."""

from __future__ import annotations

import csv
import json
import os

import pytest

from embeddings_playground.corpus import (
    CORPUS_PATH,
    Document,
    EvalQuery,
    has_labels,
    load_corpus,
    load_documents,
    load_eval,
)
from embeddings_playground.errors import DataError, EmbeddingsPlaygroundError

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

DOCS = [
    {"id": "a", "text": "Alpha text about rockets.", "label": "space"},
    {"id": "b", "text": "Beta text about bread.", "label": "cooking"},
    {"id": "c", "text": "Gamma text about bonds.", "label": "finance"},
]


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return str(path)


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return str(path)


def _write_csv(path, rows, fieldnames=None):
    fieldnames = fieldnames or list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


EXPECTED = [Document(id=d["id"], text=d["text"], label=d["label"]) for d in DOCS]


def test_json_round_trip(tmp_path):
    assert load_documents(_write_json(tmp_path / "c.json", DOCS)) == EXPECTED


def test_json_envelope_round_trip(tmp_path):
    path = _write_json(tmp_path / "c.json", {"documents": DOCS})
    assert load_documents(path) == EXPECTED


def test_jsonl_round_trip(tmp_path):
    assert load_documents(_write_jsonl(tmp_path / "c.jsonl", DOCS)) == EXPECTED


def test_csv_round_trip(tmp_path):
    assert load_documents(_write_csv(tmp_path / "c.csv", DOCS)) == EXPECTED


def test_custom_columns_and_generated_ids(tmp_path):
    rows = [{"body": "first ticket", "team": "billing"}, {"body": "second ticket", "team": ""}]
    path = _write_csv(tmp_path / "t.csv", rows)
    docs = load_documents(path, text_column="body", label_column="team")
    assert [d.id for d in docs] == ["doc-0001", "doc-0002"]
    assert docs[0].label == "billing"
    assert docs[1].label is None  # empty label cell -> unlabeled document
    assert not has_labels(docs)


def test_explicit_id_column(tmp_path):
    rows = [{"ticket": "T-1", "text": "x"}, {"ticket": "T-2", "text": "y"}]
    docs = load_documents(_write_csv(tmp_path / "t.csv", rows), id_column="ticket")
    assert [d.id for d in docs] == ["T-1", "T-2"]


def test_plain_list_of_strings(tmp_path):
    docs = load_documents(_write_json(tmp_path / "s.json", ["one", "two"]))
    assert [(d.id, d.text, d.label) for d in docs] == [
        ("doc-0001", "one", None),
        ("doc-0002", "two", None),
    ]


def test_missing_text_column_lists_available_columns(tmp_path):
    path = _write_csv(tmp_path / "c.csv", DOCS)
    with pytest.raises(DataError) as info:
        load_documents(path, text_column="body")
    message = str(info.value)
    assert "'body' not found" in message and "['id', 'text', 'label']" in message
    # DataError is part of the CLI's friendly-error family.
    assert isinstance(info.value, EmbeddingsPlaygroundError)


def test_missing_label_column_is_an_error_when_requested(tmp_path):
    path = _write_csv(tmp_path / "c.csv", DOCS)
    with pytest.raises(DataError, match="label column 'topic'"):
        load_documents(path, label_column="topic")


def test_empty_text_is_reported_with_its_record_number(tmp_path):
    rows = [{"id": "a", "text": "ok"}, {"id": "b", "text": "   "}]
    with pytest.raises(DataError, match="record 2 has an empty 'text'"):
        load_documents(_write_csv(tmp_path / "c.csv", rows))


def test_duplicate_ids_rejected(tmp_path):
    rows = [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]
    with pytest.raises(DataError, match="duplicate document ids"):
        load_documents(_write_json(tmp_path / "c.json", rows))


def test_missing_file_and_bad_extension(tmp_path):
    with pytest.raises(DataError, match="File not found"):
        load_documents(str(tmp_path / "nope.csv"))
    bad = tmp_path / "c.xlsx"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(DataError, match="unsupported file type"):
        load_documents(str(bad))


def test_invalid_jsonl_line_reports_line_number(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"text": "ok"}\n{broken\n', encoding="utf-8")
    with pytest.raises(DataError, match=r"c\.jsonl:2: invalid JSON"):
        load_documents(str(path))


def test_bundled_corpus_still_loads_with_labels():
    docs = load_corpus()
    assert len(docs) == 40 and has_labels(docs)
    assert load_corpus(CORPUS_PATH) == docs


def test_support_tickets_fixture_is_unlabeled():
    docs = load_documents(
        os.path.join(FIXTURES, "support_tickets.csv"), text_column="body", id_column="ticket_id"
    )
    assert len(docs) == 36
    assert docs[0].id == "T-1001"
    assert all(d.label is None for d in docs)


# --- eval sets ----------------------------------------------------------------


def test_eval_csv_with_semicolon_relevant_ids(tmp_path):
    rows = [
        {"id": "q1", "text": "rockets?", "relevant": "a", "kind": "lexical"},
        {"id": "q2", "text": "bread or bonds", "relevant": "b; c", "kind": ""},
    ]
    queries = load_eval(_write_csv(tmp_path / "e.csv", rows), documents=EXPECTED)
    assert queries == [
        EvalQuery(id="q1", text="rockets?", relevant=["a"], kind="lexical"),
        EvalQuery(id="q2", text="bread or bonds", relevant=["b", "c"], kind=None),
    ]


def test_eval_jsonl_query_alias_and_auto_ids(tmp_path):
    rows = [{"query": "rockets?", "relevant": ["a"]}, {"query": "bread", "relevant": ["b"]}]
    queries = load_eval(_write_jsonl(tmp_path / "e.jsonl", rows), documents=EXPECTED)
    assert [q.id for q in queries] == ["q01", "q02"]
    assert queries[0].text == "rockets?"


def test_eval_unknown_relevant_id_is_a_clear_error(tmp_path):
    rows = [{"id": "q1", "text": "x", "relevant": ["a", "zzz"]}]
    with pytest.raises(DataError) as info:
        load_eval(_write_json(tmp_path / "e.json", rows), documents=EXPECTED)
    assert "q1 -> zzz" in str(info.value)
    assert "--eval" in str(info.value)


def test_eval_record_without_relevant_ids(tmp_path):
    rows = [{"id": "q1", "text": "x", "relevant": ""}]
    with pytest.raises(DataError, match="no 'relevant' ids"):
        load_eval(_write_csv(tmp_path / "e.csv", rows))


def test_bundled_eval_matches_bundled_corpus():
    queries = load_eval(documents=load_corpus())
    assert len(queries) >= 14
