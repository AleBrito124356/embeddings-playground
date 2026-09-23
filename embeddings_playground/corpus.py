"""Documents and retrieval eval sets: the bundled ones, or your own.

Bring-your-own data is first class. :func:`load_documents` reads ``.json``,
``.jsonl``/``.ndjson`` and ``.csv``/``.tsv`` with a configurable text column,
optional id column (ids are generated when absent) and optional label column
(unlabeled corpora work everywhere; labels only unlock the extra scores).
:func:`load_eval` reads the same formats for query sets and checks that every
relevant id exists in the corpus.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .errors import DataError

_HERE = os.path.dirname(os.path.abspath(__file__))
# The bundled datasets ship inside the package (package-data), so they are
# found both from a git checkout and from a `pip install`.
DATA_DIR = os.path.join(_HERE, "data")

CORPUS_PATH = os.path.join(DATA_DIR, "corpus.json")
EVAL_PATH = os.path.join(DATA_DIR, "eval.json")
DEDUP_SAMPLE_PATH = os.path.join(DATA_DIR, "dedup_sample.csv")

_JSON_EXT = {".json"}
_JSONL_EXT = {".jsonl", ".ndjson"}
_CSV_EXT = {".csv", ".tsv"}


@dataclass(frozen=True)
class Document:
    """A single document. ``label`` is optional (``None`` for unlabeled data)."""

    id: str
    text: str
    label: Optional[str] = None


@dataclass(frozen=True)
class EvalQuery:
    """A retrieval eval query, the ids of the documents that answer it, and an
    optional ``kind`` tag (e.g. ``lexical`` / ``paraphrase``) for slicing."""

    id: str
    text: str
    relevant: List[str]
    kind: Optional[str] = None


# ---------------------------------------------------------------------------
# Raw record readers
# ---------------------------------------------------------------------------


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def _read_records(path: str, envelope_keys: Sequence[str]) -> List[Any]:
    """Read a JSON/JSONL/CSV file into a list of records (dicts or strings)."""
    if not os.path.isfile(path):
        raise DataError(f"File not found: {path}")
    ext = _ext(path)
    if ext not in _JSON_EXT | _JSONL_EXT | _CSV_EXT:
        raise DataError(
            f"{path}: unsupported file type '{ext or '(none)'}'. "
            "Use .json, .jsonl, .ndjson, .csv or .tsv."
        )
    try:
        if ext in _JSON_EXT:
            with open(path, "r", encoding="utf-8-sig") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                for key in envelope_keys:
                    if key in raw:
                        raw = raw[key]
                        break
                else:
                    raise DataError(
                        f"{path}: expected a JSON list, or an object with one of the keys "
                        f"{list(envelope_keys)}; found keys {sorted(raw)[:10]}."
                    )
            if not isinstance(raw, list):
                raise DataError(f"{path}: expected a JSON list of records.")
            return raw
        if ext in _JSONL_EXT:
            records = []
            with open(path, "r", encoding="utf-8-sig") as fh:
                for lineno, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except ValueError as exc:
                        raise DataError(f"{path}:{lineno}: invalid JSON ({exc}).") from exc
            return records
        delimiter = "\t" if ext == ".tsv" else ","
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if not reader.fieldnames:
                raise DataError(f"{path}: the file has no header row.")
            return [dict(row) for row in reader]
    except DataError:
        raise
    except ValueError as exc:
        raise DataError(f"{path}: could not parse file ({exc}).") from exc
    except OSError as exc:
        raise DataError(f"{path}: could not read file ({exc}).") from exc


def _columns(records: Sequence[Any]) -> List[str]:
    seen: Dict[str, None] = {}
    for rec in records:
        if isinstance(rec, dict):
            for key in rec:
                if key is not None:
                    seen.setdefault(str(key), None)
    return list(seen)


def _require_column(records: Sequence[Any], column: str, path: str, role: str) -> None:
    cols = _columns(records)
    if column not in cols:
        raise DataError(
            f"{path}: {role} column '{column}' not found. Available columns: {cols}."
        )


def _clean(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def load_documents(
    path: str,
    text_column: str = "text",
    id_column: Optional[str] = None,
    label_column: Optional[str] = None,
) -> List[Document]:
    """Load documents from ``.json``, ``.jsonl``/``.ndjson`` or ``.csv``/``.tsv``.

    * ``text_column`` must exist and be non-empty on every record.
    * ``id_column``: when ``None``, an ``id`` column is used if every record has
      one, otherwise ids ``doc-0001``, ``doc-0002``... are generated.
    * ``label_column``: when ``None``, a ``label`` column is used if present;
      records without a label get ``label=None``. Labels are optional.

    A JSON file may also be a plain list of strings (auto ids, no labels).
    """
    records = _read_records(path, envelope_keys=("documents", "docs", "data"))
    if not records:
        raise DataError(f"{path}: no documents found.")

    if all(isinstance(r, str) for r in records):
        if id_column or label_column:
            raise DataError(f"{path}: a list of strings has no id/label columns.")
        records = [{text_column: r} for r in records]
    if not all(isinstance(r, dict) for r in records):
        raise DataError(f"{path}: every record must be an object (or every one a string).")

    _require_column(records, text_column, path, "text")
    if id_column is not None:
        _require_column(records, id_column, path, "id")
    elif all(_clean(r.get("id")) for r in records):
        id_column = "id"
    if label_column is not None:
        _require_column(records, label_column, path, "label")
    elif "label" in _columns(records):
        label_column = "label"

    width = max(4, len(str(len(records))))
    docs: List[Document] = []
    for i, rec in enumerate(records, start=1):
        text = _clean(rec.get(text_column))
        if text is None:
            raise DataError(
                f"{path}: record {i} has an empty '{text_column}'. Remove it or fill it in."
            )
        if id_column is not None:
            doc_id = _clean(rec.get(id_column))
            if doc_id is None:
                raise DataError(f"{path}: record {i} has an empty '{id_column}'.")
        else:
            doc_id = f"doc-{i:0{width}d}"
        label = _clean(rec.get(label_column)) if label_column else None
        docs.append(Document(id=doc_id, text=text, label=label))

    _check_unique_ids(docs, path)
    return docs


def _check_unique_ids(docs: Sequence[Document], path: str) -> None:
    seen: Dict[str, int] = {}
    for d in docs:
        seen[d.id] = seen.get(d.id, 0) + 1
    dupes = [k for k, v in seen.items() if v > 1]
    if dupes:
        more = " ..." if len(dupes) > 5 else ""
        raise DataError(f"{path}: duplicate document ids: {dupes[:5]}{more}")


def load_corpus(path: Optional[str] = None) -> List[Document]:
    """Load the bundled corpus, or any document file (see :func:`load_documents`)."""
    return load_documents(path or CORPUS_PATH)


def has_labels(documents: Iterable[Document]) -> bool:
    """True when every document carries a label."""
    docs = list(documents)
    return bool(docs) and all(d.label for d in docs)


def labels_of(documents: List[Document]) -> List[Optional[str]]:
    """Convenience: the label of every document, in order."""
    return [d.label for d in documents]


# ---------------------------------------------------------------------------
# Eval sets
# ---------------------------------------------------------------------------


def _split_relevant(value: Any) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if value is None:
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def load_eval(
    path: Optional[str] = None, documents: Optional[Sequence[Document]] = None
) -> List[EvalQuery]:
    """Load a retrieval eval set from ``.json``, ``.jsonl`` or ``.csv``.

    Each record needs ``text`` (or ``query``) and ``relevant`` -- a list in
    JSON, or ``;``-separated ids in CSV. ``id`` and ``kind`` are optional.
    When ``documents`` is given, every relevant id must exist in it.
    """
    path = path or EVAL_PATH
    records = _read_records(path, envelope_keys=("queries", "eval", "data"))
    if not records:
        raise DataError(f"{path}: no eval queries found.")

    width = max(2, len(str(len(records))))
    queries: List[EvalQuery] = []
    for i, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            raise DataError(f"{path}: eval record {i} must be an object.")
        text = _clean(rec.get("text")) or _clean(rec.get("query"))
        if text is None:
            raise DataError(f"{path}: eval record {i} needs a 'text' (or 'query') field.")
        relevant = _split_relevant(rec.get("relevant"))
        if not relevant:
            raise DataError(
                f"{path}: eval record {i} has no 'relevant' ids "
                "(use a JSON list, or ';'-separated ids in CSV)."
            )
        qid = _clean(rec.get("id")) or f"q{i:0{width}d}"
        kind = _clean(rec.get("kind"))
        queries.append(EvalQuery(id=qid, text=text, relevant=relevant, kind=kind))

    ids = [q.id for q in queries]
    if len(ids) != len(set(ids)):
        raise DataError(f"{path}: duplicate query ids.")
    if documents is not None:
        validate_eval(queries, documents, path)
    return queries


def validate_eval(
    queries: Sequence[EvalQuery], documents: Sequence[Document], source: str = "eval set"
) -> None:
    """Raise :class:`DataError` if any relevant id is not a document id."""
    known = {d.id for d in documents}
    problems = [
        f"{q.id} -> {', '.join(r for r in q.relevant if r not in known)}"
        for q in queries
        if any(r not in known for r in q.relevant)
    ]
    if problems:
        shown = "; ".join(problems[:5]) + (" ..." if len(problems) > 5 else "")
        noun = "query points" if len(problems) == 1 else "queries point"
        raise DataError(
            f"{source}: {len(problems)} {noun} at document ids that are not in the corpus: "
            f"{shown}. Pass the matching --eval for your --corpus (or fix the ids)."
        )
