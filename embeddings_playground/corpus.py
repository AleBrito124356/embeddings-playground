"""Loading and representation of the bundled corpus and retrieval eval set."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
# The bundled datasets ship inside the package (package-data), so they are
# found both from a git checkout and from a `pip install`.
DATA_DIR = os.path.join(_HERE, "data")

CORPUS_PATH = os.path.join(DATA_DIR, "corpus.json")
EVAL_PATH = os.path.join(DATA_DIR, "eval.json")
DEDUP_SAMPLE_PATH = os.path.join(DATA_DIR, "dedup_sample.csv")


@dataclass(frozen=True)
class Document:
    """A single labeled document in the corpus."""

    id: str
    text: str
    label: str


@dataclass(frozen=True)
class EvalQuery:
    """A retrieval eval query and the ids of the documents that answer it."""

    id: str
    text: str
    relevant: List[str]


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_corpus(path: Optional[str] = None) -> List[Document]:
    """Load the corpus. Accepts a raw list or a {"documents": [...]} envelope."""
    raw = _read_json(path or CORPUS_PATH)
    if isinstance(raw, dict):
        raw = raw.get("documents", [])
    docs = [Document(id=d["id"], text=d["text"], label=d["label"]) for d in raw]
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Corpus contains duplicate document ids.")
    return docs


def load_eval(path: Optional[str] = None) -> List[EvalQuery]:
    """Load the labeled retrieval evaluation set."""
    raw = _read_json(path or EVAL_PATH)
    if isinstance(raw, dict):
        raw = raw.get("queries", [])
    return [
        EvalQuery(id=q["id"], text=q["text"], relevant=list(q["relevant"]))
        for q in raw
    ]


def labels_of(documents: List[Document]) -> List[str]:
    """Convenience: the label of every document, in order."""
    return [d.label for d in documents]
