"""A small, dependency-free BM25 ranker used as the lexical search baseline.

BM25 scores documents by term frequency and inverse document frequency, with
saturation and length normalization. It has no idea about meaning -- it only
matches words -- which is exactly why it is a useful contrast to embeddings.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Optional, Sequence, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A compact English function-word list. Used to strip non-content words for
# keyword cluster labels (c-TF-IDF), for the offline ``hash`` embedding, and by
# the eval-set test that proves the "paraphrase" queries share no content word
# with their answer. BM25 itself deliberately keeps every token -- it is the
# literal-matching baseline.
STOPWORDS = frozenset(
    """
    a about above after again against all almost also am an and any are as at be
    because been before being below between both but by can cannot could did do
    does doing done down during each either else enough etc even ever every few
    for from further get gets got had has have having he her here hers herself
    him himself his how however i if in into is it its itself just least less
    let like lot made make makes many may me might more most much must my myself
    need needs no nor not now of off often on once one only or other others our
    ours ourselves out over own per please quite rather really s same see seem seems
    several shall she should since so some something still such t than that the
    thank thanks their theirs them themselves then there these they this those though through
    thus to too under until up upon us use used uses using very via was way we
    well were what whatever when where whether which while who whom whose why
    will with within without would yet you your yours yourself yourselves
    """.split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase and split into alphanumeric word tokens."""
    return _TOKEN_RE.findall(text.lower())


def content_words(text: str, stopwords: Optional[frozenset] = None) -> List[str]:
    """Tokens of ``text`` minus stopwords and 1-character tokens, in order."""
    stop = STOPWORDS if stopwords is None else stopwords
    return [t for t in tokenize(text) if len(t) > 1 and t not in stop]


class BM25:
    """Okapi BM25 over a fixed corpus of pre-tokenized documents."""

    def __init__(
        self,
        corpus_tokens: Sequence[Sequence[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [list(d) for d in corpus_tokens]
        self.n_docs = len(self.docs)
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.term_freqs = [Counter(d) for d in self.docs]

        doc_freq: Counter = Counter()
        for doc in self.docs:
            for term in set(doc):
                doc_freq[term] += 1
        # Standard BM25 idf with the +1 smoothing that keeps it non-negative.
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    @classmethod
    def from_texts(cls, texts: Sequence[str], **kwargs) -> "BM25":
        return cls([tokenize(t) for t in texts], **kwargs)

    def score(self, query_tokens: Sequence[str], index: int) -> float:
        """BM25 score of document ``index`` against the query tokens."""
        if self.avgdl == 0.0:
            return 0.0
        tf = self.term_freqs[index]
        dl = self.doc_len[index]
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def scores(self, query: str) -> List[float]:
        """BM25 score of every document for a raw query string."""
        query_tokens = tokenize(query)
        return [self.score(query_tokens, i) for i in range(self.n_docs)]

    def rank(self, query: str, k: int | None = None) -> List[Tuple[int, float]]:
        """Return (doc_index, score) pairs sorted by score, highest first."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return ranked[:k] if k is not None else ranked
