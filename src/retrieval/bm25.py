"""This file implements BM25 scoring, and saving and loading the index.

BM25 gives each passage a score for a query.
A passage scores higher when it contains the query words often,
when those words are rare in the whole corpus, and when the passage is not very long.

We wrote our own short version instead of using a library.
Our corpora are small, so speed is not a problem.
Writing it ourselves means every detail is fixed and easy to explain in the report.
The formula is the same one Lucene and Elasticsearch use.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse


class BM25Index:
    def __init__(self, weights: sparse.csc_matrix, vocab: dict[str, int], k1: float, b: float):
        # weights[d, t] is how much word t contributes to the score of passage d.
        # We compute it once when building, so a query only needs to add numbers up.
        self.weights = weights
        self.vocab = vocab          # word -> column number in weights
        self.k1, self.b = k1, b

    @property
    def n_docs(self) -> int:
        return self.weights.shape[0]

    @classmethod
    def build(cls, docs_tokens: list[list[str]], k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        """Build the index from passages that are already split into words.

        k1 and b are the two standard BM25 settings. 1.2 and 0.75 are the usual defaults.
        k1 controls how fast repeating a word stops helping. A bigger k1 rewards repeats more.
        b controls how much long passages are penalized. 0 means no penalty, 1 means full penalty.
        """
        vocab: dict[str, int] = {}
        rows, cols, tfs = [], [], []
        doc_len = np.zeros(len(docs_tokens), dtype=np.float64)
        for i, toks in enumerate(docs_tokens):
            doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                j = vocab.setdefault(term, len(vocab))
                rows.append(i); cols.append(j); tfs.append(tf)
        n_docs, n_terms = len(docs_tokens), len(vocab)
        rows, cols = np.asarray(rows), np.asarray(cols)
        tfs = np.asarray(tfs, dtype=np.float64)

        # df is how many passages contain each word. Rare words get a high idf.
        df = np.bincount(cols, minlength=n_terms).astype(np.float64)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))

        # Longer passages than average get their word counts scaled down.
        avgdl = doc_len.mean() if n_docs else 1.0
        norm = k1 * (1 - b + b * doc_len[rows] / avgdl)
        w = idf[cols] * tfs * (k1 + 1) / (tfs + norm)
        weights = sparse.csc_matrix((w, (rows, cols)), shape=(n_docs, n_terms))
        return cls(weights, vocab, k1, b)

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        """Score every passage for a query. Returns one number per passage."""
        # Words the corpus has never seen are skipped.
        # A word repeated in the query counts once per repeat.
        cols = [self.vocab[t] for t in query_tokens if t in self.vocab]
        if not cols:
            return np.zeros(self.n_docs)
        counts = Counter(cols)
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        mult = np.fromiter(counts.values(), dtype=np.float64)
        return np.asarray(self.weights[:, idx] @ mult).ravel()

    # Saving uses plain npz and json files instead of pickle.
    # They are safe to open and still readable if the code changes later.
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_weights.npz", self.weights.tocsc())
        (directory / "bm25_vocab.json").write_text(json.dumps(self.vocab))
        (directory / "bm25_params.json").write_text(json.dumps({"k1": self.k1, "b": self.b}))

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        directory = Path(directory)
        weights = sparse.load_npz(directory / "bm25_weights.npz").tocsc()
        vocab = json.loads((directory / "bm25_vocab.json").read_text())
        params = json.loads((directory / "bm25_params.json").read_text())
        return cls(weights, vocab, params["k1"], params["b"])
