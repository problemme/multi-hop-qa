"""This file is what other modules call to search. It loads a built index and answers queries.

retrieve() returns passages in the format agreed in docs/interfaces.md.
Each passage has passage_id, document_id, text and retrieval_score.
It also has title, rank, source and meta. Those are extras and safe to ignore.

document_id tells you which source a passage came from.
For MoreHopQA it is the Wikipedia title. For MEQA it is the article id,
so all chunks cut from one article share it. For MPR each statement is its own document.

MPR has one index per user. Use retriever_for(question, index_root) to open the right one.

Results are always the same for the same query. Ties are broken by passage_id.
Every call is counted, so evaluation can report how many retrievals each question used.

load_questions() gives the questions. By default it removes the gold answers,
so the generator and verifier cannot see them by accident.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .bm25 import BM25Index
from .prepare import read_jsonl
from .text import TOKENIZER_VERSION, tokenize


class Retriever:
    def __init__(self, index_dir: Path, log_calls: bool = False):
        """Open one dataset's index.

        log_calls is optional and off by default.
        Turn it on to keep every query and its results, which helps when debugging.
        """
        self.index_dir = Path(index_dir)
        self.manifest = json.loads((self.index_dir / "manifest.json").read_text())

        # Stop early if the index was built with different word-splitting rules.
        # Otherwise the scores would be quietly wrong.
        if self.manifest["tokenizer_version"] != TOKENIZER_VERSION:
            raise RuntimeError(
                f"Index built with tokenizer {self.manifest['tokenizer_version']}, code has "
                f"{TOKENIZER_VERSION}. Rebuild the index (python -m retrieval.build)."
            )
        self.remove_stopwords = self.manifest["remove_stopwords"]
        self.bm25 = BM25Index.load(self.index_dir)
        self.passages = read_jsonl(self.index_dir / "passages.jsonl")
        self.doc_ids = np.array([p["doc_id"] for p in self.passages])
        self._pos = {d: i for i, d in enumerate(self.doc_ids)}

        # Each passage's place in alphabetical order of its id. Used to break score ties.
        self._tiebreak = np.argsort(np.argsort(self.doc_ids, kind="stable"), kind="stable")

        self.n_calls = 0
        self.log_calls = log_calls
        self.call_log: list[dict] = []

    @property
    def dataset(self) -> str:
        return self.manifest["dataset"]

    @property
    def version(self) -> str:
        """The index version. Record it with every experiment run."""
        return self.manifest["index_version"]

    def retrieve(self, query: str, top_k: int = 5, restrict_to: list[str] | None = None,
                 tag: str | None = None) -> list[dict]:
        """Return the top_k best passages for the query.

        top_k is 5 by default, as in the proposal.
        The matched-retrieval control can ask for more.

        restrict_to is optional. Give it a list of passage_ids to search only inside them.
        For example, pass a question's oracle_doc_ids to search only its own article.
        Leave it out to search the whole corpus.

        tag is optional. It is a label, like the question id, saved in the call log.
        """
        if top_k <= 0:
            return []
        t0 = time.perf_counter()
        scores = self.bm25.scores(tokenize(query, self.remove_stopwords))

        # When restricted, every passage outside the list gets minus infinity, so it can never be picked.
        if restrict_to is not None:
            mask = np.full(len(scores), -np.inf)
            idx = [self._pos[d] for d in restrict_to if d in self._pos]
            mask[idx] = scores[idx]
            scores = mask

        # Highest score first. Equal scores go in id order, so results never change between runs.
        order = np.lexsort((self._tiebreak, -scores))
        order = [i for i in order if np.isfinite(scores[i])][:top_k]
        results = []
        for rank, i in enumerate(order, 1):
            p = self.passages[i]
            results.append({
                "passage_id": p["doc_id"],
                "document_id": _document_id(p),
                "text": p["text"],
                "retrieval_score": float(scores[i]),
                "title": p["title"], "rank": rank, "source": p["source"], "meta": p["meta"],
            })

        # Count the call. Run.retrieval_calls in interfaces.md comes from this number.
        self.n_calls += 1
        if self.log_calls:
            self.call_log.append({
                "tag": tag, "query": query, "top_k": top_k, "restricted": restrict_to is not None,
                "passage_ids": [r["passage_id"] for r in results],
                "latency_ms": round(1000 * (time.perf_counter() - t0), 3),
            })
        return results

    def get(self, passage_id: str) -> dict:
        """Look up one passage by its id. On disk the id is stored as doc_id."""
        return self.passages[self._pos[passage_id]]

    def reset_counters(self) -> None:
        """Set the call count back to zero. Call it before each new question."""
        self.n_calls = 0
        self.call_log = []


def _document_id(p: dict) -> str:
    if p["source"] == "mpr":
        return p["doc_id"]
    if p["source"] == "meqa":
        return f"meqa:{p['meta']['article_id']}"
    return f"{p['source']}:{p['meta'].get('wiki_title', p['title'])}"


# Fields the generator and verifier must not see.
# The answers are obvious. The types and flags are hidden too,
# because they reveal what operation is needed or that the answer is empty.
# For MPR the hop count is hidden as well, because it tells the model how many steps to take.
GOLD_FIELDS = ("answer", "answers", "hops", "gold_doc_ids", "gold_article_id",
               "answer_type", "reasoning_type", "flags",
               "answer_value", "answer_unit", "n_hops", "gold_evidence_text")


def load_questions(dataset: str, index_root: str | Path, split: str | None = None,
                   with_gold: bool = False, n_hops: list[int] | None = None,
                   users: list[int] | None = None) -> list[dict]:
    """Load the questions of one dataset.

    split is optional. Give "train", "dev" or "test" to keep only that part.
    MPR uses "dev", "test" and "spare".
    with_gold is off by default, which removes all gold fields.
    That is the version the generator and verifier should use.
    Only evaluation code should turn it on.

    For MPR, dataset can be "mpr" to get every built user, or "mpr_u0" for one user.
    users is optional and keeps only those MPR users, for example [0, 1, 2].
    n_hops is optional and keeps only those hop counts, for example [3, 4, 5].
    The filter runs before gold fields are removed, so it works in the gold-free view too.
    """
    root = Path(index_root)
    if dataset == "mpr":
        dirs = sorted(root.glob("mpr_u*"), key=lambda d: int(d.name[5:]))
        if users is not None:
            dirs = [d for d in dirs if int(d.name[5:]) in set(users)]
    else:
        dirs = [root / dataset]
    qs = [q for d in dirs for q in read_jsonl(d / "questions.jsonl")]
    if split is not None:
        qs = [q for q in qs if q["split"] == split]
    if users is not None:
        qs = [q for q in qs if q.get("user") in set(users)]
    if n_hops is not None:
        qs = [q for q in qs if q.get("n_hops") in set(n_hops)]
    if not with_gold:
        qs = [{k: v for k, v in q.items() if k not in GOLD_FIELDS} for q in qs]
    return qs


# Loaded indexes are kept here, so asking twice does not read the files twice.
_CACHE: dict[tuple[str, str], Retriever] = {}


def load_retriever(dataset: str, index_root: str | Path, log_calls: bool = False) -> Retriever:
    """Open one index from the indexes folder: "morehopqa", "meqa", or an MPR user like "mpr_u0"."""
    key = (dataset, str(Path(index_root).resolve()))
    if key not in _CACHE:
        _CACHE[key] = Retriever(Path(index_root) / dataset, log_calls=log_calls)
    return _CACHE[key]


def retriever_for(question: dict, index_root: str | Path, log_calls: bool = False) -> Retriever:
    """Open the index this question should search.

    MPR questions carry a "corpus" field like "mpr_u3", because every user has their own index.
    MoreHopQA and MEQA questions have no such field, so their dataset name is used.
    So the same line of code works for all three datasets.
    """
    return load_retriever(question.get("corpus", question["dataset"]), index_root, log_calls)
