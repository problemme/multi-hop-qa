"""These tests check that the retrieval module works and has not been broken by a change.

Run them from the repo root:

    PYTHONPATH=src pytest -q tests/test_retrieval.py

The first group uses a tiny made-up corpus, so it runs anywhere in under a second.
The second group checks the real indexes. It only runs if RETRIEVAL_INDEX_ROOT
points at the indexes folder, for example the one on the shared Drive.
Without it, those tests are skipped, not failed.
"""
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from retrieval.bm25 import BM25Index
from retrieval.build import DEFAULTS, build_one
from retrieval.prepare import _parse_meqa_step, _split_answers, chunk_words
from retrieval.retriever import Retriever
from retrieval.text import tokenize

# A tiny corpus where we know the right answers.
# d:d and d:e are identical on purpose, to test how ties are ordered.
DOCS = [
    {"doc_id": "d:c", "title": "The Prince and Me", "text": "A 2004 film directed by Martha Coolidge.", "source": "t", "meta": {}},
    {"doc_id": "d:a", "title": "Kam Heskin", "text": "Kam Heskin played Paige Morgan in The Prince and Me.", "source": "t", "meta": {}},
    {"doc_id": "d:b", "title": "Stanley Park", "text": "A park in Blackpool designed by Thomas Mawson.", "source": "t", "meta": {}},
    {"doc_id": "d:d", "title": "Duplicate", "text": "identical words here", "source": "t", "meta": {}},
    {"doc_id": "d:e", "title": "Duplicate", "text": "identical words here", "source": "t", "meta": {}},
]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    out = tmp_path_factory.mktemp("idx") / "toy"
    build_one("toy", DOCS, [], {}, out, {}, DEFAULTS)
    return Retriever(out, log_calls=True)


def _reference_bm25(docs_tokens, q, k1=1.2, b=0.75):
    # The BM25 formula written out the slow, obvious way.
    # Our fast version in bm25.py must give exactly the same numbers.
    n = len(docs_tokens)
    avgdl = sum(map(len, docs_tokens)) / n
    df = Counter(t for d in docs_tokens for t in set(d))
    out = []
    for d in docs_tokens:
        tf, s = Counter(d), 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return np.array(out)


def test_bm25_matches_reference():
    toks = [tokenize(d["title"] + " " + d["text"]) for d in DOCS]
    idx = BM25Index.build(toks)
    # The last query matches nothing, so every score should be zero.
    for q in ["prince me film", "park blackpool blackpool", "nothing matches xyz"]:
        qt = tokenize(q)
        np.testing.assert_allclose(idx.scores(qt), _reference_bm25(toks, qt), rtol=1e-9)


def test_schema_and_topk(toy):
    hits = toy.retrieve("Who directed The Prince and Me?", top_k=2)
    assert len(hits) == 2
    # These four fields are required by docs/interfaces.md.
    assert {"passage_id", "document_id", "text", "retrieval_score"} <= hits[0].keys()
    # Only d:c contains "directed", so it must come first.
    assert hits[0]["passage_id"] == "d:c"
    assert [h["rank"] for h in hits] == [1, 2]
    assert hits[0]["retrieval_score"] >= hits[1]["retrieval_score"]
    assert toy.retrieve("anything", top_k=0) == []


def test_deterministic_tiebreak(toy):
    # Equal scores must come back in id order, and the same every time.
    hits = toy.retrieve("identical words", top_k=2)
    assert [h["passage_id"] for h in hits] == ["d:d", "d:e"]
    assert hits == toy.retrieve("identical words", top_k=2)


def test_restrict_to_and_counter(toy):
    # With restrict_to, nothing outside the given list may come back.
    toy.reset_counters()
    hits = toy.retrieve("Prince", top_k=5, restrict_to=["d:b", "d:a"])
    assert {h["passage_id"] for h in hits} <= {"d:a", "d:b"}
    assert toy.n_calls == 1 and toy.call_log[0]["restricted"]


def test_meqa_parsing():
    # The "@675" part must be removed from the answer.
    s = _parse_meqa_step("What event is before #1 has a Participant? consorted@675")
    assert s["question"].endswith("?") and s["answer"] == "consorted"
    assert _split_answers("port, USS Cole") == ["port", "USS Cole"]
    assert _split_answers([]) == [] and _split_answers("") == []
    # 250 words in windows of 100 every 50 words. The last window must reach the end.
    ch = chunk_words(" ".join(map(str, range(250))), 100, 50)
    assert [c[0] for c in ch] == [0, 50, 100, 150]
    assert ch[-1][1].split()[-1] == "249"


# ---------- Tests on the real indexes. Skipped unless RETRIEVAL_INDEX_ROOT is set. ----------
ROOT = os.environ.get("RETRIEVAL_INDEX_ROOT")
needs_index = pytest.mark.skipif(not ROOT, reason="set RETRIEVAL_INDEX_ROOT to a built index root")


@needs_index
@pytest.mark.parametrize("ds", ["morehopqa", "meqa"])
def test_index_integrity(ds):
    # The index, the passage file and the manifest must agree, and every id must be unique.
    r = Retriever(Path(ROOT) / ds)
    assert len(r.passages) == r.bm25.n_docs == r.manifest["n_passages"]
    assert len(set(r.doc_ids)) == len(r.doc_ids)
    qs = [json.loads(l) for l in open(Path(ROOT) / ds / "questions.jsonl")]
    assert len({q["qid"] for q in qs}) == len(qs)
    # Spot check that no question text ended up inside the corpus.
    text = " ".join(p["text"] for p in r.passages[:200]).lower()
    assert sum(q["question"].lower() in text for q in qs[:200]) == 0


@needs_index
def test_morehopqa_known_hop():
    # A real hop question. Its Wikipedia page must be in the top 5.
    r = Retriever(Path(ROOT) / "morehopqa")
    hits = r.retrieve("The Prince and Me is directed by who?", top_k=5)
    assert any(h["title"] == "The Prince and Me" for h in hits)
    assert hits[0]["document_id"].startswith("morehopqa:")


@needs_index
@pytest.mark.parametrize("ds", ["morehopqa", "meqa"])
def test_gold_free_question_view(ds):
    # The default question view must not contain any gold field.
    from retrieval import load_questions
    plain = load_questions(ds, ROOT)
    gold = load_questions(ds, ROOT, with_gold=True)
    assert len(plain) == len(gold)
    assert not any(k in plain[0] for k in ("answer", "answers", "hops", "gold_doc_ids"))
    assert "answer" in gold[0] and "question" in plain[0]
