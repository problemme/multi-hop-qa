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
from retrieval.prepare import _parse_meqa_step, _split_answers, chunk_words, parse_mpr_answer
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


def test_mpr_answer_parsing():
    # Every answer format seen in the MPR release.
    assert parse_mpr_answer("0.15 (kg)") == {"value": 0.15, "unit": "kg", "type": "number"}
    assert parse_mpr_answer("2") == {"value": 2.0, "unit": None, "type": "number"}
    assert parse_mpr_answer("2023-09-30")["type"] == "date"
    assert parse_mpr_answer("5 kg (kg)")["unit"] == "kg"
    assert parse_mpr_answer("1/4000 (seconds)")["value"] == 1 / 4000
    assert parse_mpr_answer("3_000_000 (USD)")["value"] == 3_000_000
    assert parse_mpr_answer("12 unit") == {"value": 12.0, "unit": "unit", "type": "number"}
    # A broken answer from the release must not be read as the number 100.
    assert parse_mpr_answer("100-25600")["type"] == "text"


# A tiny made-up MPR user. MG000004 repeats MG000000, and one question has no text.
MPR_TOY = {
    "message": {
        "MG000000": "Karen contributes the SparkleWhirl Carousel toy.",
        "MG000002": "The weight of the SparkleWhirl Carousel toy is 1 kg.",
        "MG000004": "Karen contributes the SparkleWhirl Carousel toy.",
        "MG000006": "Bob works at Orion Labs.",
    },
    "qa": {
        "3": {
            "RC000000#03": {"question": "Karen gives a toy. What does it weigh minus 0.85 kg?",
                            "answer": "0.15 (kg)", "message": ["MG000004", "MG000002"], "fold_tag": 0},
            "RC000001#03": {"question": None, "answer": "2", "message": ["MG000006"], "fold_tag": 1},
        },
        "2": {
            "RC000000#02": {"question": "Where does Bob work?", "answer": "2023-01-01",
                            "message": ["MG000006"], "fold_tag": 1},
        },
    },
}


@pytest.fixture(scope="module")
def mpr_root(tmp_path_factory):
    from retrieval.prepare import prepare_mpr
    raw = tmp_path_factory.mktemp("mpr_raw") / "question_answer_7.json"
    raw.write_text(json.dumps(MPR_TOY))
    root = tmp_path_factory.mktemp("mpr_idx")
    p, q, s = prepare_mpr(raw, 7)
    build_one("mpr_u7", p, q, s, root / "mpr_u7", {}, DEFAULTS)
    return root, p, q, s


def test_mpr_prepare(mpr_root):
    root, passages, questions, stats = mpr_root
    # The repeated sentence is kept once, and the ids carry the user number.
    assert [p["doc_id"] for p in passages] == ["mpr:u7:MG000000", "mpr:u7:MG000002", "mpr:u7:MG000006"]
    assert passages[0]["meta"]["duplicate_message_ids"] == ["MG000004"]
    # The empty question is dropped and reported.
    assert stats["skipped_empty_questions"] == ["mpr:u7:RC000001#03"]
    q = next(q for q in questions if q["qid"] == "mpr:u7:RC000000#03")
    # Gold evidence that pointed at the dropped duplicate now points at the kept sentence.
    assert q["gold_doc_ids"] == ["mpr:u7:MG000000", "mpr:u7:MG000002"]
    assert q["split"] == "dev" and q["corpus"] == "mpr_u7" and q["n_hops"] == 3
    assert q["answer_value"] == 0.15 and q["answer_unit"] == "kg"


def test_mpr_loading_and_recall(mpr_root):
    from retrieval import load_questions, retriever_for
    from retrieval.evaluate import evidence_recall
    root = mpr_root[0]
    # The gold-free view hides answers, evidence and the hop count, but filters still work.
    plain = load_questions("mpr", root, n_hops=[3])
    assert [q["qid"] for q in plain] == ["mpr:u7:RC000000#03"]
    assert not any(k in plain[0] for k in ("answer", "answer_value", "gold_doc_ids", "n_hops",
                                           "gold_evidence_text"))
    assert load_questions("mpr", root, users=[0]) == []
    # retriever_for opens this user's index, and the right toy comes back first.
    r = retriever_for(plain[0], root)
    hits = r.retrieve("What toy does Karen contribute?", top_k=1)
    assert r.dataset == "mpr_u7" and hits[0]["passage_id"] == "mpr:u7:MG000000"
    assert hits[0]["document_id"] == "mpr:u7:MG000000"
    # One of the two gold sentences was found, so recall is one half.
    gold = load_questions("mpr", root, n_hops=[3], with_gold=True)[0]
    assert evidence_recall([h["passage_id"] for h in hits], gold) == 0.5
    assert evidence_recall([], {"gold_doc_ids": []}) is None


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


needs_mpr = pytest.mark.skipif(not ROOT or not (Path(ROOT or ".") / "mpr_u0").exists(),
                               reason="set RETRIEVAL_INDEX_ROOT to an index root with MPR built")


@needs_mpr
def test_mpr_index_integrity():
    # Kept passages plus merged duplicates must add up to every statement in the user file.
    r = Retriever(Path(ROOT) / "mpr_u0")
    st = r.manifest["stats"]
    assert len(r.passages) == r.bm25.n_docs == st["n_passages"]
    assert st["n_passages"] + st["n_duplicate_statements_merged"] == st["n_statements"]
    assert st["evidence_ids_not_in_corpus"] == 0
    qs = [json.loads(l) for l in open(Path(ROOT) / "mpr_u0" / "questions.jsonl")]
    assert len({q["qid"] for q in qs}) == len(qs)
    assert all(set(q["gold_doc_ids"]) <= set(r.doc_ids) for q in qs)


@needs_mpr
def test_mpr_known_question():
    # The first 3-hop question of user 0. Its two evidence sentences, searched one at a time
    # with the right words, must each come back first.
    r = Retriever(Path(ROOT) / "mpr_u0")
    assert r.retrieve("Karen contributes toy", top_k=1)[0]["text"] == \
        "Karen contributes the SparkleWhirl Carousel toy."
    assert "1 kg" in r.retrieve("weight of the SparkleWhirl Carousel toy", top_k=1)[0]["text"]
