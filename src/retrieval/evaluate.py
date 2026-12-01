"""This file checks how good the retrieval is, and whether any data leaks between splits.

Run it like this (from the repo root):

    PYTHONPATH=src python -m retrieval.evaluate --index-root /path/to/indexes

For MoreHopQA we know exactly which passage answers each hop, so we measure two numbers.
question_recall uses the whole question as the query, and asks how many gold passages show up.
hop_recall uses each gold sub-question as the query, and asks whether that hop's passage shows up.
hop_recall is the best case, as if the model split the question perfectly.

MEQA does not say which passage holds the answer, so we use two rougher numbers.
article_hit asks whether any result comes from the right article.
answer_in_topk asks whether the gold answer words appear in the results.
Questions with an empty answer are skipped for answer_in_topk.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .retriever import load_retriever
from .text import normalize


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def eval_morehopqa(r, ks, split=None):
    """Recall for MoreHopQA at each k in ks. split is optional and limits it to one split."""
    qs = [q for q in _questions(r) if split is None or q["split"] == split]
    out = {}
    for k in ks:
        q_rec, h_rec = [], []
        for q in qs:
            if q["gold_doc_ids"]:
                got = {x["passage_id"] for x in r.retrieve(q["question"], k)}
                q_rec.append(len(got & set(q["gold_doc_ids"])) / len(q["gold_doc_ids"]))
            # The last hop has no gold passage (it is a calculation), so it is skipped here.
            for h in q["hops"]:
                if h["gold_doc_ids"]:
                    got = {x["passage_id"] for x in r.retrieve(h["question"], k)}
                    h_rec.append(float(bool(got & set(h["gold_doc_ids"]))))
        out[k] = {"question_recall": _mean(q_rec), "hop_recall": _mean(h_rec),
                  "n_questions": len(q_rec), "n_hops": len(h_rec)}
    return out


def eval_meqa(r, ks, split=None):
    """Rough recall for MEQA at each k in ks, searching the whole corpus."""
    qs = [q for q in _questions(r) if split is None or q["split"] == split]
    out = {}
    for k in ks:
        art, ans = [], []
        for q in qs:
            res = r.retrieve(q["question"], k)
            art.append(float(any(x["meta"]["article_id"] == q["gold_article_id"] for x in res)))
            if q["answers"]:
                # Every item of a multi-item answer must appear somewhere in the results.
                blob = normalize(" ".join(x["text"] for x in res))
                ans.append(float(all(normalize(a) in blob for a in q["answers"])))
        out[k] = {"article_hit": _mean(art), "answer_in_topk": _mean(ans),
                  "n_questions": len(art), "n_with_answers": len(ans)}
    return out


def leakage_report(questions, assignment=None):
    """Check that no group of related questions is split across train/dev/test.

    assignment is optional. It is a dict from question id to split name.
    Use it to check a MoreHopQA dev/eval split made by the evaluation code.
    Without it, each question's own split field is used.
    """
    by_group = defaultdict(set)
    for q in questions:
        s = (assignment or {}).get(q["qid"], q["split"])
        if s is not None:
            by_group[q["group_id"]].add(s)
    crossing = {g: sorted(s) for g, s in by_group.items() if len(s) > 1}
    return {"n_groups": len(by_group), "groups_crossing_splits": len(crossing),
            "examples": dict(list(crossing.items())[:5])}


def _questions(r):
    # Evaluation needs the gold fields, so it reads the full question file directly.
    from .prepare import read_jsonl
    return read_jsonl(r.index_dir / "questions.jsonl")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-root", type=Path, required=True)
    # Which k values to report. Optional. 5 is the one used in the experiments.
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--split", default=None, help="only evaluate questions of this split")
    a = ap.parse_args(argv)
    report = {}
    for ds, fn in [("morehopqa", eval_morehopqa), ("meqa", eval_meqa)]:
        if not (a.index_root / ds / "manifest.json").exists():
            continue
        r = load_retriever(ds, a.index_root)
        report[ds] = {"index_version": r.version, "recall": fn(r, a.k, a.split),
                      "leakage": leakage_report(_questions(r))}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
