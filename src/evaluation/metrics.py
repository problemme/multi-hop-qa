"""Answer, per-hop and evidence metrics.

Exact Match and token F1 use the HotpotQA/SQuAD normalization: lowercase, strip accents,
remove punctuation and the articles a/an/the, collapse spaces. MoreHopQA has one gold answer.
MEQA answers can be lists of items ("port, USS Cole"); those are scored order-insensitively.
Abstentions score 0 on every answer metric (docs/interfaces.md).
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)
_ITEM_SPLIT = re.compile(r"\s*(?:,|;|\band\b)\s*")


def normalize_answer(text) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _tokens_f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def _items(text) -> list[str]:
    """Split a multi-item answer into normalized items, ignoring order and duplicates."""
    return sorted({normalize_answer(x) for x in _ITEM_SPLIT.split(str(text or "")) if normalize_answer(x)})


def exact_match(prediction, golds: list[str]) -> float:
    """1 if the prediction matches the gold answer.

    One gold answer: normalized string equality.
    Several gold items (MEQA lists): the prediction must contain exactly the same items, in any order.
    """
    if prediction is None or not golds:
        return 0.0
    if len(golds) == 1:
        return float(normalize_answer(prediction) == normalize_answer(golds[0]))
    return float(_items(prediction) == sorted({normalize_answer(g) for g in golds}))


def f1_score(prediction, golds: list[str]) -> float:
    """Token F1. For multi-item gold answers, all items are pooled into one bag of tokens."""
    if prediction is None or not golds:
        return 0.0
    if len(golds) == 1:
        return _tokens_f1(normalize_answer(prediction), normalize_answer(golds[0]))
    pred = " ".join(_items(prediction))
    gold = " ".join(sorted({normalize_answer(g) for g in golds}))
    return _tokens_f1(pred, gold)


def hop_scores(steps: list[dict], gold_hops: list[dict]) -> dict:
    """Per-hop accuracy, comparing step i's answer with gold hop i (EM after normalization).

    Meaningful for the annotated-subquestion diagnostic runs, where step i answers gold hop i.
    In autonomous runs the steps need not line up with the gold hops, so report these numbers
    for the diagnostic runs only. Missing steps count as wrong.
    """
    gold = [h for h in gold_hops if h.get("answer") not in (None, "")]
    if not gold:
        return {"hop_accuracy": None, "all_hops_correct": None, "n_hops": 0}
    correct = []
    for i, h in enumerate(gold):
        ans = steps[i].get("answer") if i < len(steps) else None
        correct.append(exact_match(ans, [h["answer"]]))
    return {"hop_accuracy": sum(correct) / len(correct),
            "all_hops_correct": float(all(correct)), "n_hops": len(gold)}


def evidence_recall(used_passage_ids, gold_doc_ids) -> float | None:
    """MoreHopQA: fraction of gold passages that appear in any step's passage_ids.

    None when the question has no passage-level gold (MEQA), so it is left out of averages.
    """
    gold = set(gold_doc_ids or [])
    if not gold:
        return None
    return len(gold & set(used_passage_ids)) / len(gold)


def article_hit(used_passage_ids, gold_article_id) -> float | None:
    """MEQA: 1 if any used passage comes from the question's own article.

    MEQA passage ids look like "meqa:<article_id>:<chunk>" (see src/retrieval/prepare.py).
    """
    if not gold_article_id:
        return None
    return float(any(str(p).split(":")[1:2] == [gold_article_id] for p in used_passage_ids))
