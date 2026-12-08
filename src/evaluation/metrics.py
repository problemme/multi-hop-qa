"""Answer, per-hop and evidence metrics.

Exact Match and token F1 use the HotpotQA/SQuAD normalization: lowercase, strip accents,
remove punctuation and the articles a/an/the, collapse spaces. MoreHopQA has one gold answer.
MEQA answers can be lists of items ("port, USS Cole"); those are scored order-insensitively.
MPR answers are numbers with a unit ("0.15 (kg)") or dates; they are compared as values
(mpr_match). Abstentions score 0 on every answer metric (docs/interfaces.md).
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from datetime import date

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
    """MoreHopQA and MPR: fraction of gold passages that appear in any step's passage_ids.

    MPR gold ids look like "mpr:u<user>:MG..." and duplicates are already remapped to the kept id
    by retrieval.prepare, so the ids compare directly.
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


# ============================ lenient match (MEQA spans) ============================

def lenient_match(prediction, golds: list[str]) -> float:
    """1 if the gold answer appears inside the prediction, or the prediction inside the gold,
    as whole words after normalization.

    MEQA golds are event-argument spans, often partial ("him", "scene"), so a correct but longer
    answer ("the finish line of the Boston Marathon") fails EM (docs/baselines.md section 6).
    Multi-item golds: every item must appear in the prediction. Whole words only, so "1" does
    not match "15". Report it next to EM, never instead of it.
    """
    if prediction is None or not golds:
        return 0.0
    pred = normalize_answer(prediction)
    if not pred:
        return 0.0
    padded = f" {pred} "
    if len(golds) > 1:
        items = {normalize_answer(g) for g in golds} - {""}
        return float(bool(items) and all(f" {g} " in padded for g in items))
    gold = normalize_answer(golds[0])
    if not gold:
        return 0.0
    return float(f" {gold} " in padded or f" {pred} " in f" {gold} ")


# ============================ MPR: numbers and dates ============================

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"])}
_MONTHS |= {m[:3]: i for m, i in list(_MONTHS.items())} | {"sept": 9}
_ISO = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_MDY = re.compile(r"\b([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]+)\.?,?\s+(\d{4})\b")
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")


def parse_date(text) -> str | None:
    """First date in the text as YYYY-MM-DD: "2023-09-30", "2023/9/30", "September 30, 2023",
    "30 Sept 2023". None if there is none."""
    t = str(text or "").lower()
    found = []
    for m in _ISO.finditer(t):
        found.append((m.start(), int(m[1]), int(m[2]), int(m[3])))
    for m in _MDY.finditer(t):
        if m[1] in _MONTHS:
            found.append((m.start(), int(m[3]), _MONTHS[m[1]], int(m[2])))
    for m in _DMY.finditer(t):
        if m[2] in _MONTHS:
            found.append((m.start(), int(m[3]), _MONTHS[m[2]], int(m[1])))
    for _, y, mo, d in sorted(found):
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            continue
    return None


def parse_number(text) -> float | None:
    """The answer's number: the text after the last "=" if there is one, then its first number.

    Thousands separators are removed ("50,000" -> 50000) and fractions are evaluated
    ("1/4000" -> 0.00025). Units and currency signs are ignored. None if there is no number.
    """
    t = str(text or "")
    if "=" in t:
        t = t.rsplit("=", 1)[1]
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    m = _NUM.search(t)
    if not m:
        return None
    num = m.group(0)
    try:
        if "/" in num:
            top, bottom = num.split("/")
            return float(top) / float(bottom)
        return float(num)
    except (ValueError, ZeroDivisionError):
        return None


def _decimals(gold_answer: str) -> int:
    m = _NUM.search(str(gold_answer or "").replace(",", ""))
    if not m or "/" in m.group(0) or "." not in m.group(0):
        return 0
    return len(m.group(0).split(".")[1])


def mpr_match(prediction, q: dict, rel_tol: float = 0.0) -> float:
    """MPR exact match on the value, using the fields parsed by retrieval.prepare.parse_mpr_answer.

    date:   the first date in the prediction must equal the gold date.
    number: the prediction's number, rounded to as many decimals as the gold answer shows,
            must equal the gold value ("0.150 kg" and "0.15" match "0.15 (kg)"; "0.2" does not).
            rel_tol > 0 also accepts |pred - gold| <= rel_tol * |gold|.
            Units are not compared or converted: "150 g" does not match "0.15 (kg)".
            Gold fractions ("1/4000 (seconds)") are compared with a 1e-9 relative tolerance.
    text:   the 6 unparsed answers fall back to normalized string EM.
    """
    if prediction is None:
        return 0.0
    kind, gold = q.get("answer_type"), q.get("answer_value")
    if kind == "date":
        return float(parse_date(prediction) == gold)
    if kind == "number" and gold is not None:
        pred = parse_number(prediction)
        if pred is None:
            return 0.0
        gold = float(gold)
        if "/" in str(q.get("answer", "")).split("(")[0]:
            return float(abs(pred - gold) <= 1e-9 * max(1.0, abs(gold)))
        d = _decimals(q.get("answer", ""))
        if round(pred, d) == round(gold, d):
            return 1.0
        return float(rel_tol > 0 and abs(pred - gold) <= rel_tol * abs(gold))
    return exact_match(prediction, [q.get("answer")])
