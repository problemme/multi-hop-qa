"""Failure categories (one per question and condition) and per-question flips between conditions.

Checked in this order:
  correct                  EM = 1 and the verifier never rejected a step
  correct_but_rejected     EM = 1 but some step got contradicted / insufficient_evidence (over-rejection)
  abstained                no answer (scored as incorrect)
  stopped                  the run hit max hops or an error (status != "ok")
  retrieval                gold evidence missing (MoreHopQA recall < 1, or MEQA article miss)
  verifier_false_accept    wrong, evidence found, and the last verdict was "supported"
  reasoning                wrong although the evidence was found

These are triage labels. Verifier error rates for the report come from the hand-checked
review sample (review_sample.csv).
"""
from __future__ import annotations

import csv
import random
from collections import Counter

REJECT = {"contradicted", "insufficient_evidence"}


def categorize(r: dict) -> str:
    if r["em"] == 1.0:
        return "correct_but_rejected" if any(v in REJECT for v in r["verdicts"]) else "correct"
    if r["abstained"]:
        return "abstained"
    if r["status"] != "ok":
        return "stopped"
    ev = r["evidence_recall"] if r["evidence_recall"] is not None else r["article_hit"]
    if ev is not None and ev < 1.0:
        return "retrieval"
    if r["verdicts"] and r["verdicts"][-1] == "supported":
        return "verifier_false_accept"
    return "reasoning"


def counts(rows: list[dict]) -> dict:
    out: dict[str, Counter] = {}
    for r in rows:
        out.setdefault(r["condition"], Counter())[r["category"]] += 1
    return {c: dict(sorted(v.items())) for c, v in out.items()}


def flips(base: dict[str, dict], new: dict[str, dict]) -> dict:
    names = {(0, 1): "fixed", (1, 0): "broken", (1, 1): "both_correct", (0, 0): "both_wrong"}
    c = Counter(names[(int(base[q]["em"]), int(new[q]["em"]))] for q in base.keys() & new.keys())
    return {k: c.get(k, 0) for k in ["fixed", "broken", "both_correct", "both_wrong"]}


def export_review_sample(rows: list[dict], path, per_category: int = 10, seed: int = 42) -> int:
    """Questions with verifier verdicts, sampled per (condition, category), for hand-checking."""
    rng = random.Random(seed)
    groups: dict[tuple, list] = {}
    for r in rows:
        if r["verdicts"]:
            groups.setdefault((r["condition"], r["category"]), []).append(r)
    picked = [x for k in sorted(groups) for x in rng.sample(groups[k], min(per_category, len(groups[k])))]
    fields = ["condition", "question_id", "category", "prediction", "gold", "em", "f1", "verdicts",
              "repair_count", "human_verdict_correct (Y/N)", "human_failure_type", "notes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in picked:
            w.writerow({**r, "gold": " | ".join(r["gold"]), "verdicts": " > ".join(r["verdicts"])})
    return len(picked)
