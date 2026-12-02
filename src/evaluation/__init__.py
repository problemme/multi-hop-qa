"""Evaluation package: splits, scoring, cost tracking and error analysis.

Main entry points:
    python -m evaluation.splits    fixed dev/eval/pilot splits (group-safe for MoreHopQA)
    python -m evaluation.evaluate  Run logs -> per-question scores, CIs, comparisons, error analysis
    python -m evaluation.mock      fake runs for testing the pipeline
"""
from .metrics import article_hit, evidence_recall, exact_match, f1_score, hop_scores, normalize_answer
from .stats import bootstrap_mean_ci, paired_bootstrap

__all__ = ["exact_match", "f1_score", "hop_scores", "evidence_recall", "article_hit",
           "normalize_answer", "bootstrap_mean_ci", "paired_bootstrap"]
