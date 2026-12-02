"""Tests for the evaluation module. Run from the repo root: pytest -q tests/test_evaluation.py"""
import json

import pytest

from evaluation import evaluate as ev
from evaluation.metrics import article_hit, evidence_recall, exact_match, f1_score, hop_scores, normalize_answer
from evaluation.mock import main as make_mock
from evaluation.splits import make_splits
from evaluation.stats import bootstrap_mean_ci, paired_bootstrap


def test_normalize():
    assert normalize_answer("The  Pérez Prize!") == "perez prize"


def test_em_f1_single():
    assert exact_match("the Beatles", ["Beatles"]) == 1.0
    assert f1_score("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert exact_match(None, ["x"]) == 0.0          # abstention scores 0


def test_em_multi_item_order_insensitive():
    assert exact_match("USS Cole, port", ["port", "USS Cole"]) == 1.0
    assert exact_match("USS Cole and port", ["port", "USS Cole"]) == 1.0
    assert exact_match("port", ["port", "USS Cole"]) == 0.0
    assert 0 < f1_score("port", ["port", "USS Cole"]) < 1


def test_hops_and_evidence():
    steps = [{"answer": "A"}, {"answer": "wrong"}]
    hops = [{"answer": "a"}, {"answer": "b"}, {"answer": "c"}]
    s = hop_scores(steps, hops)
    assert s["hop_accuracy"] == pytest.approx(1 / 3) and s["all_hops_correct"] == 0.0
    assert evidence_recall(["p1", "p3"], ["p1", "p2"]) == 0.5
    assert evidence_recall(["p1"], []) is None
    assert article_hit(["meqa:a1:000", "meqa:a2:003"], "a2") == 1.0
    assert article_hit(["meqa:a1:000"], "a2") == 0.0


def test_bootstrap():
    r = paired_bootstrap([0, 0, 1, 1] * 25, [1, 1, 1, 1] * 25, n_boot=2000)
    assert r["diff"] == pytest.approx(0.5) and r["ci_low"] > 0 and r["p_value"] < 0.05
    assert bootstrap_mean_ci([None, 1, 0])["n"] == 2


def test_splits_keep_groups_together_and_are_deterministic():
    qs = [{"qid": f"g{i // 3}_{i % 3}", "group_id": f"g{i // 3}", "split": None} for i in range(90)]
    s1 = make_splits(qs, "morehopqa", 0.2, 10, seed=42)
    s2 = make_splits(list(reversed(qs)), "morehopqa", 0.2, 10, seed=42)
    assert s1["assignment"] == s2["assignment"] and s1["pilot"] == s2["pilot"]
    assert s1["leakage"]["groups_crossing_splits"] == 0
    assert set(s1["pilot"]) <= {q for q, s in s1["assignment"].items() if s == "dev"}


def test_end_to_end_on_mock(tmp_path):
    make_mock(["--out", str(tmp_path), "--n", "80"])
    runs = sorted(str(p) for p in (tmp_path / "runs").glob("*.jsonl"))
    ev.main(["--questions", str(tmp_path / "questions.jsonl"), "--runs", *runs,
             "--compare", "ircot_verify:ircot", "--n-boot", "500", "--out", str(tmp_path / "eval")])
    s = json.loads((tmp_path / "eval" / "summary.json").read_text())
    assert s["n_questions"] == 80 and set(s["conditions"]) == {"ircot", "react", "ircot_verify", "react_verify"}
    assert any(c["metric"] == "em" for c in s["comparisons"])
    assert (tmp_path / "eval" / "per_question.csv").exists()
