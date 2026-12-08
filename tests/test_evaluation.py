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


# ---------------- MPR, lenient match, baselines log fields ----------------

from evaluation.metrics import lenient_match, mpr_match, parse_date, parse_number  # noqa: E402
from evaluation.runs import load_runs  # noqa: E402
from evaluation.splits import ids_for  # noqa: E402


def _mpr_q(answer, value, kind):
    return {"answer": answer, "answers": [answer], "answer_value": value, "answer_type": kind}


def test_mpr_numbers():
    q = _mpr_q("0.15 (kg)", 0.15, "number")
    assert mpr_match("0.15 kg", q) == 1.0 and mpr_match("0.150", q) == 1.0
    assert mpr_match("0.2 kg", q) == 0.0
    assert mpr_match("150 g", q) == 0.0                 # units are not converted
    assert mpr_match(None, q) == 0.0                    # abstention
    usd = _mpr_q("50000 (USD)", 50000.0, "number")
    assert mpr_match("$50,000", usd) == 1.0
    assert mpr_match("20000 + 30000 = 50000", usd) == 1.0
    assert mpr_match("49500", usd) == 0.0 and mpr_match("49500", usd, rel_tol=0.02) == 1.0
    frac = _mpr_q("1/4000 (seconds)", 0.00025, "number")
    assert mpr_match("1/4000 s", frac) == 1.0 and mpr_match("0.00025", frac) == 1.0
    assert parse_number("no number") is None


def test_mpr_dates_and_text():
    q = _mpr_q("2023-09-30", "2023-09-30", "date")
    for pred in ["2023-09-30", "September 30, 2023", "30 Sept 2023", "2023/9/30"]:
        assert mpr_match(pred, q) == 1.0, pred
    assert mpr_match("2023-09-29", q) == 0.0
    assert parse_date("2023-02-30") is None
    assert mpr_match("100-25600", _mpr_q("100-25600", "100-25600", "text")) == 1.0


def test_lenient_whole_words():
    assert lenient_match("the finish line of the Boston Marathon", ["finish line"]) == 1.0
    assert lenient_match("Boston", ["the finish line of the Boston Marathon"]) == 1.0
    assert lenient_match("15", ["1"]) == 0.0
    assert lenient_match("the port and the USS Cole", ["port", "USS Cole"]) == 1.0
    assert lenient_match("port", ["port", "USS Cole"]) == 0.0
    assert lenient_match(None, ["x"]) == 0.0


def _mpr_questions():
    qs = []
    for user in (0, 1, 3):
        for hop in (2, 3, 4, 5):
            for i in range(30):
                split = ["dev", "test", "spare"][i % 3]
                qs.append({"qid": f"mpr:u{user}:RC{i:06d}#{hop:02d}", "dataset": "mpr", "user": user,
                           "n_hops": hop, "split": split, "group_id": f"mpr:u{user}:RC{i:06d}#{hop:02d}"})
    return qs


def test_mpr_splits():
    qs = _mpr_questions()
    s = make_splits(qs, "mpr", pilot_size=10, seed=42, users=[0, 1], n_hops=[3, 4, 5], eval_per_hop=4)
    by_id = {q["qid"]: q for q in qs}
    for name in ("pilot", "dev", "eval"):
        for qid in ids_for(s, name):
            q = by_id[qid]
            assert q["user"] in (0, 1) and q["n_hops"] in (3, 4, 5)
            assert q["split"] == ("test" if name == "eval" else "dev")
    assert len(ids_for(s, "eval")) == 2 * 3 * 4          # users x hops x per-hop sample
    assert len(s["pilot"]) == 10 and set(s["per_hop"]["pilot"]) == {3, 4, 5}
    assert s == make_splits(list(reversed(qs)), "mpr", pilot_size=10, seed=42,
                            users=[0, 1], n_hops=[3, 4, 5], eval_per_hop=4)


def test_stop_reason_and_seconds(tmp_path):
    rows = [{"question_id": "a", "method": "ircot", "final_answer": "x", "stop_reason": "max_hops", "seconds": 3.5},
            {"question_id": "b", "method": "ircot", "final_answer": "y", "stop_reason": "answered"},
            {"question_id": "c", "method": "ircot", "final_answer": "z", "status": "error", "stop_reason": "answered"}]
    path = tmp_path / "run.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    runs, _ = load_runs(path, "ircot")
    assert [r.status for r in runs] == ["max_hops", "ok", "error"]
    assert runs[0].latency_seconds == 3.5


def test_end_to_end_mpr(tmp_path):
    qs = [{"qid": "mpr:u0:RC1#03", "dataset": "mpr", "user": 0, "n_hops": 3, "split": "dev",
           "answer": "0.15 (kg)", "answers": ["0.15 (kg)"], "answer_value": 0.15, "answer_unit": "kg",
           "answer_type": "number", "hops": [], "gold_doc_ids": ["mpr:u0:MG1", "mpr:u0:MG2"]},
          {"qid": "mpr:u1:RC2#04", "dataset": "mpr", "user": 1, "n_hops": 4, "split": "dev",
           "answer": "2023-09-30", "answers": ["2023-09-30"], "answer_value": "2023-09-30", "answer_unit": None,
           "answer_type": "date", "hops": [], "gold_doc_ids": ["mpr:u1:MG9"]}]
    for user in (0, 1):
        (tmp_path / f"mpr_u{user}").mkdir()
        (tmp_path / f"mpr_u{user}" / "questions.jsonl").write_text(
            "".join(json.dumps(q) + "\n" for q in qs if q["user"] == user))
    run = [{"question_id": "mpr:u0:RC1#03", "method": "ircot", "final_answer": "0.15 kg", "abstained": False,
            "steps": [{"answer": "...", "passage_ids": ["mpr:u0:MG1"]}], "stop_reason": "answered"},
           {"question_id": "mpr:u1:RC2#04", "method": "ircot", "final_answer": "Sept 29, 2023", "abstained": False,
            "steps": [{"answer": "...", "passage_ids": ["mpr:u1:MG9"]}], "stop_reason": "answered"}]
    (tmp_path / "ircot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run))
    ev.main(["--questions", str(tmp_path / "mpr_u0" / "questions.jsonl"), str(tmp_path / "mpr_u1" / "questions.jsonl"),
             "--runs", f"ircot={tmp_path / 'ircot.jsonl'}", "--n-boot", "200", "--out", str(tmp_path / "eval")])
    s = json.loads((tmp_path / "eval" / "summary.json").read_text())
    c = s["conditions"]["ircot"]
    assert c["em"]["mean"] == 0.5 and c["f1"]["mean"] == 0.5
    assert c["hop_accuracy"]["mean"] is None                 # MPR has no gold hops
    assert c["evidence_recall"]["mean"] == pytest.approx(0.75)
    assert s["by_n_hops"]["ircot"] == {"3": {"em": 1.0, "abstained": 0.0, "n": 1},
                                       "4": {"em": 0.0, "abstained": 0.0, "n": 1}}
