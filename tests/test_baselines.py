"""Tests for the baselines module. No GPU or model download: the LLM is scripted.

    pytest -q tests/test_baselines.py
"""
import json

import pytest

from baselines import IRCoT, ReAct, ScriptedLLM, Step, Verdict
from baselines import prompts as P
from baselines.run import fake_llm, run_all

PASSAGES = {
    "d:a": ("Kam Heskin", "Kam Heskin played Paige Morgan in The Prince and Me."),
    "d:c": ("The Prince and Me", "The Prince and Me is a 2004 film directed by Martha Coolidge."),
    "d:b": ("Stanley Park", "A park in Blackpool designed by Thomas Mawson."),
}


class FakeRetriever:
    """Returns passages whose text shares a word with the query, in a fixed order."""

    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k=5, restrict_to=None, tag=None):
        self.calls.append({"query": query, "top_k": top_k, "restrict_to": restrict_to, "tag": tag})
        words = set(query.lower().replace(".", " ").split())
        hits = []
        for pid, (title, text) in PASSAGES.items():
            if restrict_to is not None and pid not in restrict_to:
                continue
            score = len(words & set(f"{title} {text}".lower().replace(".", " ").split()))
            if score:
                hits.append({"passage_id": pid, "document_id": pid, "title": title, "text": text,
                             "retrieval_score": float(score)})
        hits.sort(key=lambda h: (-h["retrieval_score"], h["passage_id"]))
        return hits[:top_k]


Q = {"qid": "q1", "question": "Who directed the 2004 film in which Kam Heskin plays Paige Morgan?",
     "oracle_doc_ids": ["d:a", "d:c"]}


def test_parsers():
    assert P.parse_ircot("So the answer is: Martha Coolidge.") == ("", "Martha Coolidge")
    assert P.parse_ircot("Kam Heskin starred in it. Then more.\nextra") == ("Kam Heskin starred in it.", None)
    assert P.parse_ircot("It cost 3.5 million dollars. Next.")[0] == "It cost 3.5 million dollars."
    assert P.parse_react("Thought: find film\nAction: Search[Kam Heskin film]") == ("find film", "search", "Kam Heskin film")
    assert P.parse_react("I know it.\nAction: Finish[Martha Coolidge.]") == ("I know it.", "finish", "Martha Coolidge")
    assert P.parse_react("just rambling")[1] == "invalid"
    # IRCoT: only the first line counts, and a cut-off conclusion is not an answer (job 80033).
    assert P.parse_ircot("Mawson designed it.  \nNext sentence: So the answer is: 4") == ("Mawson designed it.", None)
    assert P.parse_ircot("So the answer is") == ("", None)
    assert P.is_non_answer("Not found in the passages") and P.is_non_answer("not enough information")
    assert not P.is_non_answer("Nottingham") and not P.is_non_answer("no")
    # Prefix matches without a word boundary wrongly rejected real steps (Turing job 80194).
    for real in ("Natalie Wood played Susan Walker.", "Naples", "Nonetheless, it was 1901.", "N/A-class",
                 "Unknown Pleasures", "None of the Above (film)"):
        assert not P.is_non_answer(real), real
    for empty in ("N/A", "n/a.", "none", "None.", "unknown", "Not found in the passages."):
        assert P.is_non_answer(empty), empty
    # Format slips seen from qwen3 on Turing (job 80031): no "Action:" prefix, or "Search: q".
    assert P.parse_react("Finish[The drone]") == ("", "finish", "The drone")
    assert P.parse_react("Thought: done\nFinish[car]") == ("done", "finish", "car")
    assert P.parse_react("Need details.\nAction: Search: drone incident") == ("Need details.", "search", "drone incident")
    assert P.parse_react("Thought: x\nAction: Finish: 1961") == ("x", "finish", "1961")
    assert P.parse_final("Answer: 1961") == "1961"
    assert P.parse_final("So the answer is: yes") == "yes"
    assert P.parse_query('Query: "Prince and Me director"') == "Prince and Me director"
    assert P.clean_answer("John F.") == "John F."


def test_ircot_interleaves_retrieval():
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.",
                       "So the answer is: Martha Coolidge"])
    r = FakeRetriever()
    run = IRCoT(llm, r).run(Q)
    assert run.final_answer == "Martha Coolidge" and not run.abstained
    assert run.stop_reason == "answered" and run.method == "ircot"
    assert [s.answer for s in run.steps] == ["Kam Heskin played Paige Morgan in The Prince and Me."]
    # First query is the question; the second is the reasoning sentence.
    assert [c["query"] for c in r.calls] == [Q["question"], run.steps[0].answer]
    assert run.retrieval_calls == 2 and all(c["tag"] == "q1" for c in r.calls)
    assert run.input_tokens > 0 and run.output_tokens > 0
    assert run.model_revisions == {"scripted": "scripted"}
    json.dumps(run.to_dict())  # serialisable


def test_react_steps_and_finish():
    llm = ScriptedLLM([
        "Thought: Which film has Kam Heskin as Paige Morgan?\nAction: Search[Kam Heskin Paige Morgan]",
        "Kam Heskin played Paige Morgan in The Prince and Me.",
        "Thought: Who directed The Prince and Me?\nAction: Search[The Prince and Me director]",
        "The Prince and Me was directed by Martha Coolidge.",
        "Thought: Done.\nAction: Finish[Martha Coolidge]",
    ])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.final_answer == "Martha Coolidge"
    assert [s.query for s in run.steps] == ["Kam Heskin Paige Morgan", "The Prince and Me director"]
    assert run.steps[0].subquestion == "Which film has Kam Heskin as Paige Morgan?"
    assert "d:c" in run.steps[1].passage_ids
    assert run.retrieval_calls == 2
    # The second proposal sees the first accepted step.
    assert "Kam Heskin played Paige Morgan" in llm.calls[2][1]["content"]


def test_verifier_repair_then_accept():
    verdicts = [Verdict("insufficient_evidence", "no director mentioned"), Verdict("supported")]
    seen = []

    def verify(question, history, candidate, passages):
        seen.append(candidate.query)
        return verdicts.pop(0)

    llm = ScriptedLLM([
        "Thought: Who directed it?\nAction: Search[Stanley Park]",
        "Not found in the passages.",
        "Query: The Prince and Me 2004 film director",       # rewrite
        "The Prince and Me was directed by Martha Coolidge.",  # regenerated answer
        "Thought: Done.\nAction: Finish[Martha Coolidge]",
    ])
    run = ReAct(llm, FakeRetriever(), verifier=verify).run(Q)
    assert run.method == "react+verify"
    assert seen == ["Stanley Park", "The Prince and Me 2004 film director"]
    assert [s.answer for s in run.steps] == ["The Prince and Me was directed by Martha Coolidge."]
    assert run.final_answer == "Martha Coolidge"
    assert [e["type"] for e in run.trace].count("repair") == 1


def test_verifier_abstains_after_one_repair():
    llm = ScriptedLLM(["Paige Morgan is a park.", "Query: park", "Paige Morgan is still a park."])
    run = IRCoT(llm, FakeRetriever(), verifier=lambda *a: {"status": "contradicted", "feedback": "wrong"}).run(Q)
    assert run.abstained and run.final_answer == "" and run.stop_reason == "unsupported_step"
    assert run.steps == []  # rejected steps never enter the history
    assert sum(e["type"] == "verdict" for e in run.trace) == 2


def test_max_hops_forces_final_answer():
    llm = ScriptedLLM(["Fact one.", "Fact two.", "Answer: Martha Coolidge"])
    run = IRCoT(llm, FakeRetriever(), max_hops=2).run(Q)
    assert len(run.steps) == 2 and run.stop_reason == "max_hops"
    assert run.final_answer == "Martha Coolidge"


def test_non_answer_counts_as_abstention():
    llm = ScriptedLLM(["Thought: x\nAction: Finish[Not found in the passages]"])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.abstained and run.final_answer == "" and run.stop_reason == "answered_non_answer"


def test_stop_strings_cut_output():
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.\nSo the answer is: wrong",
                       "So the answer is: Martha Coolidge"])
    run = IRCoT(llm, FakeRetriever()).run(Q)
    assert run.final_answer == "Martha Coolidge" and len(run.steps) == 1


def test_react_stops_after_two_misses_and_shows_passages():
    llm = ScriptedLLM([
        "Thought: find it\nAction: Search[Kam Heskin]",
        "Not found in the passages.",
        "Thought: try another part\nAction: Search[Stanley Park]",
        "Not found in the passages.",
        "Answer: unknown",
    ])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.stop_reason == "misses_non_answer" and run.abstained
    assert run.retrieval_calls == 2
    # The proposal after the first miss sees what that search returned.
    assert "The last search found nothing useful" in llm.calls[2][1]["content"]
    assert "Kam Heskin played Paige Morgan" in llm.calls[2][1]["content"]
    assert "found nothing" not in llm.calls[0][1]["content"]


def test_article_scope_and_top_k():
    r = FakeRetriever()
    IRCoT(ScriptedLLM(["So the answer is: x"]), r, restrict_to_oracle=True, top_k=3).run(Q)
    assert r.calls[0]["restrict_to"] == ["d:a", "d:c"] and r.calls[0]["top_k"] == 3


def test_gold_fields_never_reach_prompts():
    leaky = {**Q, "answer": "SECRET-GOLD", "hops": [{"answer": "SECRET-GOLD"}]}
    llm = ScriptedLLM(lambda m: "So the answer is: x" if "step by step" in m[0]["content"] else "Action: Finish[x]")
    for cls in (IRCoT, ReAct):
        cls(llm, FakeRetriever()).run(leaky)
    assert not any("SECRET-GOLD" in m["content"] for call in llm.calls for m in call)


def test_run_all_writes_and_resumes(tmp_path):
    out = tmp_path / "runs.jsonl"
    qs = [Q, {**Q, "qid": "q2"}]
    extra = {"dataset": "toy", "code_commit": "abc"}
    stats = run_all(ReAct(fake_llm(), FakeRetriever()), qs, out, extra)
    assert stats["ran"] == 2
    stats = run_all(ReAct(fake_llm(), FakeRetriever()), qs, out, extra)
    assert stats["ran"] == 0  # both already present
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["abstained"] and rows[0]["final_answer"] == "" and rows[0]["config"]["dataset"] == "toy"
    assert rows[0]["code_commit"] == "abc"


def test_with_real_bm25_index(tmp_path):
    """End to end against a tiny index built by the retrieval module."""
    pytest.importorskip("scipy")
    from retrieval.build import DEFAULTS, build_one
    from retrieval.retriever import Retriever
    docs = [{"doc_id": pid, "title": t, "text": x, "source": "t", "meta": {}} for pid, (t, x) in PASSAGES.items()]
    build_one("toy", docs, [], {}, tmp_path / "toy", {}, DEFAULTS)
    r = Retriever(tmp_path / "toy")
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.",
                       "So the answer is: Martha Coolidge"])
    run = IRCoT(llm, r).run(Q)
    assert run.final_answer == "Martha Coolidge"
    assert "d:c" in run.steps[0].passage_ids or "d:c" in run.trace[-2]["passage_ids"]


@pytest.mark.parametrize("capabilities,expect_think", [(["completion", "thinking"], False), (["completion"], None)])
def test_ollama_sends_think_only_to_thinking_models(monkeypatch, capabilities, expect_think):
    from baselines.llm import OllamaLLM
    sent = []

    def fake_post(self, path, body):
        sent.append((path, body))
        if path == "/api/show":
            return {"digest": "abc", "capabilities": capabilities}
        return {"message": {"content": "So the answer is: 4"}, "prompt_eval_count": 10, "eval_count": 3}

    monkeypatch.setattr(OllamaLLM, "_post", fake_post)
    llm = OllamaLLM("qwen3.8:27b-q8")
    out = llm.complete([{"role": "user", "content": "q"}], max_new_tokens=8)
    chat = sent[-1][1]
    assert chat.get("think") == expect_think and ("think" in chat) == (expect_think is not None)
    assert out.text == "So the answer is: 4" and llm.revision == "abc"


@pytest.mark.parametrize("raw, expected", [
    ("January 3, 1867", "1867-01-03"),
    ("27 June 1945", "1945-06-27"),
    ("9th October, 1901", "1901-10-09"),
    ("02 September 2023, 05:32", "2023-09-02 05:32"),
    ("September 2, 2023 at 4:32 PM", "2023-09-02 16:32"),
    ("42,636", "42636"),
    ("3+1+1+1+8+6+7 = 27", "27"),
    ("01100111", "1100111"),
    ("0", "0"),
    ("1867-01-03", "1867-01-03"),
    ("suspect in August 17", "suspect in August 17"),
    ("40 rifles", "40 rifles"),
    ("9,7", "9,7"),
    ("Theresa May", "Theresa May"),
])
def test_normalize_answer(raw, expected):
    assert P.normalize_answer(raw) == expected


def test_finish_normalizes_and_logs_raw_answer():
    run = IRCoT(ScriptedLLM(["So the answer is: January 3, 1867"]), FakeRetriever()).run(Q)
    assert run.final_answer == "1867-01-03"
    assert {"type": "normalize_answer", "raw": "January 3, 1867", "normalized": "1867-01-03"} in run.trace
