"""Exercise verifier decisions through the real controllers without model weights."""
import json

import pytest

from baselines import IRCoT, ReAct, ScriptedLLM, Step
from baselines.run import load_verifier, run_all
from evaluation.runs import load_runs
from verification import GemmaVerifier, parse_verdict


class Retriever:
    def retrieve(self, query, **kwargs):
        return [{"passage_id": "p1", "text": "The library opened in 1998.", "retrieval_score": 1}]


Q = {"qid": "q1", "question": "When did the library open?", "answer": "SECRET-GOLD"}


@pytest.mark.parametrize(("text", "status"), [
    ('{"status":"supported","feedback":""}', "supported"),
    ('```json\n{"status":"contradicted","feedback":"The year is different."}\n```', "contradicted"),
    ('{"status":"insufficient_evidence","feedback":"Find the opening date."}', "insufficient_evidence"),
    ('{"status":"supported"}', "supported"),
    ('Here is my verdict:\n{"status":"supported","feedback":""}', "supported"),
    ('```json\n{"status":"contradicted","feedback":"No."}\n```\nDone.', "contradicted"),
    ('{"note": 1} {"status":"supported","feedback":""}', "supported"),
    ('{"status":"supported","feedback":"', "insufficient_evidence"),
    ('{"status":"invalid","feedback":""}', "insufficient_evidence"),
    ("I think the step is supported.", "insufficient_evidence"),
])
def test_parse_verdict(text, status):
    assert parse_verdict(text).status == status


def test_missing_feedback_gets_a_default_for_rejections():
    verdict = parse_verdict('{"status":"contradicted"}')
    assert verdict.status == "contradicted" and verdict.feedback


@pytest.mark.parametrize(("reply", "failed"), [
    ('Verdict: {"status":"supported","feedback":""}', False),
    ('{"status":"supported","feedback":"', True),
])
def test_verifier_records_parse_failures(reply, failed):
    verifier = GemmaVerifier(backend=ScriptedLLM([reply]))
    passage = Retriever().retrieve("opening")[0]
    verdict = verifier(Q["question"], [], Step("When?", "opening", "1998", ["p1"]), [passage])
    assert verdict.parse_failed is failed
    assert verdict.to_dict()["parse_failed"] is failed


def test_evidence_scope_and_no_evidence_short_circuit():
    backend = ScriptedLLM(['{"status":"supported","feedback":""}'])
    verifier = GemmaVerifier(backend=backend)
    step = Step("When?", "opening", "1998", ["p1"])
    passage = Retriever().retrieve("opening")[0]
    assert verifier(Q["question"], [], step, []).status == "insufficient_evidence"
    assert not backend.calls
    assert verifier(Q["question"], [], step, [passage, {**passage, "passage_id": "p2",
                                                      "text": "Uncited passage"}]).supported
    prompt = json.loads(backend.calls[0][1]["content"])
    assert [p["passage_id"] for p in prompt["passages"]] == ["p1"]


def test_prompt_scopes_verification_to_the_current_step():
    """Issue #8: the question is context only, and later hops are not this step's job."""
    backend = ScriptedLLM(['{"status":"supported","feedback":""}'])
    verifier = GemmaVerifier(backend=backend)
    history = [Step("Who?", "founder", "Ada founded it.", ["p0"])]
    verifier(Q["question"], history, Step("When?", "opening", "1998", ["p1"]),
             Retriever().retrieve("opening"))
    system, user = backend.calls[0]
    prompt = json.loads(user["content"])
    assert set(prompt) == {"original_question_context_only", "accepted_history", "candidate", "passages"}
    assert prompt["original_question_context_only"] == Q["question"]
    assert prompt["accepted_history"] == [history[0].to_dict()]
    instructions = system["content"]
    assert "does not need to answer the original question" in instructions
    assert "later hop" in instructions
    assert "does not need to appear verbatim" in instructions


def test_react_repairs_and_logs_verifier_cost(tmp_path):
    backend = ScriptedLLM([
        '{"status":"contradicted","feedback":"Look for the opening date."}',
        '{"status":"supported","feedback":""}',
    ])
    verifier = GemmaVerifier(backend=backend)
    generator = ScriptedLLM([
        "Thought: find the date\nAction: Search[library]",
        "1999",
        "Query: library opening date",
        "1998",
        "Action: Finish[1998]",
    ])
    output = tmp_path / "run.jsonl"
    stats = run_all(ReAct(generator, Retriever(), verifier=verifier), [Q], output,
                    {"code_commit": "test"})
    assert stats == {"ran": 1, "errors": 0, "abstained": 0}
    runs, warnings = load_runs(output)
    assert not warnings
    run, = runs
    assert run.final_answer == "1998"
    assert run.verdicts == ["contradicted", "supported"]
    assert [s["answer"] for s in run.steps] == ["1998"]
    assert run.repair_count == 1
    assert run.tokens_by_model["in_verifier"] > 0
    assert run.model_revisions[verifier.name] == "scripted"
    assert all("SECRET-GOLD" not in msg["content"] for call in backend.calls for msg in call)
    assert "Look for the opening date." in generator.calls[2][1]["content"]


def test_ircot_does_not_bypass_verification_with_repaired_final_answer():
    backend = ScriptedLLM([
        '{"status":"contradicted","feedback":"Check the date."}',
        '{"status":"contradicted","feedback":"The passage says 1998."}',
    ])
    generator = ScriptedLLM(["The library opened in 1999.", "Query: opening date",
                             "So the answer is: 1999"])
    run = IRCoT(generator, Retriever(), verifier=GemmaVerifier(backend=backend)).run(Q)
    assert run.abstained and not run.steps and run.stop_reason == "unsupported_step"
    assert run.to_dict()["repair_count"] == 1
    assert len(backend.calls) == 2


def test_cli_verifier_uses_config_without_loading_weights():
    verifier = load_verifier("gemma", {"verifier": "test/model", "verifier_revision": "test-rev",
                                       "inference_dtype": "float16"})
    assert (verifier.name, verifier.revision, verifier.dtype) == ("test/model", "test-rev", "float16")
