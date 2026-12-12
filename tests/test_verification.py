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
    # Cut off at the token limit after the status (55 of 290 replies in job 80471): the status counts.
    ('{"status":"supported","feedback":"', "supported"),
    ('{"status": "contradicted", "feedback": "The passage says 1997 and', "contradicted"),
    ('{"stat', "insufficient_evidence"),
    ('{"status":"invalid","feedback":""}', "insufficient_evidence"),
    ("I think the step is supported.", "insufficient_evidence"),
])
def test_parse_verdict(text, status):
    assert parse_verdict(text).status == status


def test_cut_off_rejection_keeps_partial_feedback():
    verdict = parse_verdict('{"status": "insufficient_evidence", "feedback": "No passage gives the bir')
    assert verdict.status == "insufficient_evidence" and verdict.feedback == "No passage gives the bir"


def test_missing_feedback_gets_a_default_for_rejections():
    verdict = parse_verdict('{"status":"contradicted"}')
    assert verdict.status == "contradicted" and verdict.feedback


@pytest.mark.parametrize(("reply", "failed"), [
    ('Verdict: {"status":"supported","feedback":""}', False),
    ('{"status":"supported","feedback":"', False),
    ('{"stat', True),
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
    """Issue #8: the verifier sees only the claim, its task, accepted facts and passages.

    The original question and the retrieval query (for IRCoT's first step, the whole question) are
    left out, so the verifier cannot reject a true step for not answering the whole question.
    """
    backend = ScriptedLLM(['{"status":"supported","feedback":""}'])
    verifier = GemmaVerifier(backend=backend)
    history = [Step("Who?", "founder", "Ada founded it.", ["p0"]),
               Step("Where?", "site", "Not found in the passages.", ["p0"])]
    verifier(Q["question"], history, Step("When?", Q["question"], "1998", ["p1"]),
             Retriever().retrieve("opening"))
    system, user = backend.calls[0]
    prompt = json.loads(user["content"])
    assert list(prompt) == ["claim", "task", "established_facts", "passages"]
    assert prompt["claim"] == "1998" and prompt["task"] == "When?"
    assert prompt["established_facts"] == ["Ada founded it."]  # misses are not facts
    assert Q["question"] not in user["content"]
    instructions = system["content"]
    assert "do not ask for anything beyond what the claim states" in instructions
    assert "does not need to appear in a passage" in instructions
    assert "ASCII" in instructions and "binary" in instructions  # job 80473: conversions were rejected as outside facts
    assert "status first" in instructions


def test_ircot_step_has_no_task_field():
    backend = ScriptedLLM(['{"status":"supported","feedback":""}'])
    GemmaVerifier(backend=backend)(Q["question"], [], Step("", Q["question"], "It opened in 1998.", ["p1"]),
                                   Retriever().retrieve("opening"))
    assert list(json.loads(backend.calls[0][1]["content"])) == ["claim", "established_facts", "passages"]


def test_local_model_folder_revision(tmp_path):
    from verification import local_commit

    meta = tmp_path / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text("4adf157" + "0" * 33 + "\netag\n1700000000\n")
    assert local_commit(str(tmp_path)) == "4adf157" + "0" * 33
    assert local_commit(str(tmp_path / "missing")) is None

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
