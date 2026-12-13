import pytest

from baselines.llm import Completion
from baselines.types import Step
from verification.minicheck import SYSTEM_PROMPT, MiniCheckVerifier

PASSAGES = [{"passage_id": "p1", "title": "Night Harbor", "text": "Night Harbor (2004) was directed by Elena Marsh."},
            {"passage_id": "p2", "text": "Elena Marsh was born in Leeds."}]


class Backend:
    revision = "mc-digest"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, *, max_new_tokens):
        self.calls.append(messages)
        return Completion(self.replies.pop(0), 100, 1)


def step(answer, ids=("p1", "p2")):
    return Step("Who directed Night Harbor?", "Night Harbor director", answer, list(ids))


def test_supported_when_every_sentence_is_yes():
    b = Backend(["Yes", "Yes"])
    v = MiniCheckVerifier("bespoke-minicheck:7b-fp16", backend=b)(
        "q", [Step("", "", "Night Harbor is a film.", [])],
        step("Night Harbor was directed by Elena Marsh. She was born in Leeds."), PASSAGES)
    assert v.supported and v.checked_by == "model" and v.input_tokens == 200 and v.revision == "mc-digest"
    system, user = b.calls[0]
    assert system["content"] == SYSTEM_PROMPT
    assert user["content"].startswith("Document: Night Harbor is a film.\nNight Harbor: Night Harbor (2004)")
    assert user["content"].endswith("\nClaim: Night Harbor was directed by Elena Marsh.")
    assert b.calls[1][1]["content"].endswith("Claim: She was born in Leeds.")


@pytest.mark.parametrize("reply, parse_failed", [("No", False), ("Maybe", True)])
def test_first_unsupported_sentence_rejects_the_step(reply, parse_failed):
    b = Backend([reply, "Yes"])
    v = MiniCheckVerifier("m", backend=b)(
        "q", [], step("Night Harbor was directed by Tom Reed. It is from 2004."), PASSAGES)
    assert v.status == "insufficient_evidence" and v.parse_failed == parse_failed
    assert "Tom Reed" in v.feedback and len(b.calls) == 1


def test_code_checks_still_run_first():
    b = Backend([])
    v = MiniCheckVerifier("m", backend=b)("q", [], step('"Elena" has 6 letters.'), PASSAGES)
    assert v.status == "contradicted" and v.checked_by == "code" and b.calls == []
    v = MiniCheckVerifier("m", backend=b)("q", [], step("Not found in the passages."), PASSAGES)
    assert v.status == "insufficient_evidence" and b.calls == []


def test_runner_selects_minicheck(monkeypatch):
    from baselines.llm import OllamaLLM
    from baselines.run import load_verifier

    monkeypatch.setattr(OllamaLLM, "_post", lambda self, path, body: {"digest": "d", "capabilities": []})
    v = load_verifier("gemma", {"verifier": "bespoke-minicheck:7b-fp16", "verifier_backend": "ollama",
                                "verifier_kind": "minicheck"}, "http://x:1")
    assert isinstance(v, MiniCheckVerifier) and v.resolved_revision == "d"
