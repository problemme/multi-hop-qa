"""MiniCheck (Tang, Laban and Durrett, EMNLP 2024) as the step verifier.

Bespoke-MiniCheck-7B is trained to answer one question: is this sentence supported by this document?
It is used here in place of Gemma's judgment, after the same code checks (non-answers, calculations,
steps with no evidence; see GemmaVerifier). The document is the accepted facts plus the passages the
generator saw; each sentence of the claim is checked and all must be supported, as in the official
`minicheck` package (minimum over sentences). The prompts are copied from minicheck/utils.py.

MiniCheck answers only Yes or No, so it cannot tell "contradicted" from "insufficient" and writes no
feedback: an unsupported step gets a fixed feedback naming the unsupported sentence, and the query
rewrite works from that. Served by Ollama (`bespoke-minicheck:7b-fp16`), so the label is the greedy
answer, which matches the official threshold (support probability > 0.5) when only Yes and No are likely.
"""
from __future__ import annotations

from baselines.types import INSUFFICIENT, SUPPORTED
from verification import GemmaVerdict, GemmaVerifier
from verification.calc import _sentences

SYSTEM_PROMPT = (
    'Determine whether the provided claim is consistent with the corresponding document. Consistency in '
    'this context implies that all information presented in the claim is substantiated by the document. '
    'If not, it should be considered inconsistent. Please assess the claim\'s consistency with the document '
    'by responding with either "Yes" or "No".')
USER_PROMPT = "Document: [DOCUMENT]\nClaim: [CLAIM]"
MAX_NEW_TOKENS = 4


def document(facts: list[str], evidence: list[dict]) -> str:
    parts = [" ".join(facts)] if facts else []
    parts += [(f"{p['title']}: " if p.get("title") else "") + p["text"].strip() for p in evidence]
    return "\n".join(parts)


class MiniCheckVerifier(GemmaVerifier):
    def __init__(self, model: str, revision: str | None = None, *, backend, check_calculations: bool = True):
        super().__init__(model, revision, backend=backend, check_calculations=check_calculations)

    def _judge(self, claim: str, task: str, facts: list[str], evidence: list[dict]) -> GemmaVerdict:
        doc = document(facts, evidence)
        tokens_in = tokens_out = 0
        for sentence in _sentences(claim) or [claim]:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": USER_PROMPT.replace("[DOCUMENT]", doc).replace("[CLAIM]", sentence)}]
            result = self._backend.complete(messages, max_new_tokens=MAX_NEW_TOKENS)
            tokens_in += result.input_tokens
            tokens_out += result.output_tokens
            answer = result.text.strip().strip('."').lower()
            if not answer.startswith("yes"):
                parse_failed = not answer.startswith("no")
                return GemmaVerdict(INSUFFICIENT, f"The passages do not support: {sentence}", tokens_in, tokens_out,
                                    self.name, self.resolved_revision, parse_failed=parse_failed)
        return GemmaVerdict(SUPPORTED, "", tokens_in, tokens_out, self.name, self.resolved_revision)
