"""The records the controllers produce, matching docs/interfaces.md.

Passage is a plain dict from retrieval (passage_id, document_id, text, retrieval_score, plus extras).
Step, Verdict and Run are small dataclasses with to_dict(), so they can be written as JSON lines.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

Passage = dict[str, Any]

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
INSUFFICIENT = "insufficient_evidence"
VERDICT_STATUSES = (SUPPORTED, CONTRADICTED, INSUFFICIENT)


@dataclass
class Step:
    """One hop.

    subquestion: what this hop tries to find out. IRCoT does not decompose explicitly,
        so for IRCoT it is empty and the reasoning sentence is in `answer`.
    query: the retrieval query whose passages the step was generated from.
    answer: the hop's answer (ReAct) or the reasoning sentence (IRCoT).
    passage_ids: the passages shown to the model when it wrote this step.
    """
    subquestion: str
    query: str
    answer: str
    passage_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    status: str
    feedback: str = ""

    def __post_init__(self):
        if self.status not in VERDICT_STATUSES:
            raise ValueError(f"unknown verdict status {self.status!r}; expected one of {VERDICT_STATUSES}")

    @property
    def supported(self) -> bool:
        return self.status == SUPPORTED

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Run:
    """Everything recorded for one question and one method (docs/interfaces.md).

    steps holds only accepted steps. trace is the step log: every model call, retrieval
    and verdict in order, including rejected candidates, for debugging and error analysis.
    """
    question_id: str
    method: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    abstained: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_calls: int = 0
    model_revisions: dict = field(default_factory=dict)
    code_commit: str = ""
    config: dict = field(default_factory=dict)
    stop_reason: str = ""
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        verdicts = [event for event in self.trace if event["type"] == "verdict"]
        if any("input_tokens" in event for event in verdicts):
            for key in ("input_tokens", "output_tokens"):
                d[key] = {"generator": d[key], "verifier": sum(event.get(key, 0) for event in verdicts)}
        if self.method.endswith(("+verify", "+rewrite")):
            d["repair_count"] = sum(event["type"] == "repair" for event in self.trace)
        return d
