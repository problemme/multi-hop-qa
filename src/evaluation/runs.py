"""Read gold questions and Run logs (JSON Lines), following docs/interfaces.md.

Run (one JSON object per line):
  question_id, method, steps, final_answer, abstained, input_tokens, output_tokens,
  retrieval_calls, model_revisions, code_commit, config
  Step: subquestion, query, answer, passage_ids

Optional fields this module also reads, if the controller/verifier log them
(proposed additions, not yet in docs/interfaces.md):
  run: latency_seconds (or seconds), repair_count, status ("ok" | "max_hops" | "error");
       without status, the baselines runner's stop_reason is used
  step: verdict ({"status": "supported" | "contradicted" | "insufficient_evidence", "feedback": ...}
        or the status string), is_repair (bool)
  input_tokens / output_tokens may be ints or per-model dicts, e.g. {"generator": 812, "verifier": 240}.

Gold questions: the questions.jsonl written by retrieval.build (read with gold fields).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERDICTS = {"supported", "contradicted", "insufficient_evidence"}
REQUIRED = ("question_id",)


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{i}: invalid JSON ({e})") from e
    return rows


def _tok_total(x: Any) -> int:
    if isinstance(x, dict):
        return sum(_tok_total(v) for v in x.values())
    return int(x or 0)


def _tok_by_model(x: Any) -> dict[str, int]:
    return {str(k): _tok_total(v) for k, v in x.items()} if isinstance(x, dict) else {}


@dataclass
class Run:
    question_id: str
    condition: str
    method: str | None
    final_answer: str | None
    abstained: bool
    steps: list[dict]
    retrieval_calls: int
    input_tokens: int
    output_tokens: int
    tokens_by_model: dict[str, int]
    latency_seconds: float | None
    repair_count: int
    status: str
    code_commit: str | None
    model_revisions: Any
    config: Any
    raw: dict = field(default_factory=dict)

    @property
    def passage_ids(self) -> list[str]:
        return [p for s in self.steps for p in (s.get("passage_ids") or [])]

    @property
    def verdicts(self) -> list[str]:
        traced = [str(e["status"]).lower() for e in self.raw.get("trace", [])
                  if e.get("type") == "verdict" and e.get("status")]
        if traced:
            return traced
        out = []
        for s in self.steps:
            v = s.get("verdict")
            status = v.get("status") if isinstance(v, dict) else v
            if status:
                out.append(str(status).lower())
        return out


def load_runs(path, condition: str | None = None) -> tuple[list[Run], list[str]]:
    """Return (runs, warnings). Condition name: the NAME= prefix, else config["name"], else the file name."""
    runs, warnings, seen = [], [], set()
    for i, row in enumerate(read_jsonl(path), 1):
        if any(k not in row for k in REQUIRED):
            warnings.append(f"{path}:{i}: no question_id; skipped")
            continue
        qid = str(row["question_id"])
        if qid in seen:
            warnings.append(f"{path}:{i}: duplicate question_id {qid}; kept the first")
            continue
        seen.add(qid)
        steps = row.get("steps") or []
        for s in steps:
            v = s.get("verdict")
            st = v.get("status") if isinstance(v, dict) else v
            if st and str(st).lower() not in VERDICTS:
                warnings.append(f"{path}:{i}: unknown verdict status {st!r}")
        cfg = row.get("config")
        name = condition or (cfg.get("name") if isinstance(cfg, dict) else None) or Path(path).stem
        repairs = row.get("repair_count")
        if repairs is None:
            repairs = sum(1 for s in steps if s.get("is_repair"))
        runs.append(Run(
            question_id=qid, condition=str(name), method=row.get("method"),
            final_answer=row.get("final_answer"), abstained=bool(row.get("abstained")),
            steps=steps, retrieval_calls=int(row.get("retrieval_calls") or 0),
            input_tokens=_tok_total(row.get("input_tokens")),
            output_tokens=_tok_total(row.get("output_tokens")),
            tokens_by_model={f"in_{k}": v for k, v in _tok_by_model(row.get("input_tokens")).items()}
                           | {f"out_{k}": v for k, v in _tok_by_model(row.get("output_tokens")).items()},
            latency_seconds=row.get("latency_seconds", row.get("seconds")), repair_count=int(repairs),
            status=_status(row), code_commit=row.get("code_commit"),
            model_revisions=row.get("model_revisions"), config=cfg, raw=row,
        ))
    return runs, warnings


def _status(row: dict) -> str:
    """"ok", or why the run stopped early.

    Uses `status` if the log has it, otherwise the baselines runner's `stop_reason`
    ("answered" -> "ok"; "max_hops", "unsupported_step", "*_empty" are kept as written).
    """
    if row.get("status"):
        return str(row["status"])
    reason = str(row.get("stop_reason") or "")
    return "ok" if reason in ("", "answered") else reason


def load_gold(paths) -> dict[str, dict]:
    """questions.jsonl with gold fields, keyed by qid. Several files are merged (MPR: one per user)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: dict[str, dict] = {}
    for path in paths:
        for q in read_jsonl(path):
            out[str(q["qid"])] = q
    return out
