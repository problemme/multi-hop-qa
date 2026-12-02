"""Fake questions and Run logs for four conditions, to test evaluation before real runs exist.

  PYTHONPATH=src python -m evaluation.mock --out outputs/mock
  PYTHONPATH=src python -m evaluation.evaluate --questions outputs/mock/questions.jsonl \
      --runs outputs/mock/runs/*.jsonl --compare ircot_verify:ircot react_verify:react \
      --out outputs/mock/eval

The numbers are random and mean nothing; only the formats matter.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CONDITIONS = [("ircot", "ircot", False, .70, .55), ("react", "react", False, .65, .50),
              ("ircot_verify", "ircot", True, .74, .62), ("react_verify", "react", True, .70, .58)]


def make_questions(n: int, rng: random.Random) -> list[dict]:
    qs = []
    for i in range(n):
        g = f"g{i // 4:03d}"
        qs.append({
            "qid": f"{g}_{i % 4}", "dataset": "morehopqa", "split": None, "group_id": g,
            "question": f"question {i}", "answer": f"answer {i}", "answers": [f"answer {i}"],
            "reasoning_type": rng.choice(["arithmetic", "symbolic", "commonsense"]),
            "hops": [{"sub_id": 1, "question": "h1", "answer": f"hop1 {i}", "gold_doc_ids": [f"morehopqa:p{i}a"]},
                     {"sub_id": 2, "question": "h2", "answer": f"hop2 {i}", "gold_doc_ids": [f"morehopqa:p{i}b"]},
                     {"sub_id": 3, "question": "h3", "answer": f"answer {i}", "gold_doc_ids": []}],
            "gold_doc_ids": [f"morehopqa:p{i}a", f"morehopqa:p{i}b"], "flags": [],
        })
    return qs


def make_run(q: dict, name: str, method: str, verify: bool, p_ret: float, p_ok: float, rng) -> dict:
    i = q["question"].split()[-1]
    found = rng.random() < p_ret
    correct = found and rng.random() < p_ok
    steps = []
    for h in range(rng.randint(2, 4)):
        pids = [f"morehopqa:p{i}a"] + ([f"morehopqa:p{i}b"] if found else [f"morehopqa:x{h}"])
        step = {"subquestion": f"sub {h}", "query": f"query {h}",
                "answer": f"hop{h + 1} {i}" if correct or rng.random() < .5 else "?", "passage_ids": pids}
        if verify:
            ok = rng.random() < (.9 if correct else .35)
            step["verdict"] = {"status": "supported" if ok else rng.choice(["contradicted", "insufficient_evidence"]),
                               "feedback": ""}
        steps.append(step)
    abstained = verify and not correct and rng.random() < .25
    return {"question_id": q["qid"], "method": method, "steps": steps,
            "final_answer": None if abstained else (q["answer"] if correct else f"wrong {rng.randint(0, 9)}"),
            "abstained": abstained,
            "input_tokens": {"generator": 1800 * len(steps), "verifier": 900 * len(steps) if verify else 0},
            "output_tokens": {"generator": 150 * len(steps), "verifier": 40 * len(steps) if verify else 0},
            "retrieval_calls": len(steps), "latency_seconds": round(rng.uniform(4, 8) * len(steps) * (1.6 if verify else 1), 2),
            "repair_count": sum(1 for s in steps if s.get("verdict", {}).get("status") not in (None, "supported")),
            "status": "ok", "model_revisions": {"generator": "mock", "verifier": "mock" if verify else None},
            "code_commit": "mock", "config": {"name": name, "top_k": 5, "max_hops": 6, "max_repairs_per_hop": 1}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/mock")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    qs = make_questions(a.n, rng)
    (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    for name, method, verify, p_ret, p_ok in CONDITIONS:
        rows = [make_run(q, name, method, verify, p_ret, p_ok, rng) for q in qs]
        (out / "runs" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"mock questions and runs -> {out}")


if __name__ == "__main__":
    main()
