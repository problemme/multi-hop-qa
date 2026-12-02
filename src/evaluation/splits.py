"""Fixed, seeded evaluation splits.

MoreHopQA has no official split. We split by group_id (questions derived from the same original
2-hop question), so related questions never land on both sides: dev (prompt design) and eval
(final numbers). MEQA keeps its official split: dev for prompt design, test for final numbers.
Both also get a fixed 50-question pilot drawn from dev (configs/pilot.yaml: pilot_size, seed).

Usage (from the repo root):
  PYTHONPATH=src python -m evaluation.splits \
      --questions /content/drive/MyDrive/557_final/indexes/morehopqa/questions.jsonl \
      --dataset morehopqa --dev-fraction 0.2 --pilot-size 50 --seed 42 \
      --out /content/drive/MyDrive/557_final/splits/morehopqa_splits.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .runs import read_jsonl


def leakage(questions: list[dict], assignment: dict[str, str]) -> dict:
    """Groups whose questions fall in more than one split (should be 0)."""
    by_group = defaultdict(set)
    for q in questions:
        if q["qid"] in assignment:
            by_group[q.get("group_id", q["qid"])].add(assignment[q["qid"]])
    crossing = sorted(g for g, s in by_group.items() if len(s) > 1)
    return {"groups_crossing_splits": len(crossing), "examples": crossing[:5]}


def make_splits(questions: list[dict], dataset: str, dev_fraction: float = 0.2,
                pilot_size: int = 50, seed: int = 42) -> dict:
    rng = random.Random(seed)
    if dataset == "meqa":
        # Official split: dev for prompt design, test for the final numbers (train is unused).
        assignment = {q["qid"]: {"dev": "dev", "test": "eval"}.get(q["split"], "unused")
                      for q in questions}
    else:
        groups = sorted({q.get("group_id", q["qid"]) for q in questions})
        rng.shuffle(groups)
        n_dev = round(len(groups) * dev_fraction)
        dev_groups = set(groups[:n_dev])
        assignment = {q["qid"]: "dev" if q.get("group_id", q["qid"]) in dev_groups else "eval"
                      for q in questions}
    dev_ids = sorted(q for q, s in assignment.items() if s == "dev")
    pilot = sorted(random.Random(seed).sample(dev_ids, min(pilot_size, len(dev_ids))))
    sizes = defaultdict(int)
    for s in assignment.values():
        sizes[s] += 1
    return {"dataset": dataset, "seed": seed, "dev_fraction": dev_fraction if dataset != "meqa" else None,
            "sizes": dict(sizes) | {"pilot": len(pilot)}, "leakage": leakage(questions, assignment),
            "pilot": pilot, "assignment": assignment}


def ids_for(splits: dict, name: str) -> set[str]:
    if name == "pilot":
        return set(splits["pilot"])
    return {q for q, s in splits["assignment"].items() if s == name}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="questions.jsonl from retrieval.build")
    ap.add_argument("--dataset", required=True, choices=["morehopqa", "meqa"])
    ap.add_argument("--dev-fraction", type=float, default=0.2)
    ap.add_argument("--pilot-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = Path(a.questions).read_bytes()
    qs = read_jsonl(a.questions)
    out = make_splits(qs, a.dataset, a.dev_fraction, a.pilot_size, a.seed)
    out["questions_sha256"] = hashlib.sha256(raw).hexdigest()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{a.dataset}: {out['sizes']}, groups crossing splits: {out['leakage']['groups_crossing_splits']} -> {a.out}")


if __name__ == "__main__":
    main()
