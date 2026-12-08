"""Fixed, seeded evaluation splits.

MoreHopQA has no official split. We split by group_id (questions derived from the same original
2-hop question), so related questions never land on both sides: dev (prompt design) and eval
(final numbers). MEQA keeps its official split: dev for prompt design, test for final numbers.
MPR keeps its released folds (fold_tag 0 = dev, 1 = test -> eval, 2 = spare, unused), restricted to
the chosen users and hop counts; --eval-per-hop optionally draws a fixed sample of N eval questions
per user and hop count. All get a fixed pilot drawn from dev (configs/pilot.yaml: pilot_size, seed);
for MPR the pilot is spread evenly over the (user, hop count) cells.

Usage (from the repo root):
  PYTHONPATH=src python -m evaluation.splits \
      --questions /content/drive/MyDrive/557_final/indexes/morehopqa/questions.jsonl \
      --dataset morehopqa --dev-fraction 0.2 --pilot-size 50 --seed 42 \
      --out /content/drive/MyDrive/557_final/splits/morehopqa_splits.json

  PYTHONPATH=src python -m evaluation.splits \
      --questions /content/drive/MyDrive/557_final/indexes/mpr_u{0,1,2}/questions.jsonl \
      --dataset mpr --users 0 1 2 --hops 3 4 5 --pilot-size 45 --seed 42 \
      --out /content/drive/MyDrive/557_final/splits/mpr_splits.json \
      --qids-dir /content/drive/MyDrive/557_final/splits/mpr_qids

--qids-dir writes pilot.txt, dev.txt and eval.txt (one qid per line) for baselines.run --qids-file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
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


def _spread_sample(ids_by_cell: dict, total: int, seed: int) -> list[str]:
    """Take `total` ids round-robin over the cells (each cell shuffled with the seed)."""
    rng = random.Random(seed)
    queues = []
    for cell in sorted(ids_by_cell):
        ids = sorted(ids_by_cell[cell])
        rng.shuffle(ids)
        queues.append(ids)
    out, i = [], 0
    while len(out) < total and any(queues):
        q = queues[i % len(queues)]
        if q:
            out.append(q.pop())
        i += 1
    return sorted(out)


def _mpr_assignment(questions, users, n_hops, eval_per_hop, seed) -> dict[str, str]:
    keep_users = None if users is None else set(users)
    keep_hops = None if n_hops is None else set(n_hops)
    assignment, eval_cells = {}, defaultdict(list)
    for q in questions:
        inside = (keep_users is None or q.get("user") in keep_users) and \
                 (keep_hops is None or q.get("n_hops") in keep_hops)
        split = {"dev": "dev", "test": "eval"}.get(q.get("split"), "unused") if inside else "unused"
        assignment[q["qid"]] = split
        if split == "eval":
            eval_cells[(q.get("user"), q.get("n_hops"))].append(q["qid"])
    if eval_per_hop is not None:
        rng = random.Random(seed)
        for cell in sorted(eval_cells, key=str):
            ids = sorted(eval_cells[cell])
            rng.shuffle(ids)
            for qid in ids[eval_per_hop:]:
                assignment[qid] = "unused"
    return assignment


def make_splits(questions: list[dict], dataset: str, dev_fraction: float = 0.2,
                pilot_size: int = 50, seed: int = 42, users: list[int] | None = None,
                n_hops: list[int] | None = None, eval_per_hop: int | None = None) -> dict:
    rng = random.Random(seed)
    if dataset == "mpr":
        assignment = _mpr_assignment(questions, users, n_hops, eval_per_hop, seed)
    elif dataset == "meqa":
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
    if dataset == "mpr":
        cell = {q["qid"]: (q.get("user"), q.get("n_hops")) for q in questions}
        by_cell = defaultdict(list)
        for qid in dev_ids:
            by_cell[cell[qid]].append(qid)
        pilot = _spread_sample(by_cell, min(pilot_size, len(dev_ids)), seed)
    else:
        pilot = sorted(random.Random(seed).sample(dev_ids, min(pilot_size, len(dev_ids))))
    sizes = defaultdict(int)
    for s in assignment.values():
        sizes[s] += 1
    out = {"dataset": dataset, "seed": seed,
           "dev_fraction": dev_fraction if dataset == "morehopqa" else None,
           "sizes": dict(sizes) | {"pilot": len(pilot)}, "leakage": leakage(questions, assignment),
           "pilot": pilot, "assignment": assignment}
    if dataset == "mpr":
        hops = {q["qid"]: q.get("n_hops") for q in questions}
        out |= {"users": users, "n_hops": n_hops, "eval_per_hop": eval_per_hop,
                "per_hop": {name: dict(sorted(Counter(hops[q] for q in ids_for(out, name)).items()))
                            for name in ("pilot", "dev", "eval")}}
    return out


def ids_for(splits: dict, name: str) -> set[str]:
    if name == "pilot":
        return set(splits["pilot"])
    return {q for q, s in splits["assignment"].items() if s == name}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, nargs="+",
                    help="questions.jsonl from retrieval.build (MPR: one per user, e.g. mpr_u0..2)")
    ap.add_argument("--dataset", required=True, choices=["morehopqa", "meqa", "mpr"])
    ap.add_argument("--dev-fraction", type=float, default=0.2, help="MoreHopQA only")
    ap.add_argument("--pilot-size", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--users", type=int, nargs="+", help="MPR: users to keep, e.g. 0 1 2")
    ap.add_argument("--hops", type=int, nargs="+", help="MPR: hop counts to keep, e.g. 3 4 5")
    ap.add_argument("--eval-per-hop", type=int, default=None,
                    help="MPR: keep N eval questions per user and hop count (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qids-dir", help="also write pilot.txt, dev.txt, eval.txt (one qid per line)")
    a = ap.parse_args(argv)
    sha = hashlib.sha256()
    qs = []
    for path in a.questions:
        sha.update(Path(path).read_bytes())
        qs += read_jsonl(path)
    out = make_splits(qs, a.dataset, a.dev_fraction, a.pilot_size, a.seed,
                      users=a.users, n_hops=a.hops, eval_per_hop=a.eval_per_hop)
    out["questions_files"] = [str(p) for p in a.questions]
    out["questions_sha256"] = sha.hexdigest()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    if a.qids_dir:
        d = Path(a.qids_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name in ("pilot", "dev", "eval"):
            (d / f"{name}.txt").write_text("".join(f"{q}\n" for q in sorted(ids_for(out, name))))
    print(f"{a.dataset}: {out['sizes']}, groups crossing splits: {out['leakage']['groups_crossing_splits']} -> {a.out}")
    if "per_hop" in out:
        print(f"  per hop count: {out['per_hop']}")


if __name__ == "__main__":
    main()
