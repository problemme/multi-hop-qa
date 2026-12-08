"""One command: Run logs -> per-question scores, aggregates with CIs, paired comparisons, error analysis.

Usage (from the repo root):
  PYTHONPATH=src python -m evaluation.evaluate \
      --questions /content/drive/MyDrive/557_final/indexes/morehopqa/questions.jsonl \
      --splits    /content/drive/MyDrive/557_final/splits/morehopqa_splits.json --split pilot \
      --runs ircot=runs/ircot.jsonl react=runs/react.jsonl \
             ircot_verify=runs/ircot_verify.jsonl react_verify=runs/react_verify.jsonl \
      --compare ircot_verify:ircot react_verify:react \
      --cost-config configs/cost.yaml --out outputs/eval/morehopqa_pilot

MPR: pass every user's questions file, e.g. --questions .../indexes/mpr_u{0,1,2}/questions.jsonl,
and the splits file from `evaluation.splits --dataset mpr`. Answers are compared as numbers or dates
(metrics.mpr_match); results are also broken down by hop count.

--runs takes NAME=path (or just a path; the name is then config["name"] or the file name).
--compare takes NEW:BASELINE pairs. Comparisons use only questions present in every condition.

Writes to --out: per_question.csv, summary.json, summary.md, review_sample.csv, accuracy.png,
accuracy_vs_cost.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .cost import estimate, load_assumptions
from .failures import categorize, counts, export_review_sample, flips
from .metrics import article_hit, evidence_recall, exact_match, f1_score, hop_scores, lenient_match, mpr_match
from .runs import load_gold, load_runs
from .splits import ids_for
from .stats import bootstrap_mean_ci, paired_bootstrap

AGG = ["em", "f1", "lenient", "abstained", "hop_accuracy", "all_hops_correct", "evidence_recall", "article_hit",
       "retrieval_calls", "n_steps", "total_tokens", "latency_seconds", "repair_count",
       "gpu_cost_usd", "token_cost_usd"]
PAIRED = ["em", "f1", "lenient", "abstained", "total_tokens", "retrieval_calls", "latency_seconds", "gpu_cost_usd"]


def score(run, q: dict, assumptions: dict, empty_answers: str, num_rel_tol: float = 0.0) -> dict | None:
    golds = [g for g in (q.get("answers") or [q.get("answer")]) if g not in (None, "")]
    pred = None if run.abstained else run.final_answer
    if not golds:
        if empty_answers == "exclude":
            return None
        em = f1 = lenient = float(run.abstained)   # "abstain": correct only if the system abstained
    elif q.get("dataset") == "mpr":
        # Numbers and dates: token overlap means nothing here, so F1 and lenient equal EM.
        em = f1 = lenient = mpr_match(pred, q, num_rel_tol)
    else:
        em, f1, lenient = exact_match(pred, golds), f1_score(pred, golds), lenient_match(pred, golds)
    hops = hop_scores(run.steps, q.get("hops") or [])
    r = {
        "condition": run.condition, "question_id": run.question_id, "method": run.method,
        "prediction": run.final_answer, "gold": golds, "abstained": float(run.abstained),
        "em": em, "f1": f1, "lenient": lenient, "hop_accuracy": hops["hop_accuracy"], "all_hops_correct": hops["all_hops_correct"],
        "evidence_recall": evidence_recall(run.passage_ids, q.get("gold_doc_ids")),
        "article_hit": article_hit(run.passage_ids, q.get("gold_article_id")),
        "retrieval_calls": run.retrieval_calls, "n_steps": len(run.steps),
        "input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
        "total_tokens": run.input_tokens + run.output_tokens, "latency_seconds": run.latency_seconds,
        "repair_count": run.repair_count, "status": run.status, "verdicts": run.verdicts,
        "reasoning_type": q.get("reasoning_type"), "answer_type": q.get("answer_type"),
        "n_hops": q.get("n_hops") or hops["n_hops"] or None, "user": q.get("user"),
        **estimate(run.input_tokens, run.output_tokens, run.latency_seconds, assumptions),
    }
    r["category"] = categorize(r)
    return r


def _parse_run_arg(arg: str) -> tuple[str | None, str]:
    if "=" in arg and not Path(arg).exists():
        name, path = arg.split("=", 1)
        return name, path
    return None, arg


def evaluate(a) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = load_gold(a.questions)
    keep = None
    if a.splits:
        keep = ids_for(json.loads(Path(a.splits).read_text()), a.split)
    assumptions = load_assumptions(a.cost_config)

    rows, warnings, by_cond, provenance = [], [], defaultdict(dict), defaultdict(lambda: defaultdict(set))
    for arg in a.runs:
        name, path = _parse_run_arg(arg)
        runs, w = load_runs(path, name)
        warnings += w
        for run in runs:
            if keep is not None and run.question_id not in keep:
                continue
            if run.question_id not in gold:
                warnings.append(f"{path}: {run.question_id} not in the questions file; skipped")
                continue
            r = score(run, gold[run.question_id], assumptions, a.empty_answers, a.num_rel_tol)
            if r is None:
                continue
            rows.append(r)
            by_cond[r["condition"]][r["question_id"]] = r
            p = provenance[r["condition"]]
            p["code_commit"].add(str(run.code_commit))
            p["model_revisions"].add(json.dumps(run.model_revisions, sort_keys=True))
            p["config"].add(json.dumps(run.config, sort_keys=True))

    common = set.intersection(*(set(d) for d in by_cond.values())) if by_cond else set()
    for c, d in by_cond.items():
        if len(d) > len(common):
            warnings.append(f"{c}: {len(d) - len(common)} questions missing from other conditions; "
                            f"aggregates use the {len(common)} shared questions")
        for k, v in provenance[c].items():
            if len(v) > 1:
                warnings.append(f"{c}: {len(v)} different {k} values within one condition")
    qs = sorted(common)
    shared = [r for r in rows if r["question_id"] in common]

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv), "questions_files": [str(p) for p in a.questions],
        "num_rel_tol": a.num_rel_tol, "split": a.split if a.splits else None,
        "empty_answers": a.empty_answers, "n_questions": len(qs), "cost_assumptions": assumptions,
        "provenance": {c: {k: sorted(v) for k, v in p.items()} for c, p in provenance.items()},
        "conditions": {c: {m: bootstrap_mean_ci([d[q][m] for q in qs], a.n_boot, seed=a.seed) for m in AGG}
                       for c, d in sorted(by_cond.items())},
        "by_reasoning_type": _by_type(shared, "reasoning_type"),
        "by_n_hops": _by_type(shared, "n_hops"),
        "comparisons": [], "flips": {}, "failure_counts": counts(shared), "warnings": warnings,
    }
    for pair in a.compare or []:
        new, base = pair.split(":")
        if new not in by_cond or base not in by_cond:
            warnings.append(f"--compare {pair}: unknown condition (have {sorted(by_cond)})")
            continue
        for m in PAIRED:
            x = [by_cond[base][q][m] for q in qs]
            y = [by_cond[new][q][m] for q in qs]
            if qs and all(v is not None for v in x + y):
                summary["comparisons"].append({"new": new, "baseline": base, "metric": m,
                                               **paired_bootstrap(x, y, a.n_boot, seed=a.seed)})
        summary["flips"][f"{base} -> {new}"] = flips({q: by_cond[base][q] for q in qs},
                                                    {q: by_cond[new][q] for q in qs})

    _write_csv(rows, out / "per_question.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "summary.md").write_text(_markdown(summary))
    n_review = export_review_sample(shared, out / "review_sample.csv", a.review_per_category, a.seed)
    _plots(summary, out)
    print(f"{len(rows)} rows, {len(by_cond)} conditions, {len(qs)} shared questions, "
          f"{n_review} to review, {len(warnings)} warnings -> {out}")
    for w in warnings[:20]:
        print("  warning:", w)
    return summary


def _by_type(rows, key):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(key) not in (None, ""):
            acc[r["condition"]][r[key]].append(r)
    return {c: {t: {"em": sum(x["em"] for x in v) / len(v),
                    "abstained": sum(x["abstained"] for x in v) / len(v), "n": len(v)}
                for t, v in sorted(d.items())} for c, d in acc.items()}


def _write_csv(rows, path):
    fields = ["condition", "question_id", "method", "prediction", "gold", "abstained", "em", "f1", "lenient",
              "hop_accuracy", "all_hops_correct", "evidence_recall", "article_hit", "category", "status",
              "verdicts", "repair_count", "retrieval_calls", "n_steps", "input_tokens", "output_tokens",
              "total_tokens", "latency_seconds", "gpu_cost_usd", "token_cost_usd", "reasoning_type", "answer_type",
              "n_hops", "user"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "gold": " | ".join(r["gold"]), "verdicts": " > ".join(r["verdicts"])})


def _ci(c, pct=False, d=2):
    if not c or c["mean"] is None:
        return "n/a"
    k = 100 if pct else 1
    d = 1 if pct else d
    return f"{c['mean'] * k:.{d}f} [{c['ci_low'] * k:.{d}f}, {c['ci_high'] * k:.{d}f}]"


def _markdown(s) -> str:
    L = [f"# Evaluation summary ({s['split'] or 'all'} questions, n = {s['n_questions']})", "",
         "Means with 95% bootstrap CIs. Abstentions count as incorrect.", "",
         "## Accuracy", "", "| Condition | EM % | F1 % | Lenient % | Abstained % | Hop acc. % | All hops % | Evidence recall % | Article hit % |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, m in s["conditions"].items():
        L.append(f"| {c} | {_ci(m['em'], 1)} | {_ci(m['f1'], 1)} | {_ci(m['lenient'], 1)} | {_ci(m['abstained'], 1)} | "
                 f"{_ci(m['hop_accuracy'], 1)} | {_ci(m['all_hops_correct'], 1)} | "
                 f"{_ci(m['evidence_recall'], 1)} | {_ci(m['article_hit'], 1)} |")
    L += ["", "## Cost per question", "", "| Condition | Tokens | Retrieval calls | Steps | Repairs | Latency (s) | GPU cost ($) | Token cost ($) |",
          "|---|---|---|---|---|---|---|---|"]
    for c, m in s["conditions"].items():
        L.append(f"| {c} | {_ci(m['total_tokens'], d=0)} | {_ci(m['retrieval_calls'])} | {_ci(m['n_steps'])} | "
                 f"{_ci(m['repair_count'])} | {_ci(m['latency_seconds'])} | {_ci(m['gpu_cost_usd'], d=4)} | "
                 f"{_ci(m['token_cost_usd'], d=4)} |")
    if s["comparisons"]:
        L += ["", "## Paired differences (new minus baseline, same questions)", "",
              "| New vs baseline | Metric | Difference | 95% CI | p |", "|---|---|---|---|---|"]
        for r in s["comparisons"]:
            k = 100 if r["metric"] in ("em", "f1", "lenient", "abstained") else 1
            d = 4 if "cost" in r["metric"] else 2
            L.append(f"| {r['new']} vs {r['baseline']} | {r['metric']} | {r['diff'] * k:+.{d}f} | "
                     f"[{r['ci_low'] * k:+.{d}f}, {r['ci_high'] * k:+.{d}f}] | {r['p_value']:.3f} |")
        L += ["", "## Per-question flips (EM)", "", "| Change | fixed | broken | both correct | both wrong |",
              "|---|---|---|---|---|"]
        for k, v in s["flips"].items():
            L.append(f"| {k} | {v['fixed']} | {v['broken']} | {v['both_correct']} | {v['both_wrong']} |")
    cats = sorted({k for v in s["failure_counts"].values() for k in v})
    if cats:
        L += ["", "## Failure categories", "", "| Condition | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
        L += [f"| {c} | " + " | ".join(str(v.get(k, 0)) for k in cats) + " |" for c, v in s["failure_counts"].items()]
    if s.get("by_n_hops"):
        L += ["", "## EM by hop count (abstained % in brackets)", ""]
        for c, d in s["by_n_hops"].items():
            L.append(f"- **{c}**: " + ", ".join(f"{t} hops {v['em'] * 100:.1f}% ({v['abstained'] * 100:.0f}%, n={v['n']})"
                                                for t, v in d.items()))
    if s["by_reasoning_type"]:
        L += ["", "## EM by reasoning type", ""]
        for c, d in s["by_reasoning_type"].items():
            L.append(f"- **{c}**: " + ", ".join(f"{t} {v['em'] * 100:.1f}% (n={v['n']})" for t, v in d.items()))
    L += ["", "## Cost assumptions", "", "```json", json.dumps(s["cost_assumptions"], indent=1), "```"]
    if s["warnings"]:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in s["warnings"]]
    return "\n".join(L) + "\n"


def _plots(s, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    conds = list(s["conditions"])
    if not conds or not s["n_questions"]:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for j, m in enumerate(["em", "f1"]):
        cis = [s["conditions"][c][m] for c in conds]
        means = [c["mean"] * 100 for c in cis]
        err = [[mu - c["ci_low"] * 100 for mu, c in zip(means, cis)], [c["ci_high"] * 100 - mu for mu, c in zip(means, cis)]]
        ax.bar([i + (j - 0.5) * 0.38 for i in range(len(conds))], means, 0.38, yerr=err, capsize=4, label=m.upper())
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("Score (%)")
    ax.set_title("Answer accuracy (95% bootstrap CI)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for c in conds:
        x, y = s["conditions"][c]["total_tokens"]["mean"], s["conditions"][c]["f1"]["mean"]
        if x is not None and y is not None:
            ax.scatter(x, y * 100, s=60)
            ax.annotate(c, (x, y * 100), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Mean tokens per question")
    ax.set_ylabel("F1 (%)")
    ax.set_title("Accuracy vs. cost")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_cost.png", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, nargs="+",
                    help="questions.jsonl (with gold) from retrieval.build; MPR: one per user")
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=path.jsonl, one per condition")
    ap.add_argument("--splits", help="splits JSON from evaluation.splits")
    ap.add_argument("--split", default="dev", choices=["pilot", "dev", "eval"])
    ap.add_argument("--compare", nargs="*", help="NEW:BASELINE pairs")
    ap.add_argument("--cost-config", default=None)
    ap.add_argument("--empty-answers", default="exclude", choices=["exclude", "abstain"],
                    help="MEQA questions with no gold answer: drop them, or count abstaining as correct")
    ap.add_argument("--num-rel-tol", type=float, default=0.0,
                    help="MPR numbers: also accept |pred - gold| <= tol * |gold| (default 0: exact after rounding)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--review-per-category", type=int, default=10)
    ap.add_argument("--out", required=True)
    evaluate(ap.parse_args(argv))


if __name__ == "__main__":
    main()
