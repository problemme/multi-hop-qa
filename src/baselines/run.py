"""Run IRCoT or ReAct over a dataset and write one Run per line (JSONL).

    PYTHONPATH=src python -m baselines.run --dataset morehopqa --method ircot \
        --index-root /content/drive/MyDrive/557_final/indexes \
        --out /content/drive/MyDrive/557_final/runs/ircot_smoke.jsonl --limit 10

MPR (main experiments) uses one BM25 index per user; each question searches its own user's index:

    PYTHONPATH=src python -m baselines.run --dataset mpr --users 0 1 2 --method react --verifier gemma \
        --qids-file /content/drive/MyDrive/557_final/splits/mpr_qids/pilot.txt \
        --index-root /content/drive/MyDrive/557_final/indexes \
        --out /content/drive/MyDrive/557_final/runs/mpr_react_verify_pilot.jsonl

The qid files come from `evaluation.splits --dataset mpr --qids-dir ...` (pilot.txt, dev.txt, eval.txt).
Without --qids-file, --split dev|test and --hops 3 4 5 select questions directly.

Re-running with the same --out skips questions already written, so an interrupted Colab run
can resume. Every line records the code commit, model revision, index version and settings.

--backend ollama --model <tag> uses a model served by Ollama (e.g. on Turing).
--fake-llm replaces Qwen with a stub that always gives up (an abstention), to test the pipeline without a GPU.
--verifier module:function plugs in a verifier, e.g. --verifier verification:verify.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .controllers import CONTROLLERS, Controller
from .llm import OllamaLLM, QwenLLM, ScriptedLLM

REPO = Path(__file__).resolve().parents[2]


def code_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def check_ollama_digest(llm, cfg: dict) -> str | None:
    """An error message if the served model's digest differs from the one pinned in the config.

    configs/pilot.yaml `ollama_digests` maps Ollama tags to the content digest of the weights used in
    the pilots. A tag can be re-pulled with different weights, so a mismatch stops the run.
    """
    pinned = (cfg.get("ollama_digests") or {}).get(llm.name)
    if pinned and llm.revision != pinned:
        return (f"{llm.name}: Ollama serves digest {llm.revision}, config pins {pinned}. "
                "Pull the pinned weights or update ollama_digests.")
    return None


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


def load_verifier(spec: str | None, cfg: dict | None = None, ollama_url: str | None = None,
                  num_thread: int | None = None):
    """verifier_backend "hf" (default) loads Gemma with Transformers; "ollama" asks the Ollama server
    at ollama_url for the tag in `verifier` (used for Gemma sizes too large for FP16 beside Qwen).
    verifier_kind "minicheck" (Ollama only) uses MiniCheck's yes/no check instead of Gemma's prompt.
    verifier_think (Ollama: false, true or "low"/"medium"/"high") and verifier_max_new_tokens tune
    reasoning verifiers such as gpt-oss."""
    if not spec:
        return None
    if spec in {"gemma", "verification", "verification:verify"}:
        from verification import DEFAULT_MODEL, GemmaVerifier

        cfg = cfg or {}
        model = cfg.get("verifier", DEFAULT_MODEL)
        check = cfg.get("verifier_check_calculations", True)
        if cfg.get("verifier_backend", "hf") == "ollama":
            backend = OllamaLLM(model, ollama_url or "http://127.0.0.1:11434", num_thread=num_thread,
                                seed=cfg.get("seed", 42), enable_thinking=cfg.get("verifier_think", False))
            if problem := check_ollama_digest(backend, cfg):
                sys.exit(problem)
            if cfg.get("verifier_kind") == "minicheck":
                from verification.minicheck import MiniCheckVerifier
                return MiniCheckVerifier(model, backend.revision, backend=backend, check_calculations=check)
            budget = {"max_new_tokens": cfg["verifier_max_new_tokens"]} if "verifier_max_new_tokens" in cfg else {}
            return GemmaVerifier(model, backend.revision, backend=backend, check_calculations=check, **budget)
        return GemmaVerifier(model, cfg.get("verifier_revision"),
                             dtype=cfg.get("inference_dtype", "auto"), check_calculations=check)
    module, _, func = spec.partition(":")
    return getattr(importlib.import_module(module), func or "verify")


def fake_llm() -> ScriptedLLM:
    def reply(messages):
        system = messages[0]["content"]
        if system.startswith("You answer multi-hop questions by searching"):
            return "Thought: I cannot tell.\nAction: Finish[unknown]"
        return "So the answer is: unknown"
    return ScriptedLLM(reply, name="fake")


def build_controller(method: str, llm, retriever, cfg: dict, verifier=None, scope: str = "corpus",
                     log_prompts: bool = False, repair_all: bool = False) -> Controller:
    extra = {"max_misses": cfg["max_misses"]} if method == "react" and "max_misses" in cfg else {}
    return CONTROLLERS[method](
        llm, retriever, verifier=verifier, top_k=cfg.get("top_k", 5), max_hops=cfg.get("max_hops", 6),
        max_repairs_per_hop=cfg.get("max_repairs_per_hop", 1), restrict_to_oracle=(scope == "article"),
        log_prompts=log_prompts, repair_all=repair_all, **extra)


def done_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["question_id"] for line in f if line.strip()}


def mpr_corpora(questions: list[dict], index_root: str) -> dict[str, str]:
    """Open every MPR user index the questions need, up front, and return {corpus: index_version}."""
    from retrieval import retriever_for

    return {q["corpus"]: retriever_for(q, index_root).version
            for q in sorted(questions, key=lambda q: q["corpus"])}


def run_all(controller: Controller, questions: list[dict], out: Path, extra: dict) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_qids(out)
    todo = [q for q in questions if q["qid"] not in skip]
    print(f"{len(questions)} questions, {len(skip)} already in {out}, {len(todo)} to run", flush=True)
    stats = {"ran": 0, "errors": 0, "abstained": 0}
    with out.open("a") as f:
        for i, q in enumerate(todo, 1):
            t0 = time.time()
            try:
                run = controller.run(q)
                record = run.to_dict()
                stats["abstained"] += run.abstained
            except Exception as e:  # keep going; the error is recorded and the qid can be re-run
                stats["errors"] += 1
                record = {"question_id": q["qid"], "method": controller.label, "error": repr(e),
                          "traceback": traceback.format_exc()}
            record["config"] = {**record.get("config", {}), **extra}
            record["code_commit"] = extra["code_commit"]
            record["seconds"] = round(time.time() - t0, 2)
            record["latency_seconds"] = record["seconds"]
            if "error" in record:
                # Do not write errored questions, so a resume retries them; log to stderr instead.
                print(f"[{i}/{len(todo)}] {q['qid']} ERROR {record['error']}", file=sys.stderr, flush=True)
                continue
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            stats["ran"] += 1
            print(f"[{i}/{len(todo)}] {q['qid']} -> {record['final_answer']!r} "
                  f"({len(record['steps'])} steps, {record['retrieval_calls']} retrievals, "
                  f"{record['seconds']}s)", flush=True)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["morehopqa", "meqa", "mpr"])
    ap.add_argument("--method", required=True, choices=sorted(CONTROLLERS))
    ap.add_argument("--index-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(REPO / "configs" / "pilot.yaml"))
    ap.add_argument("--split", default=None,
                    help="MEQA: train/dev/test; MPR: dev/test/spare; MoreHopQA has none")
    ap.add_argument("--users", type=int, nargs="+", default=None, help="MPR: users to keep, e.g. 0 1 2")
    ap.add_argument("--hops", type=int, nargs="+", default=None, help="MPR: hop counts to keep, e.g. 3 4 5")
    ap.add_argument("--qids-file", default=None, help="text file with one qid per line")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scope", choices=["corpus", "article"], default=None,
                    help="retrieve from the whole corpus or the question's own passages "
                         "(default: article for MEQA, corpus for MoreHopQA; MPR: corpus = the user's index)")
    ap.add_argument("--verifier", default=None, help="gemma (uses model and revision from --config), or module:function")
    ap.add_argument("--control", action="store_true",
                    help="retrieval-matched control: one query rewrite + retrieval per hop, no verifier "
                         "(recorded as <method>+rewrite)")
    ap.add_argument("--top-k", type=int, default=None, help="override top_k from --config")
    ap.add_argument("--max-hops", type=int, default=None, help="override max_hops from --config")
    ap.add_argument("--max-misses", type=int, default=None, help="ReAct: override max_misses from --config")
    ap.add_argument("--fake-llm", action="store_true")
    ap.add_argument("--backend", choices=["hf", "ollama"], default="hf",
                    help="hf = transformers (config generator/generator_revision); ollama = a running Ollama server")
    ap.add_argument("--ollama-url", default=os.environ.get("LLM_NATIVE_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"), help="Ollama tag (backend ollama)")
    ap.add_argument("--num-thread", type=int, default=int(os.environ.get("CLAD_LLM_NUM_THREAD", 0)) or None)
    ap.add_argument("--log-prompts", action="store_true", help="store full prompts in the trace")
    args = ap.parse_args(argv)

    from retrieval import load_questions, load_retriever, retriever_for

    cfg = load_config(args.config)
    for key in ("top_k", "max_hops", "max_misses"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.control and args.verifier:
        sys.exit("--control is the no-verifier condition; drop --verifier")
    mpr = args.dataset == "mpr"
    if (args.users or args.hops) and not mpr:
        sys.exit("--users and --hops apply to MPR only")
    if mpr and args.scope == "article":
        sys.exit("MPR has no article scope: each question already searches only its user's index")
    scope = args.scope or ("article" if args.dataset == "meqa" else "corpus")
    # Gold fields (including MPR hop counts) are removed; the filters run before that.
    questions = load_questions(args.dataset, args.index_root, split=args.split,
                               users=args.users, n_hops=args.hops)
    if args.qids_file:
        wanted = [line.strip() for line in Path(args.qids_file).read_text().splitlines() if line.strip()]
        by_id = {q["qid"]: q for q in questions}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            sys.exit(f"{len(missing)} qids not found, e.g. {missing[:3]}")
        questions = [by_id[w] for w in wanted]
    if args.limit:
        questions = questions[:args.limit]

    if not questions:
        sys.exit("no questions selected; check --index-root, --split, --users and --hops")

    if mpr:
        index_version = mpr_corpora(questions, args.index_root)  # fails now if a user index is missing
        root = args.index_root
        retriever = lambda q: retriever_for(q, root)  # noqa: E731
    else:
        retriever = load_retriever(args.dataset, args.index_root)
        index_version = retriever.version
    if args.fake_llm:
        llm = fake_llm()
    elif args.backend == "ollama":
        if not args.model:
            sys.exit("--model (an Ollama tag) is required with --backend ollama")
        llm = OllamaLLM(args.model, args.ollama_url, num_thread=args.num_thread, seed=cfg.get("seed", 42))
        if problem := check_ollama_digest(llm, cfg):
            sys.exit(problem)
    else:
        try:
            import torch
            torch.manual_seed(cfg.get("seed", 42))
        except ImportError:
            pass
        llm = QwenLLM(cfg.get("generator", "Qwen/Qwen3.5-4B"),
                      revision=cfg.get("generator_revision"), dtype=cfg.get("inference_dtype", "auto"))
    controller = build_controller(args.method, llm, retriever, cfg, load_verifier(args.verifier, cfg, args.ollama_url, args.num_thread), scope,
                                  args.log_prompts, repair_all=args.control)
    extra = {"dataset": args.dataset, "split": args.split, "scope": scope,
             "index_version": index_version, "generator": llm.name, "seed": cfg.get("seed"),
             "verifier": args.verifier, "code_commit": code_commit()}
    if mpr:
        extra.update(users=args.users, hops=args.hops)
    extra["transformers_dtype"] = cfg.get("inference_dtype", "auto")
    stats = run_all(controller, questions, Path(args.out), extra)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
