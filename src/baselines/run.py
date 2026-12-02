"""Run IRCoT or ReAct over a dataset and write one Run per line (JSONL).

    PYTHONPATH=src python -m baselines.run --dataset morehopqa --method ircot \
        --index-root /content/drive/MyDrive/557_final/indexes \
        --out /content/drive/MyDrive/557_final/runs/ircot_smoke.jsonl --limit 10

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


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


def load_verifier(spec: str | None, cfg: dict | None = None):
    if not spec:
        return None
    if spec in {"gemma", "verification", "verification:verify"}:
        from verification import DEFAULT_MODEL, GemmaVerifier

        cfg = cfg or {}
        return GemmaVerifier(cfg.get("verifier", DEFAULT_MODEL), cfg.get("verifier_revision"),
                             dtype=cfg.get("inference_dtype", "auto"))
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
                     log_prompts: bool = False) -> Controller:
    return CONTROLLERS[method](
        llm, retriever, verifier=verifier, top_k=cfg.get("top_k", 5), max_hops=cfg.get("max_hops", 6),
        max_repairs_per_hop=cfg.get("max_repairs_per_hop", 1), restrict_to_oracle=(scope == "article"),
        log_prompts=log_prompts)


def done_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["question_id"] for line in f if line.strip()}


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
    ap.add_argument("--dataset", required=True, choices=["morehopqa", "meqa"])
    ap.add_argument("--method", required=True, choices=sorted(CONTROLLERS))
    ap.add_argument("--index-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(REPO / "configs" / "pilot.yaml"))
    ap.add_argument("--split", default=None, help="train/dev/test (MEQA only; MoreHopQA has none)")
    ap.add_argument("--qids-file", default=None, help="text file with one qid per line")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scope", choices=["corpus", "article"], default=None,
                    help="retrieve from the whole corpus or the question's own passages "
                         "(default: article for MEQA, corpus for MoreHopQA)")
    ap.add_argument("--verifier", default=None, help="gemma (uses model and revision from --config), or module:function")
    ap.add_argument("--fake-llm", action="store_true")
    ap.add_argument("--backend", choices=["hf", "ollama"], default="hf",
                    help="hf = transformers (config generator/generator_revision); ollama = a running Ollama server")
    ap.add_argument("--ollama-url", default=os.environ.get("LLM_NATIVE_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"), help="Ollama tag (backend ollama)")
    ap.add_argument("--num-thread", type=int, default=int(os.environ.get("CLAD_LLM_NUM_THREAD", 0)) or None)
    ap.add_argument("--log-prompts", action="store_true", help="store full prompts in the trace")
    args = ap.parse_args(argv)

    from retrieval import load_questions, load_retriever

    cfg = load_config(args.config)
    scope = args.scope or ("article" if args.dataset == "meqa" else "corpus")
    questions = load_questions(args.dataset, args.index_root, split=args.split)  # gold fields removed
    if args.qids_file:
        wanted = [line.strip() for line in Path(args.qids_file).read_text().splitlines() if line.strip()]
        by_id = {q["qid"]: q for q in questions}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            sys.exit(f"{len(missing)} qids not found, e.g. {missing[:3]}")
        questions = [by_id[w] for w in wanted]
    if args.limit:
        questions = questions[:args.limit]

    retriever = load_retriever(args.dataset, args.index_root)
    if args.fake_llm:
        llm = fake_llm()
    elif args.backend == "ollama":
        if not args.model:
            sys.exit("--model (an Ollama tag) is required with --backend ollama")
        llm = OllamaLLM(args.model, args.ollama_url, num_thread=args.num_thread, seed=cfg.get("seed", 42))
    else:
        try:
            import torch
            torch.manual_seed(cfg.get("seed", 42))
        except ImportError:
            pass
        llm = QwenLLM(cfg.get("generator", "Qwen/Qwen3.5-4B"),
                      revision=cfg.get("generator_revision"), dtype=cfg.get("inference_dtype", "auto"))
    controller = build_controller(args.method, llm, retriever, cfg, load_verifier(args.verifier, cfg), scope,
                                  args.log_prompts)
    extra = {"dataset": args.dataset, "split": args.split, "scope": scope,
             "index_version": retriever.version, "generator": llm.name, "seed": cfg.get("seed"),
             "verifier": args.verifier, "code_commit": code_commit()}
    extra["transformers_dtype"] = cfg.get("inference_dtype", "auto")
    stats = run_all(controller, questions, Path(args.out), extra)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
