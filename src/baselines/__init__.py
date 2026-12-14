"""Baselines: Qwen generation with IRCoT and ReAct controllers, plus per-question step logs.

    from retrieval import load_retriever, load_questions
    from baselines import IRCoT, ReAct, QwenLLM

    llm = QwenLLM("Qwen/Qwen3.5-4B", revision=None)        # pin the revision before evaluation
    r = load_retriever("morehopqa", INDEX_ROOT)
    run = IRCoT(llm, r).run(load_questions("morehopqa", INDEX_ROOT)[0])
    run.to_dict()   # Run record from docs/interfaces.md, with a step-by-step trace

Add verifier=verify (verify(question, history, candidate, passages) -> Verdict) for the
verified variants. The command-line runner is `python -m baselines.run`.
"""
from .controllers import CONTROLLERS, IRCoT, ReAct
from .llm import Completion, QwenLLM, ScriptedLLM
from .types import CONTRADICTED, INSUFFICIENT, SUPPORTED, Run, Step, Verdict

__all__ = ["IRCoT", "ReAct", "CONTROLLERS", "QwenLLM", "ScriptedLLM", "Completion",
           "Run", "Step", "Verdict", "SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
# controllers: "IRCoT", "ReAct", "CONTROLLERS",
# LLMs:"QwenLLM", "ScriptedLLM", "Completion",