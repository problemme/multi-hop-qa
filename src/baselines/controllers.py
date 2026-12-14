"""IRCoT and ReAct controllers.

Both take a generator LLM, a retriever and, optionally, a verifier, and turn one question into a Run.

    controller = IRCoT(llm, retriever)                      # no verification
    controller = ReAct(llm, retriever, verifier=verify)     # per-hop verification + bounded repair
    run = controller.run(question)                          # question = a load_questions() row

Rules from docs/interfaces.md:
- Only accepted steps enter the history.
- A rejected step gets at most `max_repairs_per_hop` repairs: rewrite the query, retrieve,
  regenerate, verify again. If it is still unsupported, the run abstains.
- A step that says nothing was found ("Not found in the passages") makes no claim. The verifier
  rejects it, so it is repaired like any other step; if it is still a non-answer after the repairs,
  it is kept as a miss instead of ending the run. This keeps ReAct's miss handling (max_misses)
  the same with and without verification.
- At most `max_hops` proposed hops. If the model has not answered by then, it is asked once
  for a final answer from the accepted steps (stop_reason "max_hops").

The verifier is any callable verify(question, accepted_history, candidate, passages) -> Verdict
(a dict with "status" and "feedback" also works). Gold fields are never read here.

The retriever is either one object with retrieve(), or a function question -> retriever for datasets
with one index per group of questions (MPR has one per user; see retrieval.retriever_for).
"""
from __future__ import annotations

from typing import Any, Callable

from . import prompts as P
from .llm import LLM
from .types import Passage, Run, Step, Verdict

Verifier = Callable[[str, list[Step], Step, list[Passage]], Any]

# Output budgets per call type, in new tokens.
# propose was 96: Qwen4's long Thoughts used it up before "Action:", so the run searched with the
# whole thought (Qwen4 pilot, job 80469). A cut-off proposal is now asked once for its Action.
MAX_NEW_TOKENS = {"step": 96, "propose": 192, "answer": 64, "final": 32, "rewrite": 32, "action": 48}
# Calls whose output is one line. Stopping at the newline keeps the model from writing the whole
# chain in one IRCoT step (seen with qwen3 on Turing, job 80033) and saves output tokens.
STOP = {"step": ["\n"], "answer": ["\n"], "final": ["\n"], "rewrite": ["\n"], "action": ["\n"]}

# The retrieval-matched control (repair_all) rewrites every hop's query with this feedback instead of
# a verifier's, so it gets the extra retrieval and regeneration without any evidence judgment.
CONTROL_FEEDBACK = "Search again for more direct evidence for this step."


def _as_verdict(v: Any) -> Verdict:
    if isinstance(v, Verdict):
        return v
    if isinstance(v, dict):
        return Verdict(v["status"], v.get("feedback", ""))
    raise TypeError(f"verifier returned {type(v).__name__}; expected Verdict or dict")


class _Episode:
    """Bookkeeping for one whole process: token counts, retrieval calls and the step log."""

    def __init__(self, controller: "Controller", question: dict):
        self.c = controller
        self.qid = question["qid"]
        self.text = question["question"]
        self.restrict = question.get("oracle_doc_ids") if controller.restrict_to_oracle else None
        r = controller.retriever
        self.retriever = r if hasattr(r, "retrieve") else r(question)
        self.run = Run(question_id=self.qid, method=controller.method,
                       model_revisions={controller.llm.name: controller.llm.revision})

    def llm(self, messages: list[dict], purpose: str) -> str:
        out = self.c.llm.complete(messages, max_new_tokens=self.c.max_new_tokens[purpose],
                                  stop=STOP.get(purpose))
        self.run.input_tokens += out.input_tokens
        self.run.output_tokens += out.output_tokens
        event = {"type": "llm", "purpose": purpose, "output": out.text,
                 "input_tokens": out.input_tokens, "output_tokens": out.output_tokens}
        if self.c.log_prompts:
            event["messages"] = messages
        self.run.trace.append(event)
        return out.text

    def retrieve(self, query: str) -> list[Passage]:
        hits = self.retriever.retrieve(query, top_k=self.c.top_k, restrict_to=self.restrict, tag=self.qid)
        self.run.retrieval_calls += 1
        self.run.trace.append({"type": "retrieve", "query": query,
                               "passage_ids": [h["passage_id"] for h in hits],
                               "scores": [round(h["retrieval_score"], 4) for h in hits]})
        return hits

    def verify(self, history: list[Step], candidate: Step, passages: list[Passage]) -> Verdict:
        visible = [
            {**p, "text": p["text"][:self.c.passage_chars]} for p in passages
        ]
        verdict = _as_verdict(self.c.verifier(self.text, list(history), candidate, visible))
        if model := getattr(verdict, "model", None):
            self.run.model_revisions[model] = verdict.revision
        self.run.trace.append({"type": "verdict", "candidate": candidate.to_dict(), **verdict.to_dict()})
        return verdict

    def note(self, **event) -> None:
        self.run.trace.append(event)


class Controller:
    method = "base"

    def __init__(self, llm: LLM, retriever, verifier: Verifier | None = None, top_k: int = 5,
                 max_hops: int = 6, max_repairs_per_hop: int = 1, restrict_to_oracle: bool = False,
                 passage_chars: int = 1200, log_prompts: bool = False,
                 max_new_tokens: dict[str, int] | None = None, repair_all: bool = False):
        """repair_all: the retrieval-matched control. With no verifier, every hop gets one query
        rewrite, retrieval and regeneration, and the regenerated step is accepted unchecked. This
        matches the extra retrieval of +verify when every hop is rejected once (an upper bound), so
        a gain from verification can be told apart from a gain from searching more."""
        if repair_all and verifier is not None:
            raise ValueError("repair_all is the no-verifier control; do not combine it with a verifier")
        self.llm = llm
        self.retriever = retriever
        self.verifier = verifier
        self.top_k = top_k
        self.max_hops = max_hops
        self.max_repairs_per_hop = max_repairs_per_hop
        self.restrict_to_oracle = restrict_to_oracle
        self.passage_chars = passage_chars
        self.log_prompts = log_prompts
        self.max_new_tokens = {**MAX_NEW_TOKENS, **(max_new_tokens or {})}
        self.repair_all = repair_all

    @property
    def label(self) -> str:
        """Method name as recorded in Run.method, e.g. "ircot" or "ircot+verify"."""
        return self.method + ("+verify" if self.verifier else "+rewrite" if self.repair_all else "")

    def settings(self) -> dict:
        return {"method": self.label, "top_k": self.top_k, "max_hops": self.max_hops,
                "max_repairs_per_hop": self.max_repairs_per_hop if self.verifier else int(self.repair_all),
                "restrict_to_oracle": self.restrict_to_oracle, "passage_chars": self.passage_chars,
                "max_new_tokens": self.max_new_tokens, "decoding": "greedy"}

    def run(self, question: dict) -> Run:
        ep = _Episode(self, question)
        ep.run.method = self.label
        self._loop(ep)
        ep.run.config = self.settings()
        if self.verifier is not None and (name := getattr(self.verifier, "name", None)):
            # Also for runs that never reached the verifier, so every run of a condition lists it.
            rev = getattr(self.verifier, "resolved_revision", getattr(self.verifier, "revision", None))
            ep.run.model_revisions.setdefault(name, rev)
        return ep.run

    def _loop(self, ep: _Episode) -> None:
        raise NotImplementedError

    # Shared ending and verification logic -------------------------------------------------

    def _finish(self, ep: _Episode, answer: str, reason: str) -> None:
        if P.is_non_answer(answer):
            # "Not found in the passages", "unknown", ... : the model gave up, so record an abstention.
            ep.note(type="non_answer", output=answer)
            return self._abstain(ep, f"{reason}_non_answer")
        normalized = P.normalize_answer(answer)
        if normalized != answer:
            ep.note(type="normalize_answer", raw=answer, normalized=normalized)
            answer = normalized
        ep.run.final_answer = answer
        ep.run.abstained = not answer
        ep.run.stop_reason = reason if answer else f"{reason}_empty"

    def _force_final(self, ep: _Episode, history: list[Step], reason: str = "max_hops") -> None:
        answer = P.parse_final(ep.llm(P.final_answer_messages(ep.text, history), "final"))
        self._finish(ep, answer, reason)

    def _abstain(self, ep: _Episode, reason: str) -> None:
        ep.run.final_answer = ""
        ep.run.abstained = True
        ep.run.stop_reason = reason

    def _check(self, ep: _Episode, history: list[Step], candidate: Step, passages: list[Passage],
               regenerate: Callable[[str], tuple[Step | None, str | None, list[Passage]]]):
        """Verify a candidate and repair it if needed.

        regenerate(new_query) retrieves with the new query and returns
        (new candidate or None, final answer or None, passages the model saw).
        Returns ("step", Step), ("final", answer) or ("abstain", None).
        A candidate that is still a non-answer after the repairs is returned as a step (a miss).
        """
        if self.verifier is None:
            return self._control_repair(ep, history, candidate, regenerate) if self.repair_all else ("step", candidate)
        for attempt in range(self.max_repairs_per_hop + 1):
            verdict = ep.verify(history, candidate, passages)
            if verdict.supported:
                return "step", candidate
            if attempt == self.max_repairs_per_hop:
                break
            new_query = P.parse_query(
                ep.llm(P.rewrite_messages(ep.text, history, candidate, verdict.feedback), "rewrite"))
            ep.note(type="repair", attempt=attempt + 1, query=new_query)
            step, final, passages = regenerate(new_query or candidate.query)
            if final is not None:
                repaired = Step(ep.text, new_query or candidate.query, final,
                                [p["passage_id"] for p in passages])
                if ep.verify(history, repaired, passages).supported:
                    return "final", final
                break
            if step is None:
                break
            candidate = step
        if P.is_non_answer(candidate.answer):
            ep.note(type="unverified_miss", answer=candidate.answer)
            return "step", candidate
        return "abstain", None


    def _control_repair(self, ep: _Episode, history: list[Step], candidate: Step, regenerate):
        new_query = P.parse_query(
            ep.llm(P.rewrite_messages(ep.text, history, candidate, CONTROL_FEEDBACK), "rewrite"))
        ep.note(type="repair", attempt=1, query=new_query, control=True)
        step, final, _ = regenerate(new_query or candidate.query)
        if final is not None:
            return "final", final
        if step is None or (P.is_non_answer(step.answer) and not P.is_non_answer(candidate.answer)):
            # The extra search must not throw away a found answer. Without this, 18 of 98 control
            # repairs on the MPR pilot turned an answer into "Not found", and react+rewrite hit
            # max_misses on 18 of 45 questions. +verify only replaces a step the verifier rejected.
            ep.note(type="control_kept_original")
            return "step", candidate
        return "step", step


class IRCoT(Controller):
    """Interleaving Retrieval with Chain-of-Thought (Trivedi et al., 2023).

    Retrieve with the question; then repeat: write one reasoning sentence from all passages
    gathered so far, and retrieve again using that sentence as the query. Stop when the model
    writes "So the answer is: ...". Passages accumulate, newest kept, up to `max_passages`.
    """
    method = "ircot"

    def __init__(self, *args, max_passages: int = 15, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_passages = max_passages

    def settings(self) -> dict:
        return {**super().settings(), "max_passages": self.max_passages}

    def _merge(self, pool: list[Passage], new: list[Passage]) -> list[Passage]:
        seen = {p["passage_id"] for p in new}
        merged = [p for p in pool if p["passage_id"] not in seen] + new
        return merged[-self.max_passages:]

    def _generate(self, ep: _Episode, history: list[Step], pool: list[Passage], query: str):
        text = ep.llm(P.ircot_messages(ep.text, history, pool, self.passage_chars), "step")
        sentence, final = P.parse_ircot(text)
        if final is not None:
            return None, final
        if not sentence:
            return None, None
        return Step("", query, sentence, [p["passage_id"] for p in pool]), None

    def _loop(self, ep: _Episode) -> None:
        history: list[Step] = []
        query = ep.text
        pool = self._merge([], ep.retrieve(query))
        for _ in range(self.max_hops):
            candidate, final = self._generate(ep, history, pool, query)
            if final is not None:
                return self._finish(ep, final, "answered")
            if candidate is None:
                ep.note(type="parse_error", detail="empty reasoning sentence")
                continue

            def regenerate(new_query: str):
                nonlocal pool
                pool = self._merge(pool, ep.retrieve(new_query))
                step, fin = self._generate(ep, history, pool, new_query)
                return step, fin, pool

            outcome, value = self._check(ep, history, candidate, pool, regenerate)
            if outcome == "abstain":
                return self._abstain(ep, "unsupported_step")
            if outcome == "final":
                return self._finish(ep, value, "answered")
            history.append(value)
            ep.run.steps.append(value)
            query = value.answer
            pool = self._merge(pool, ep.retrieve(query))
        self._force_final(ep, history)


class ReAct(Controller):
    """ReAct (Yao et al., 2023) with one search per hop.

    Each hop: the model writes a Thought and an Action. Search[q] retrieves top_k passages and a
    second call states the hop's answer from them, giving Step(subquestion=thought, query=q,
    answer=fact). Finish[a] ends the run. Earlier hops are shown as their accepted steps,
    not as raw passages, which keeps the prompt short.

    A hop whose answer is "Not found in the passages" is a miss. After a miss the next proposal also
    sees the passages that search returned, so it can change direction. After `max_misses` misses in
    a row the model is asked for a final answer (stop_reason "misses"): in job 80035 it otherwise
    rephrased the same search until the hop limit on 7 of 20 MEQA questions.
    """
    method = "react"

    def __init__(self, *args, max_misses: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_misses = max_misses

    def settings(self) -> dict:
        return {**super().settings(), "max_misses": self.max_misses}

    def _answer(self, ep: _Episode, history: list[Step], thought: str, query: str):
        passages = ep.retrieve(query)
        text = ep.llm(P.react_answer_messages(ep.text, history, thought, passages, self.passage_chars),
                      "answer")
        return Step(thought, query, P.parse_step_answer(text), [p["passage_id"] for p in passages]), passages

    def _loop(self, ep: _Episode) -> None:
        history: list[Step] = []
        misses, last_passages = 0, None
        for _ in range(self.max_hops):
            messages = P.react_propose_messages(ep.text, history, last_passages if misses else None,
                                                self.passage_chars)
            output = ep.llm(messages, "propose")
            thought, action, arg = P.parse_react(output)
            if action == "invalid":
                # Usually a long Thought cut off before its Action: ask once for the Action alone.
                retry = messages + [{"role": "assistant", "content": output},
                                    {"role": "user", "content": P.ACTION_ONLY}]
                _, action, arg = P.parse_react(ep.llm(retry, "action"))
                ep.note(type="action_retry", action=action)
            if action == "finish":
                return self._finish(ep, arg, "answered")
            if action == "invalid" or not arg:
                # No usable Search[...]: search with the thought itself rather than wasting the hop.
                ep.note(type="parse_error", detail="no Search[...] or Finish[...] action")
                arg = thought or ep.text
            thought = thought or arg
            candidate, passages = self._answer(ep, history, thought, arg)

            def regenerate(new_query: str):
                step, seen = self._answer(ep, history, thought, new_query)
                return step, None, seen

            outcome, value = self._check(ep, history, candidate, passages, regenerate)
            if outcome == "abstain":
                return self._abstain(ep, "unsupported_step")
            history.append(value)
            ep.run.steps.append(value)
            if P.is_non_answer(value.answer):
                misses += 1
                last_passages = [p for p in passages if p["passage_id"] in value.passage_ids] or passages
                if misses >= self.max_misses:
                    return self._force_final(ep, history, "misses")
            else:
                misses = 0
        self._force_final(ep, history)


CONTROLLERS = {"ircot": IRCoT, "react": ReAct}
