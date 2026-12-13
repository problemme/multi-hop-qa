# Related work: does step verification help multi-hop QA?

Our finding (docs/baselines.md §9): with an off-the-shelf LLM judge checking each hop, EM does not rise
over plain IRCoT or ReAct, and on IRCoT it is 13 points below a control that gets the same extra
retrieval without checking. This note lists work that reports the opposite, work that agrees, and why
the results can differ. Collected 2026-12-13; preprint claims are as reported by their authors and were
not reproduced.

## Work that reports gains from verification

**SAFE** (Kwon, Yoon and Hwang, arXiv 2604.01993, Apr 2026), "Stepwise Atomic Feedback for Error
correction in Multi-hop Reasoning". The closest setup to ours: a separate verifier checks each atomic step
against the passages and returns an error type, a diagnosis and guidance for the next step.
- Data and models: HotpotQA, 2Wiki and MuSiQue (1,000 validation questions each, 10-passage distractor
  setting); five generators from Qwen3 4B to Qwen 2.5 14B.
- Result: LLM-judged accuracy 76.7 → 85.1 (+8.4), EM 48.9 → 60.1. A generator checking itself fell to
  75.2, as in our pilot (self-check below a separate verifier).
- Differences from ours: the verifier is a fine-tuned Qwen3-8B (QLoRA, trained on step-error labels),
  not prompted; it gives guidance rather than a verdict; passages are given, not retrieved from a corpus;
  and the no-feedback baseline makes fewer calls, with no retrieval-matched control.

**Verify-and-Edit** (Zhao, Li, Joty, Qin and Bing, arXiv 2305.03268, 2023). Edits chain-of-thought
answers on which self-consistency samples disagree: it asks a verifying question per rationale sentence,
retrieves facts, rewrites the sentence and answers again.
- Result (text-davinci-003): Adversarial HotpotQA EM 31.2 → 35.7–37.7 depending on the retriever; 2Wiki
  27.7 → about 33; FEVER 52.0 → 53.9.
- Differences: the same model does everything; the baseline has no retrieval at all, so the gain may come
  from adding retrieval, which our rewrite control also shows.

**Process reward models for retrieval-augmented reasoning** (preprints, 2025–2026): ProRAG
(arXiv 2601.21912), PRO-Step (arXiv 2609.01658), ReARTeR (arXiv 2501.07861), StepGap (arXiv 2605.24733).
They report EM gains on HotpotQA, 2Wiki, MuSiQue and Bamboogle from scoring each step, but mostly use the
scores to train the generator (reinforcement learning or preference optimization) or to guide a search,
not to accept or reject steps at test time as we do.

## Work that agrees

**Huang et al.** (arXiv 2310.01798, ICLR 2024), "Large Language Models Cannot Self-Correct Reasoning Yet".
Without external feedback, self-correction often lowers accuracy, and methods that look better lose to
simple baselines given the same number of model responses. This matches our result that a matched-budget
control (rewrite) does as well as or better than verification.

**Self-Correction Bench** (arXiv 2507.02778, 2025). Models fix errors in text given to them more often than
the same errors in their own output; consistent with a separate verifier beating self-checking.

## Why the results can differ, and what would test it

1. **Verifier training.** SAFE's verifier is fine-tuned on step errors; ours is prompted. Our verifier's
   fixes and breaks cancel (IRCoT: 92 fixed, 91 broken), which is where a trained verifier could help.
2. **Feedback content.** SAFE returns a diagnosis and next-step guidance; ours returns a verdict and one
   short note, used for one query rewrite.
3. **Matched budget.** None of the papers above compares against a baseline with the same extra retrieval
   and generation calls. In our data that control alone is worth +13.3 EM on IRCoT.
4. **Setting.** Distractor passages (SAFE) versus BM25 retrieval over a user's messages (MPR), where the
   facts are invented and cannot come from the model's memory.

A direct test: run a SAFE-style trained verifier and its feedback format on the MPR eval fold, against the
same rewrite control.

## Sources

- SAFE: https://arxiv.org/abs/2604.01993
- Verify-and-Edit: https://arxiv.org/abs/2305.03268
- Huang et al.: https://arxiv.org/abs/2310.01798
- Self-Correction Bench: https://arxiv.org/abs/2507.02778
- ProRAG: https://arxiv.org/abs/2601.21912
- PRO-Step: https://arxiv.org/abs/2609.01658
- ReARTeR: https://arxiv.org/abs/2501.07861
- StepGap: https://arxiv.org/abs/2605.24733
