# Baselines module (`src/baselines`)

Owner: Haosen Zhang. Qwen generation with IRCoT and ReAct controllers, with or without per-hop
verification, writing one `Run` record (docs/interfaces.md) per question with a step log.
Needs a GPU for Qwen; everything else (tests, `--fake-llm` dry runs) runs on CPU.

## 1. Run (Colab or Turing)

```bash
pip install -r requirements.txt
# One smoke run per method; the indexes come from the retrieval module (docs/retrieval.md).
PYTHONPATH=src python -m baselines.run --dataset morehopqa --method ircot \
    --index-root /content/drive/MyDrive/557_final/indexes \
    --out /content/drive/MyDrive/557_final/runs/<run_id>/morehopqa_ircot.jsonl --limit 10
PYTHONPATH=src python -m baselines.run --dataset meqa --split dev --method react \
    --index-root /content/drive/MyDrive/557_final/indexes \
    --out /content/drive/MyDrive/557_final/runs/<run_id>/meqa_react.jsonl --limit 10
# MPR (main experiments): qid files from `evaluation.splits --dataset mpr --qids-dir ...`.
PYTHONPATH=src python -m baselines.run --dataset mpr --users 0 1 2 --method react --verifier gemma \
    --qids-file /content/drive/MyDrive/557_final/splits/mpr_qids/pilot.txt \
    --index-root /content/drive/MyDrive/557_final/indexes \
    --out /content/drive/MyDrive/557_final/runs/<run_id>/mpr_react_verify.jsonl
```

| flag | meaning |
|---|---|
| `--method ircot\|react` | controller |
| `--limit N`, `--qids-file f` | which questions (`--qids-file` = one qid per line, e.g. the 50-question dev pilot from evaluation) |
| `--split` | MEQA official split; MPR `dev`/`test`/`spare` (released folds); MoreHopQA has none |
| `--users`, `--hops` | MPR only: keep these users and hop counts (filtered before the hop count is hidden) |
| `--scope corpus\|article` | retrieve from the whole corpus, or only the question's `oracle_doc_ids`. Default: `article` for MEQA, `corpus` for MoreHopQA (see §5). MPR is always `corpus`: each question searches only its own user's index, and `config.index_version` records `{mpr_uN: version}` |
| `--verifier gemma\|module:function` | per-hop verification. `gemma` uses `verifier`, `verifier_revision` and `verifier_check_calculations` from `--config` (src/verification/README.md) |
| `--config` | defaults to `configs/pilot.yaml` (models, revisions, `top_k`, `max_hops`, `max_repairs_per_hop`, `max_misses`, seed) |
| `--backend ollama --model <tag>` | use a model served by Ollama (`--ollama-url`, `--num-thread`; read from `LLM_NATIVE_URL`, `LLM_MODEL`, `CLAD_LLM_NUM_THREAD` when run inside the Turing `serve_job.sh`) |
| `--control` | retrieval-matched control, recorded as `<method>+rewrite` (§3). Not with `--verifier` |
| `--top-k`, `--max-hops`, `--max-misses` | override the config for one run. The config uses `top_k: 10`, chosen by a 90-question MPR dev sweep (users 0–2, hops 3–5): vs 5, ReAct EM 39 → 53 (p = 0.01), IRCoT 34 → 39 (n.s.), evidence recall +13–14 points, 18–39% more tokens |
| `--fake-llm` | stub that always answers "unknown": tests the pipeline without a GPU |
| `--log-prompts` | also store full prompts in the trace (large) |

Re-running with the same `--out` skips questions already written, so an interrupted session
resumes. With `--backend ollama`, a request that fails with HTTP 5xx, a dropped connection or a timeout
is retried after 5, 20 and 60 s, and the run stops if a tag listed in the config's `ollama_digests`
serves other weights. Questions that raise an error are printed and not written, so the next run retries them.

From Python:

```python
import sys; sys.path.append("src")
from retrieval import load_retriever, load_questions
from baselines import IRCoT, ReAct, QwenLLM

llm = QwenLLM("Qwen/Qwen3.5-4B", revision=None)       # pin a commit hash before evaluation
r = load_retriever("morehopqa", INDEX_ROOT)
q = load_questions("morehopqa", INDEX_ROOT)[0]        # gold fields removed by default
run = IRCoT(llm, r).run(q)                            # or ReAct(llm, r, verifier=verify)
run.to_dict()
```

## 2. Output: one JSON line per question

The `Run` fields of docs/interfaces.md: `question_id`, `method` (`ircot`, `react`, `ircot+verify`,
`react+verify`, `ircot+rewrite`, `react+rewrite`), `steps` (accepted only), `final_answer`, `abstained`, `input_tokens`,
`output_tokens`, `retrieval_calls`, `model_revisions`, `code_commit` (`-dirty` if uncommitted
changes), `config`. Extras:

- `config` also holds `dataset`, `split`, `scope`, `index_version`, `generator`, `seed`, `verifier`
  and the controller settings, so a line is self-describing.
- `stop_reason`: `answered`, `max_hops` (forced final answer after six hops), `unsupported_step`
  (verification failed after the repair, so the run abstained), `misses` (ReAct: `max_misses` misses in
  a row, then a forced final answer), or `*_empty` if the answer was empty
  (counted as abstained).
- `trace`: the step log, in order. Each event is one of
  `{"type": "llm", "purpose": "step|propose|action|answer|final|rewrite", "output", "input_tokens", "output_tokens"}`,
  `{"type": "retrieve", "query", "passage_ids", "scores"}`,
  `{"type": "verdict", "candidate", "status", "feedback"}`,
  `{"type": "repair", "attempt", "query"}` (`"control": true` in `+rewrite` runs), `{"type": "action_retry", "action"}`, `{"type": "control_kept_original"}`, `{"type": "unverified_miss", "answer"}`, `{"type": "parse_error", "detail"}`,
  `{"type": "normalize_answer", "raw", "normalized"}`.
  Rejected candidates appear only here, never in `steps`.
- `seconds`: wall time for the question.

Token counts are Qwen tokenizer counts of the full prompt and the new tokens, summed over all calls
of the question. When the verifier logs its own tokens (Gemma does), `input_tokens` and `output_tokens`
become `{"generator": ..., "verifier": ...}`. `+verify` and `+rewrite` runs also have `repair_count`.

## 3. Controllers

**IRCoT** (Trivedi et al., 2023). Retrieve `top_k` with the question. Then repeat: the model writes
the next single reasoning sentence from all passages gathered so far; retrieve again with that sentence
as the query and add the new passages (newest kept, at most 15). It stops when the model writes
`So the answer is: ...`. A step is `Step(subquestion="", query=<query that fetched the latest
passages>, answer=<reasoning sentence>, passage_ids=<passages in the prompt>)`.
IRCoT has no explicit sub-questions, so per-hop scoring has to match sentences against gold hops.

**ReAct** (Yao et al., 2023). Each hop is two calls: the model writes `Thought: ...` and
`Action: Search[query]` or `Action: Finish[answer]`; after a search, a second call states the hop's
answer from the `top_k` passages in one sentence. A step is `Step(subquestion=<thought>, query, answer,
passage_ids)`. Earlier hops appear in the prompt as their accepted steps, not raw passages, to keep
prompts short. If the reply has no valid action (usually a long Thought cut off by the token budget),
the model is asked once for the Action line alone (trace event `action_retry`); if that also fails, the
thought is used as the search query. The hop-answer call states the fact the passages give for the
Thought, and answers "Not found in the passages" only when no passage addresses it.

**Shared rules** (docs/interfaces.md): greedy decoding; only accepted steps enter the history; `top_k` = 10
passages per search; at most `max_hops` = 6 proposed hops, then one forced final-answer call from the
accepted steps. Output budgets per call (`MAX_NEW_TOKENS`): step 96, propose 192, action 48, answer 64,
final 32, rewrite 32.
With a verifier, each candidate step is checked with
`verify(question, accepted_history, candidate, passages_the_model_saw) -> Verdict`; if it is not
`supported`, the generator rewrites the query using the verifier's feedback, retrieves, regenerates the
step and it is verified once more (`max_repairs_per_hop` = 1). Still unsupported means abstain, except
that a step that is still a non-answer ("Not found in the passages") is kept as a miss
(trace event `unverified_miss`): it makes no claim, and abstaining there would bypass ReAct's
`max_misses` only in the verified condition. A dict
`{"status", "feedback"}` is accepted in place of a `Verdict`. IRCoT final answers are not verified
(they are not steps); in IRCoT a repair may also end the run if the model concludes. Every run of a
verified condition lists the verifier in `model_revisions`, even if it never reached the verifier.

**Retrieval-matched control** (`--control`, method `ircot+rewrite` / `react+rewrite`). No verifier:
every hop gets one query rewrite (with fixed feedback "Search again for more direct evidence"), one extra
retrieval and a regenerated step, which is accepted unchecked, except that a regenerated "Not found"
never replaces a found answer (trace event `control_kept_original`; before this, 18 of 98 control repairs on
the MPR pilot did, and `react+rewrite` hit `max_misses` on 18 of 45). This is the most extra retrieval `+verify`
can do (every hop rejected once), so if `+verify` beats `+rewrite`, the gain is not just from searching
more. Compare `ircot_verify:ircot_rewrite` as well as `ircot_verify:ircot`.

Prompts (`prompts.py`) use one hand-written example ("Night Harbor", invented), not dataset questions.
Qwen's thinking mode is off (`enable_thinking=False`) and any `<think>` block is stripped. With
`--backend ollama`, `think: false` is sent to models that report the thinking capability (e.g.
`qwen3.8:27b-q8_0`, which otherwise thinks at "medium" by default).

Answer format. MoreHopQA golds are ISO dates (`1867-01-03`, `2023-09-02 16:32`) and plain digits, so
the answer rules ask for YYYY-MM-DD, plain digits without thousands separators, and only the result of
a calculation. `normalize_answer` then rewrites whole-answer dates ("January 3, 1867"), numbers with
commas, `... = 27` and leading zeros (`01100111`) into that form, and logs the original in the trace.
Free-text answers (all of MEQA so far) are left alone.

## 4. Tests

`pytest -q tests/test_baselines.py` uses a scripted LLM and a fake retriever (plus a tiny real BM25
index if scipy is installed). It checks parsing, both controllers, repair then accept, abstain after one
repair, the six-hop limit, article scope, that gold fields never reach a prompt, runner resume, the
`+rewrite` control (including keeping a found answer), the ReAct action retry, the config overrides,
Ollama retries and the digest pin. Not covered: real Qwen output; the
prompts were tuned on the Turing pilots (§6–8).

## 5. Open decisions (need team agreement)

1. **MEQA scope.** Default here is `article` (retrieve within the question's own article), following
   the retrieval module's suggestion (docs/retrieval.md §6.1); use `--scope corpus` for the stress test.
2. **Generator.** `configs/pilot.yaml` pins `Qwen/Qwen3.5-4B` at `851bf6e` (Transformers backend) and the
   Ollama digest of `qwen4:35b-a3b-q4_K_M`. The full MPR evaluation (§9) used `qwen4:35b-a3b-q4_K_M` with
   the `gemma4:26b` verifier (`configs/eval_mpr.yaml`); a Qwen3.5-4B run of the same questions is not done.
3. **Verifier interface.** The controllers own the repair loop (query rewrite by Qwen, using the
   verifier's feedback). If the verification module wants to own repair instead, it can subclass
   `Controller._check`.
4. **Prompt tuning.** Tune on MoreHopQA dev groups / MEQA dev only, after evaluation fixes the split.

## 6. Turing smoke runs (2026-12-01, `qwen3:30b-a3b-instruct-2507-q8_0` via Ollama, not the planned Qwen3.5-4B)

Job 80035, after the fixes below; 10 MoreHopQA questions (first 10) and 20 MEQA dev questions
(one per article, non-empty answers). Exact match / lenient (gold contained in prediction or the reverse):

| run | EM | lenient | abstained | avg steps | avg retrievals |
|---|---|---|---|---|---|
| MoreHopQA IRCoT | 0.80 | 8/10 | 0 | 4.3 | 5.3 |
| MoreHopQA ReAct | 0.60 | 6/10 | 0 | 2.5 | 2.5 |
| MEQA IRCoT | 0.15 | 7/20 | 2 | 2.4 | 3.4 |
| MEQA ReAct | 0.05 | 6/20 | 8 | 3.2 | 3.2 |

Fixed while debugging MEQA (all covered by tests):
- ReAct format slips (`Finish[x]` without `Action:`, `Search: q`) were parsed as invalid; the thought was
  then searched and the run looped to six hops. 36 of 89 outputs in job 80031.
- IRCoT steps: the model often wrote the whole chain in one reply; only the first line now counts, and
  one-line calls stop at the newline.
- "Not found in the passages" / "not enough information" final answers are now abstentions.

Why MEQA stays low (for evaluation and prompt work):
- Gold answers are event-argument spans, often pronouns or partial phrases ("him", "scene", "three",
  "ypg destroyed Drones"); correct predictions like "Ahmad Khan Rahami" or "the finish line of the Boston
  Marathon" fail exact match. A lenient or span-aware metric is needed (evaluation's decision).
- Retrieval is not the bottleneck: the gold string appears in a retrieved passage for 19-20 of 20.
- The model ignores the event order the question asks for ("after X", "caused by X") and
  answers about the most salient event; ReAct also gives up ("not found") on such questions.

Then (job 80138, same questions): an event-order rule plus a second invented example in both prompts,
and ReAct shows the passages after a "not found" hop and stops after two misses in a row (`max_misses`).
Lenient: MEQA ReAct 6 -> 9/20 (abstentions 8 -> 4), MEQA IRCoT 7 -> 8/20, MoreHopQA ReAct 6 -> 7/10,
MoreHopQA IRCoT 8/10 unchanged. Answers got longer ("on the airport road, close to ..."), probably from
the "copy the exact words" rule; tightening it is the next step. Samples this small are noisy.

## 7. Qwen3.8 pilot (2026-12-04, `qwen3.8:27b-q8_0` via Ollama, thinking off, Gemma FP16 verifier)

50 pilot questions per dataset (seed 42), scored with `evaluation.evaluate`; EM %, abstained % in brackets.
"Before" is the same pilot (jobs 80207-80210) without the answer-format fix; "after" is jobs 80288-80291.

| | IRCoT | IRCoT + verify | ReAct | ReAct + verify |
|---|---|---|---|---|
| MoreHopQA, before | 26 (0) | 22 (28) | 38 (0) | 10 (50) |
| MoreHopQA, after | 52 (0) | 34 (30) | 62 (0) | 28 (52) |
| MEQA, after | 22 (0) | 22 (0) | 16 (26) | 10 (54) |

Before the fix, 13 of 50 IRCoT answers on MoreHopQA were right but in another format ("January 3, 1867",
"42,636", "3+1+8 = 12", "01100111"). After it, the model mostly follows the rules itself (the normaliser
changed 3 of 50 answers). Verification still lowers MoreHopQA EM (-18 IRCoT, -34 ReAct, both p < 0.001);
see issue #8. The fixes after it narrowed that gap; see §8.

## 8. Qwen4 and MPR pilots (2026-12-10 to 12-12, `qwen4:35b-a3b-q4_K_M` via Ollama, Gemma FP16 verifier)

Fixes made after the Qwen3.8 pilot, all covered by tests: the verifier sees only the claim, the accepted
facts and the passages, not the question; calculations are checked in code before Gemma
(`verification/calc.py`); a cut-off Gemma reply still yields its status; ReAct gets a larger propose budget
and one action retry; the ReAct hop-answer prompt gives up less often; the `+rewrite` control was added.

MoreHopQA / MEQA, 50 pilot questions each, EM % (jobs 80474–80477, `top_k` 5):

| | IRCoT | ReAct | IRCoT + verify | ReAct + verify | IRCoT + rewrite | ReAct + rewrite |
|---|---|---|---|---|---|---|
| MoreHopQA | 66 | 68 | 52 (22% abstained) | 60 | 64 | 66 |
| MEQA | 20 | 10 | 14 | 12 | 18 | 12 |

MPR, 45 pilot questions (users 0–2, hops 3–5), EM % (jobs 80490–80492, `top_k` 5):

| | plain | + rewrite | + verify |
|---|---|---|---|
| IRCoT | 31.1 | 51.1 | 28.9 (29% abstained) |
| ReAct | 53.3 | 26.7 | 46.7 |

Verify vs plain is within noise (IRCoT p = 0.90, ReAct p = 0.39). In `react+rewrite`, 18 of 45 runs hit
`max_misses`: the control often replaced a found answer with "Not found". Fixed since (§3).
Repeat runs differ by about ±6 EM on 50 questions even with greedy decoding.

`top_k` sweep, 90 MPR dev questions (10 per user × hop, seed 42, not the pilot; jobs 80493–80494), plain
conditions, 89 questions shared by both runs (one Ollama HTTP 500 at `top_k` 5):

| | EM % | evidence recall % | abstained % | tokens / question |
|---|---|---|---|---|
| IRCoT, k 5 → 10 | 33.7 → 39.3 (p = 0.36) | 43.4 → 56.4 | 0 → 0 | 3,849 → 4,533 |
| ReAct, k 5 → 10 | 39.3 → 52.8 (p = 0.013) | 57.2 → 71.4 | 18.0 → 10.1 | 3,863 → 5,364 |

So `configs/pilot.yaml` now uses `top_k: 10`.

All six conditions at `top_k` 10 on the same 90 dev questions (plain from job 80494; verify and the fixed
control from jobs 80495–80496, with Ollama retries and the digest pin; no errors):

| | EM % | abstained % | evidence recall % | tokens / question |
|---|---|---|---|---|
| IRCoT | 38.9 | 0 | 56.3 | 4,553 |
| IRCoT + rewrite | 47.8 | 0 | 70.4 | 9,423 |
| IRCoT + verify | 35.6 | 25.6 | 61.0 | 9,376 |
| ReAct | 52.2 | 10.0 | 71.2 | 5,354 |
| ReAct + rewrite | 46.7 | 13.3 | 68.0 | 7,667 |
| ReAct + verify | 45.6 | 20.0 | 63.6 | 6,462 |

Paired EM differences: IRCoT + verify vs IRCoT −3.3 (p = 0.56), vs IRCoT + rewrite −12.2 (p = 0.04);
ReAct + verify vs ReAct −6.7 (p = 0.24), vs ReAct + rewrite −1.1 (p = 0.91). With the control fixed,
`react+rewrite` stops on `max_misses` in 24 of 90 runs (`react+verify`: 21), and kept a found answer 28 times.
Verification does not raise EM over either baseline yet; its cost is abstention (IRCoT: 23 of 90 runs
end on `unsupported_step`). Tables in outputs/eval/mpr_k10_dev90.

### Verifier comparison (2026-12-13, top_k 10, same 90 MPR dev questions)

Generator Qwen4 throughout; only the verifier changes (jobs 80499–80507). EM %, abstained % in brackets:

| verifier | backend | IRCoT + verify | ReAct + verify |
|---|---|---|---|
| (plain, no verifier) | | 38.9 (0) | 52.2 (10) |
| (rewrite control) | | 47.8 (0) | 46.7 (13) |
| Gemma 4 E2B | Transformers FP16 | 35.6 (26) | 45.6 (20) |
| Gemma 4 E4B | Transformers FP16 | 35.6 (23) | 47.8 (16) |
| Gemma 4 26B-A4B | Ollama q4 | **47.8 (8)** | 47.8 (17) |
| Qwen4 (the generator itself) | Ollama q4 | 43.3 (9) | 45.6 (18) |
| Bespoke-MiniCheck-7B | Ollama FP16 | 31.1 (36) | 38.9 (33) |
| gpt-oss-20b, reasoning effort low | Ollama MXFP4 | 44.4 (19) | 45.6 (21) |

- Only a large step in size helps: E2B and E4B are the same; Gemma 26B is +8.9 over plain IRCoT (p = 0.10)
  and ties the rewrite control (p = 1.0). No verifier beats plain ReAct or either rewrite control.
- A separate model beats self-checking at similar size on IRCoT (26B 47.8 vs Qwen4 self 43.3, n.s.).
- MiniCheck is significantly worse (IRCoT −16.7 vs rewrite, p = 0.005; ReAct −13.3 vs plain, p = 0.01): it
  checks grounding only, so it rejects IRCoT steps that reason or calculate in words.
- Reasoning first (gpt-oss) does not beat Gemma 26B (−3.3 IRCoT, −2.2 ReAct, n.s.) and abstains more.
- Cost: Gemma 26B adds about 3.4k tokens and 3 s per IRCoT question, less than the rewrite control.

Settings for these runs: `verifier_backend: ollama` (Gemma 26B, Qwen4, MiniCheck, gpt-oss on the same Ollama
server as the generator), `verifier_kind: minicheck`, `verifier_think: low` and `verifier_max_new_tokens: 1024`
(gpt-oss). See src/verification/README.md. Tables in outputs/eval/mpr_k10_verifiers.


## 9. Full MPR evaluation (2026-12-13, eval fold, n = 900)

The main result. 900 questions from `splits/mpr_qids/eval.txt` (the whole MPR test fold for users 0–2 and
hops 3–5, 300 per hop count), generator `qwen4:35b-a3b-q4_K_M` and verifier `gemma4:26b`, both on one
Ollama server ([configs/eval_mpr.yaml](../configs/eval_mpr.yaml)); top_k 10. Turing jobs 80508 (plain),
80509 (verify), 80510 (rewrite); one ReAct rewrite question hit an Ollama 500 after all retries (its
tool-call parser failed on the output) and was filled by resume in job 80526. 5,400 rows, 0 scoring warnings.

| condition | EM % [95% CI] | abstained % | tokens / q | latency / q |
|---|---|---|---|---|
| IRCoT | 33.4 [30.4, 36.6] | 0.0 | 4,624 | 4.0 s |
| IRCoT + verify | 33.6 [30.4, 36.7] | 14.1 | 8,212 | 6.5 s |
| IRCoT + rewrite | **46.8** [43.6, 50.0] | 0.0 | 9,462 | 8.7 s |
| ReAct | 43.8 [40.4, 47.0] | 12.7 | 4,648 | 5.2 s |
| ReAct + verify | 45.4 [42.2, 48.7] | 17.1 | 7,256 | 7.2 s |
| ReAct + rewrite | 46.0 [42.7, 49.2] | 10.6 | 7,523 | 8.2 s |

Paired bootstrap (same questions, 10,000 resamples), EM difference:

| new vs baseline | ΔEM | 95% CI | p | fixed / broken |
|---|---|---|---|---|
| IRCoT + verify vs IRCoT | +0.1 | [−2.8, +3.0] | 0.96 | 92 / 91 |
| ReAct + verify vs ReAct | +1.7 | [−1.0, +4.4] | 0.23 | 84 / 69 |
| IRCoT + verify vs IRCoT + rewrite | −13.2 | [−16.8, −9.7] | <0.001 | 81 / 200 |
| ReAct + verify vs ReAct + rewrite | −0.6 | [−3.3, +2.2] | 0.73 | 78 / 83 |
| IRCoT + rewrite vs IRCoT | +13.3 | [+9.9, +16.9] | <0.001 | 199 / 79 |
| ReAct + rewrite vs ReAct | +2.2 | [−0.6, +5.0] | 0.13 | 92 / 72 |
| ReAct vs IRCoT | +10.3 | [+6.6, +14.0] | <0.001 | 202 / 109 |

**Conclusion.** Step verification with an off-the-shelf LLM judge does not raise EM over either method, and
on IRCoT it is 13 points below the retrieval-matched rewrite control. The IRCoT gain comes from the extra
retrieval, not from the checking. The method matters more than the verifier (ReAct +10 over IRCoT).

- Rejections cancel out: verify fixes 92 IRCoT questions and breaks 91. It rejects often even when the
  run still ends correct (`correct_but_rejected`: 101 IRCoT, 141 ReAct, each costing a repair), and 48 / 46
  wrong answers ended on a "supported" verdict. These are triage labels, not hand-checked error rates.
- It works only as an abstention filter: IRCoT + verify is right on 39% of the questions it answers, vs
  33% for plain IRCoT.
- The pilot did not hold up: on the 90 dev questions Gemma 26B was +8.9 over plain IRCoT (p = 0.10);
  on the 900 eval questions it is +0.1. Use the eval fold for claims.
- By hop count (EM): 4-hop questions are hardest for every condition (IRCoT 29.7, rewrite 42.7, ReAct 31.3).

Limits: one generator, BM25 only, one dataset; only Gemma 26B ran on the full fold (six verifiers on the
pilot, §8); the verifier is prompted, not trained. Related work and how it compares: docs/related_work.md.
Tables, per-hop splits, failure categories and per-question flips: outputs/eval/mpr_eval_full
(runs in outputs/runs/mpr-eval-k10).
