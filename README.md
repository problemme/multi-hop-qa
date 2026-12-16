# Multi-hop QA with Retrieval-Interleaved Reasoning

Course project: IRCoT and ReAct with per-hop verification and bounded repair.
The repository implements dataset preparation, BM25 retrieval, IRCoT/ReAct controllers,
Gemma verification, and evaluation. MPR is the main experiment dataset; MoreHopQA and
MEQA were used for pilot experiments. MPR retrieval, splits, scoring and the baseline
runner (`baselines.run --dataset mpr`) are implemented.

## Team
| Owner | Module | Deliverable |
|---|---|---|
| Haosen Zhang | src/baselines | Qwen inference, IRCoT/ReAct controllers, step logs |
| Zhenghao Zhang | src/retrieval | Dataset preparation, deduplicated passages, BM25 top-k |
| Xinyue Xia | src/verification | Gemma verification, verdict parsing, bounded repair |
| Shutong Lv | src/evaluation | Splits, scoring, cost tracking, error analysis |

## Datasets

- **MPR — main experiments:** questions over fictional users' personal statements,
  covering 2–10 hops. Build a separate BM25 index for each user and retrieve only
  from that user's statements. The preparation code maps `fold_tag` 0/1/2 to
  `dev`/`test`/`spare`. The release provides final answers and supporting evidence
  IDs, but no gold reasoning paths or intermediate answers.
- **MoreHopQA — pilot and hop diagnostics:** keep questions derived from the same
  original question together when making development/evaluation splits.
- **MEQA — pilot:** use the official splits. The baseline runner defaults to
  retrieval within the question's supplied article; whole-corpus retrieval is a
  separate setting.

See [retrieval documentation](docs/retrieval.md#7-mpr-main-experiments) for MPR
preparation and loading. The main experiment uses users 0–2 and hop counts 3–5:
all 900 test-fold questions (`eval.txt` from `evaluation.splits`) for results and
the 900 dev-fold questions for tuning.

## Workflow

1. Prepare source passages and build BM25 indexes. For MPR, use
   `load_questions("mpr", ...)` and `retriever_for(question, index_root)` to select
   the correct user index. Freeze development/test question IDs before comparison.
2. Run the generator with **IRCoT** (alternate a reasoning sentence with retrieval)
   or **ReAct** (choose a search action, inspect evidence, and produce a hop answer).
3. In verification conditions, Gemma checks each proposed intermediate step against
   retrieved evidence (calculations are checked in code first). Accept supported steps; otherwise rewrite the query,
   retrieve again, regenerate, and verify once more. A second rejection causes
   abstention. Only accepted steps enter the reasoning history. A hop that still
   finds nothing ("Not found in the passages") after the repair is kept as a miss,
   not an abstention, so ReAct's miss limit works the same with and without verification.
4. Produce a final answer and save steps, retrievals, verdicts, repairs, token counts,
   timing, model revisions, index versions, and code commit.
5. Compare IRCoT and ReAct with and without verification on the same questions.
   Include a matched-retrieval control (`--control`, recorded as `<method>+rewrite`) to
   distinguish verification gains from gains due to additional retrieval.

Current pilot defaults are BM25 top-10 (chosen by a top_k 5 vs 10 sweep on MPR dev,
docs/baselines.md §8), at most six proposed hops, and one repair per hop. At the hop limit, controllers request a final answer from accepted steps.
Six hops is a controller budget, not MPR's dataset hop count; choose and record the
budget for the selected MPR subset. Normal final-answer paths currently bypass
verification; an IRCoT final answer generated during repair is verified.

## Models and evaluation

The default [pilot config](configs/pilot.yaml) specifies `Qwen/Qwen3.5-4B` as
generator and `google/gemma-4-E2B-it` as verifier. The full MPR evaluation used
`qwen4:35b-a3b-q4_K_M` and the `gemma4:26b` verifier through Ollama
([eval config](configs/eval_mpr.yaml)); record the actual model and backend for each run.
Freeze model revisions and inference settings before comparisons; no fine-tuning.

Report final-answer exact match (EM), token F1, evidence recall, abstention rate,
tokens, retrieval calls, and latency. Define numeric/date/unit scoring for MPR
before final evaluation. MPR has no gold intermediate answers, so do not report
gold per-hop or all-hops-correct accuracy for it. Keep those metrics in separate,
aligned MoreHopQA diagnostic runs, not autonomous traces with unmatched steps.

**Gold answers** are dataset-provided reference final answers used for scoring.
**Gold decompositions** are annotated intermediate subquestions or reasoning steps,
often with intermediate answers. **Gold evidence** identifies the source statements
supporting an answer; it is not a reasoning decomposition. These annotations are
evaluation labels, not generator or verifier inputs. Use the default gold-free
question loader, and never put MPR question IDs in prompts because they encode the
hop count. Source statements themselves remain available through retrieval.

Start integration with a 10-question smoke run, then a fixed development pilot.
See [baseline documentation](docs/baselines.md), [verification documentation](src/verification/README.md),
and [evaluation documentation](src/evaluation/README.md). On Colab, [notebooks/mpr_colab.ipynb](notebooks/mpr_colab.ipynb)
runs the whole MPR experiment. Otherwise, make the splits with
`evaluation.splits --dataset mpr --qids-dir ...`, run `baselines.run --dataset mpr
--qids-file <pilot|eval>.txt`, then score with `evaluation.evaluate` (see docs/baselines.md §1).

## Collaboration
Work in a task branch; open a pull request into main and request one teammate review.
Do not commit directly to main after initialization. This is a team convention, not an enforced branch rule.
Keep PRs small; synchronize main before starting the next task.
See CONTRIBUTING.md and docs/interfaces.md.
Use individual Colab notebooks for development; use shared Drive for datasets and run artifacts.
GitHub shares code, not GPU memory or runtime state.
Never commit credentials, model weights, raw datasets, or large outputs.

## Results

On the 900 MPR eval questions, step verification does not raise exact match
(IRCoT 33.4 → 33.6, ReAct 43.8 → 45.4, both n.s.), while the retrieval-matched
rewrite control raises IRCoT to 46.8 (p < 0.001). Details in
[docs/baselines.md §9](docs/baselines.md); related work in
[docs/related_work.md](docs/related_work.md).
