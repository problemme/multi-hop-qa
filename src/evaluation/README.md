# evaluation

Owner: Shutong. Splits, scoring, cost tracking and error analysis, implemented against
docs/interfaces.md. CPU only.

## 1. Make the splits (once per dataset, then share the file)

```bash
PYTHONPATH=src python -m evaluation.splits \
    --questions /content/drive/MyDrive/557_final/indexes/morehopqa/questions.jsonl \
    --dataset morehopqa --dev-fraction 0.2 --pilot-size 50 --seed 42 \
    --out /content/drive/MyDrive/557_final/splits/morehopqa_splits.json
```

- **MoreHopQA** has no official split. Questions are split by `group_id`, so questions from the
  same original question never land on both sides. `dev` is for prompt design, `eval` is for the
  final numbers. The output reports `groups_crossing_splits` (must be 0).
- **MEQA** keeps the official split: `dev` for prompt design, official `test` becomes `eval`.
- **MPR** keeps its released folds: `fold_tag` 0 (`dev`) for prompt design, 1 (`test`) becomes
  `eval`, 2 (`spare`) is unused. `--users` and `--hops` restrict both to the agreed subset;
  `--eval-per-hop N` keeps a fixed-seed sample of N eval questions per user and hop count
  (default: all, i.e. 100 per user and hop count). The pilot is spread evenly over the
  (user, hop count) cells.
- All get a fixed `pilot` set (50 dev questions, seed 42, as in configs/pilot.yaml).
- `--qids-dir` also writes `pilot.txt`, `dev.txt`, `eval.txt` (one qid per line) for
  `baselines.run --qids-file`, so every condition runs the same questions.
- Use `eval` only once, for the final numbers. Never tune prompts on it.

MPR (proposed subset from docs/retrieval.md §7.4: users 0–2, hops 3–5):

```bash
PYTHONPATH=src python -m evaluation.splits \
    --questions /content/drive/MyDrive/557_final/indexes/mpr_u{0,1,2}/questions.jsonl \
    --dataset mpr --users 0 1 2 --hops 3 4 5 --pilot-size 45 --seed 42 \
    --out /content/drive/MyDrive/557_final/splits/mpr_splits.json \
    --qids-dir /content/drive/MyDrive/557_final/splits/mpr_qids
```

## 2. Score the runs

One JSONL file per condition, one Run per line (docs/interfaces.md).

```bash
PYTHONPATH=src python -m evaluation.evaluate \
    --questions /content/drive/MyDrive/557_final/indexes/morehopqa/questions.jsonl \
    --splits /content/drive/MyDrive/557_final/splits/morehopqa_splits.json --split pilot \
    --runs ircot=runs/ircot.jsonl react=runs/react.jsonl \
           ircot_verify=runs/ircot_verify.jsonl react_verify=runs/react_verify.jsonl \
    --compare ircot_verify:ircot react_verify:react \
    --cost-config configs/cost.yaml --out outputs/eval/morehopqa_pilot
```

Outputs:

| file | contents |
|---|---|
| `per_question.csv` | one row per (condition, question): EM, F1, lenient match, per-hop scores, evidence recall, tokens, cost, failure category, hop count, user |
| `summary.json` / `summary.md` | means with 95% bootstrap CIs, paired differences (new minus baseline, same questions), per-question flips, failure counts, EM and abstention by hop count, EM by reasoning type, cost assumptions, code commits and model revisions seen |
| `review_sample.csv` | runs with verifier verdicts, sampled per failure category, to check by hand (verifier false positives / negatives) |
| `accuracy.png`, `accuracy_vs_cost.png` | figures for the report |

For MPR, give every user's file to `--questions` (as in the splits command) and the MPR splits file.

Try it without real runs: `PYTHONPATH=src python -m evaluation.mock --out outputs/mock`, then point
`--questions` at `outputs/mock/questions.jsonl` and `--runs` at `outputs/mock/runs/*.jsonl`.

## 3. Scoring rules

| metric | rule |
|---|---|
| EM, token F1 | SQuAD/HotpotQA normalization (lowercase, no accents, punctuation or a/an/the). MEQA multi-item answers are compared as sets, in any order |
| lenient | the gold appears in the prediction, or the prediction in the gold, as whole words after normalization ("1" does not match "15"); multi-item golds need every item. For MEQA spans ("finish line" vs. "the finish line of the Boston Marathon"). Report next to EM, not instead of it |
| MPR answers | compared as values, using `answer_value`/`answer_type` from retrieval. **Numbers:** the prediction's number (after the last `=`, thousands commas removed, fractions evaluated) rounded to the decimals the gold shows must equal the gold value: `0.150 kg` and `0.15` match `0.15 (kg)`, `0.2` does not. `--num-rel-tol` optionally accepts a relative error (default 0). **Units are not compared or converted** (`150 g` ≠ `0.15 (kg)`), as the release does not convert them. **Dates:** first date in the prediction, any common format, must equal the gold date. The 6 unparsed answers use string EM. F1 and lenient equal EM for MPR |
| abstentions | score 0 (docs/interfaces.md) |
| MEQA empty answers | `--empty-answers exclude` (default) drops the 56 questions with no gold answer; `abstain` counts abstaining as correct. Team decision pending (docs/retrieval.md §6.2) |
| hop accuracy, all hops correct | step *i* answer vs gold hop *i* answer (EM). Only meaningful for the annotated-subquestion diagnostic runs. Empty for MPR, which has no gold intermediate answers; MPR is broken down by hop count instead |
| evidence recall | MoreHopQA and MPR: share of `gold_doc_ids` found in any step's `passage_ids` |
| article hit | MEQA: any used passage comes from the question's own article |
| comparisons | paired bootstrap over the questions every condition answered (10,000 resamples, seed 42): EM, F1, lenient, abstention, tokens, retrieval calls, latency, GPU cost |
| failure category `stopped` | the run did not end normally: `status` if logged, otherwise the baselines runner's `stop_reason` (`max_hops`, ...; `answered` counts as normal) |
| cost | tokens from the Run; GPU cost needs `latency_seconds`. Assumptions in configs/cost.yaml |

## 4. Optional Run fields (please log these if you can)

Not yet in docs/interfaces.md. Evaluation works without them, but some columns stay empty:

- Run: `latency_seconds` or `seconds` (GPU cost), `repair_count`, `status` (`ok` / `max_hops` / `error`)
  or `stop_reason` (written by `baselines.run`)
- Step: `verdict` (`{"status": "supported" | "contradicted" | "insufficient_evidence", "feedback": ...}`),
  `is_repair` (true for the retried step)
- `input_tokens` / `output_tokens` may be per-model dicts, e.g. `{"generator": 812, "verifier": 240}`
- `config.name` names the condition when `--runs` is given without `NAME=`
