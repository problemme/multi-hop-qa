# Retrieval module (`src/retrieval`)

Owner: Zhenghao Zhang. BM25 retrieval over the source passages of human-verified
MoreHopQA and MEQA, plus the normalised question files every other module reads.
CPU only; no GPU needed.

## 1. Build (once, then share the output folder)

```bash
pip install numpy scipy            # already present in Colab
PYTHONPATH=src python -m retrieval.build \
    --morehopqa /content/drive/MyDrive/557_final/morehopqa_final.json \
    --meqa-dir  /content/drive/MyDrive/557_final \
    --out       /content/drive/MyDrive/557_final/indexes
PYTHONPATH=src python -m retrieval.evaluate --index-root /content/drive/MyDrive/557_final/indexes
RETRIEVAL_INDEX_ROOT=/content/drive/MyDrive/557_final/indexes pytest -q tests/test_retrieval.py
```

In Colab: clone the repo, mount Drive, then run the
commands above from the repo root. Build takes about 1 s; `evaluate` about 20 s. The index folder (passages, questions,
BM25 weights, manifest) lives on the shared Drive, **not in Git**.
Same inputs and settings always give the same `index_version`.

## 2. Use (other modules)

```python
import sys; sys.path.append("src")          # from the repo root
from retrieval import load_retriever, load_questions

r = load_retriever("morehopqa", "/content/drive/MyDrive/557_final/indexes")   # or "meqa"
hits = r.retrieve("Kam Heskin plays Paige Morgan in which 2004 film?", top_k=5)
# [{"passage_id": "morehopqa:a9a95acf0f", "document_id": "morehopqa:Kam Heskin",
#   "text": "...", "retrieval_score": 34.48,                  # <- Passage (docs/interfaces.md)
#   "title": "Kam Heskin", "rank": 1, "source": "morehopqa", "meta": {...}}, ...]   # extras

qs = load_questions("morehopqa", INDEX_ROOT)                  # controllers / verifier: NO gold fields
gold = load_questions("morehopqa", INDEX_ROOT, with_gold=True)  # evaluation only

r.n_calls            # retrieval calls since last reset -> Run.retrieval_calls
r.reset_counters()   # call once per question
r.retrieve(q, top_k=5, restrict_to=question["oracle_doc_ids"], tag=question["qid"])  # scoped search
r.version            # index_version -> record with every run (dataset ID)
```

Contract (docs/interfaces.md): `retrieve(query: str, top_k: int = 5) -> list[Passage]`,
`Passage = {passage_id, document_id, text, retrieval_score}`. `document_id` is the Wikipedia title
(MoreHopQA) or the article id (MEQA; all chunks of one article share it). Extra keys are additive.
Ties are broken by `passage_id`, so results are deterministic. `top_k` is the knob for the
matched-retrieval control. `Step.passage_ids` should hold `passage_id` values.

`load_questions(..., with_gold=False)` drops `answer`, `answers`, `hops`, `gold_doc_ids`,
`gold_article_id`, `answer_type`, `reasoning_type` and `flags` (they reveal the answer form, the
required operation, or that an answer is empty), so generator/verifier code cannot see them by accident.

## 3. Settings (recorded in each `manifest.json`)

| setting | value |
|---|---|
| scoring | Okapi BM25, Lucene IDF `ln(1 + (N - df + 0.5)/(df + 0.5))`, k1 = 1.2, b = 0.75 |
| tokenizer | `v1-lower-nfkd-alnum-stop`: lowercase, strip accents, `[a-z0-9]+`, fixed English stopword list |
| indexed text | passage title + passage text only (never questions, answers, decompositions or explanations) |
| MoreHopQA corpus | all supplied context paragraphs, deduplicated by (title, text): **601 passages / 600 titles** (`Chiang Hsiao-wu` has two different versions, kept as two passages) |
| MEQA corpus | 213 unique articles (dedup by exact text), split into **100-word windows with stride 50 (50-word overlap)**: **2,466 passages** (~11.6 per article) |

## 4. `questions.jsonl` schema

| field | MoreHopQA | MEQA |
|---|---|---|
| `qid` (= Run.question_id) | `_id` | `<split>:<example_id>` (+ `#2` etc. when the release reuses an id, see §6) |
| `split` | `null`; evaluation assigns dev/eval | official `train` / `dev` / `test` |
| `group_id` | original 2-hop question (`_id` minus the last `_N`); **must not cross splits** | article id |
| `question`, `answer` | as released | as released |
| `answers` | `[answer]` | list (comma-split or released list), for order-insensitive scoring |
| `hops` | `{sub_id, question, answer, support_title, gold_doc_ids, needs_retrieval}` | `{question, answer, raw}`; `@N` annotations stripped from `answer` |
| `gold_doc_ids` | gold passages of hops 1 and 2 | `[]` (no passage-level gold) |
| `oracle_doc_ids` | the question's own context paragraphs | all chunks of the question's article |
| extras | `answer_type`, `reasoning_type` | `example_id`, `gold_article_id`, `flags` (`empty_answer`, `no_explanation`) |

Gold fields are for **evaluation and dev-set prompt design only**. Controllers and the verifier
should load questions with `load_questions(..., with_gold=False)` (the default).

## 5. Sanity results (all questions, query = text as given)

MoreHopQA (passage-level gold):

| k | question recall (full question as query) | hop recall (gold sub-question as query) |
|---|---|---|
| 1 | 48.3% | 87.4% |
| 3 | 76.2% | 98.7% |
| 5 | **79.9%** | **98.7%** |
| 10 | 83.0% | 99.1% |

MEQA (approximate; no passage gold):

| k | article hit, whole corpus | answer string in top-k, whole corpus | answer string in top-k, **within own article** |
|---|---|---|---|
| 3 | 49.1% | 45.8% | 68.7% |
| 5 | **53.8%** | **51.2%** | **75.4%** |
| 10 | 60.6% | 59.2% | 79.4% |

Takeaways: for MoreHopQA, retrieving per sub-question is nearly perfect, so decomposition
(IRCoT/ReAct) matters more than the retriever. For MEQA, whole-corpus retrieval finds the right
article only about half the time. Event questions are abstract and the 213 articles share topics
(attacks, bombings), so retrieval scope is a decision for the team (see §6).

## 6. Data notes and open decisions (need team agreement)

1. **MEQA retrieval scope.** MEQA is a reading-comprehension benchmark: each question comes with its
   article. Options: (a) retrieve within the question's own article (`restrict_to=oracle_doc_ids`;
   closest to the benchmark), or (b) the whole 213-article corpus (harder; about 54% article hit@5).
   The proposal says "BM25 over MEQA's article passages" without fixing this. Suggest (a) as the main
   setting and (b) as a stress test.
2. **MEQA empty answers.** 56 questions have `[]` or `""` as the answer (47 of them also have no
   explanation). They are flagged `empty_answer`. Evaluation needs to decide: exclude them, or score
   them as "should abstain".
3. **MEQA intermediate answers are event triggers** (e.g. `murder`, `consorted`), not entities. The
   `@N` numbers are not character or whitespace-token offsets into `context` (they match under 5% of the
   time), so they are dropped. Per-hop scoring for MEQA has to compare trigger words.
4. **MEQA ids.** 137 `example_id`s are reused for different questions in the release, so `qid` adds
   the split and an occurrence suffix.
5. **MEQA articles cross splits.** 17 of 213 articles appear in more than one official split
   (16 dev+train, 1 dev+test+train). We keep the official split (as the proposal says); just note that
   dev-set prompt tuning sees articles that also appear in train.
6. **MoreHopQA splits.** No official split; 1118 questions come from 307 original questions (`group_id`).
   Any dev/eval split must keep each `group_id` on one side; `retrieval.evaluate.leakage_report(questions, assignment)`
   checks this.
7. **Counts.** MEQA files = official GitHub release (identical SHA-256), 2,099 questions
   (1,629 / 182 / 288). The repo README says 2,093 and the paper abstract 2,243; report the 2,099 we use.
   `morehopqa_final_150samples.json` is a subset of the 1118 questions and is not used.
