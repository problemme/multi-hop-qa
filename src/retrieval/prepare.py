"""This file cleans up the raw datasets before we build the index.

For each dataset it makes two things.
passages.jsonl is the corpus we search. Each line is one passage.
questions.jsonl is every question in one shared format, with its gold answers kept for evaluation.

Only the source text goes into passages.jsonl.
Questions, answers and explanations never go in, so the retriever cannot cheat.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

# MEQA comes with an official train/dev/test split. We keep it as it is.
MEQA_SPLITS = {"train": "collected_train.json", "dev": "collected_dev.json", "test": "collected_test.json"}


def _h(s: str, n: int = 10) -> str:
    """Short fingerprint of a string. Same text always gives the same id."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


# ============================== MoreHopQA ==============================

def prepare_morehopqa(path: Path) -> tuple[list[dict], list[dict], dict]:
    data = json.loads(Path(path).read_text())

    # Build the corpus from the Wikipedia paragraphs that come with each question.
    # Many questions share paragraphs, so we keep each (title, text) only once.
    # One title ("Chiang Hsiao-wu") appears with two different texts. We keep both.
    passages: dict[str, dict] = {}
    title_to_ids: dict[str, list[str]] = defaultdict(list)
    for ex in data:
        for title, sents in ex["context"]:
            text = " ".join(s.strip() for s in sents).strip()
            doc_id = "morehopqa:" + _h(title + "\n" + text)
            if doc_id not in passages:
                passages[doc_id] = {
                    "doc_id": doc_id, "title": title, "text": text, "source": "morehopqa",
                    "meta": {"wiki_title": title},
                }
                title_to_ids[title].append(doc_id)

    # Now the questions. Each hop remembers which passage holds its answer,
    # so we can measure retrieval recall later.
    questions, unmapped = [], 0
    for ex in data:
        local_titles = {t for t, _ in ex["context"]}
        hops = []
        for h in ex["question_decomposition"]:
            t = h.get("paragraph_support_title") or ""
            gold = [d for d in title_to_ids.get(t, [])] if t else []
            if t and not gold:
                unmapped += 1
            hops.append({
                "sub_id": h["sub_id"], "question": h["question"], "answer": h["answer"],
                "support_title": t, "gold_doc_ids": gold,
                # The last hop is arithmetic, symbolic or commonsense. It has no passage to retrieve.
                "needs_retrieval": bool(t),
            })
        questions.append({
            "qid": ex["_id"],
            "dataset": "morehopqa",
            # MoreHopQA has no official split. The evaluation code assigns dev and eval.
            "split": None,
            # Questions like "abc_1" and "abc_7" come from the same original question "abc".
            # They must stay in the same split, otherwise dev leaks into eval.
            "group_id": ex["_id"].rsplit("_", 1)[0],
            "question": ex["question"],
            "answer": ex["answer"],
            "answers": [ex["answer"]],
            "answer_type": ex.get("answer_type"),
            "reasoning_type": ex.get("reasoning_type"),
            "hops": hops,
            "gold_doc_ids": sorted({d for h in hops for d in h["gold_doc_ids"]}),
            # The paragraphs that came with this question. Used for the "search only here" setting.
            "oracle_doc_ids": sorted({d for t in local_titles for d in title_to_ids[t]}),
            "flags": [],
        })
    stats = {
        "n_questions": len(questions), "n_passages": len(passages),
        "n_titles": len(title_to_ids),
        "titles_with_multiple_versions": sorted(t for t, v in title_to_ids.items() if len(v) > 1),
        "hop_support_titles_not_in_corpus": unmapped,
        "n_groups": len({q["group_id"] for q in questions}),
    }
    return list(passages.values()), questions, stats


# ================================= MEQA =================================

# MEQA writes intermediate answers like "consorted@675".
# We checked: the number is not a position in the article text, so we cannot use it.
_OFFSET_RE = re.compile(r"@\d+")


def _parse_meqa_step(step: str) -> dict:
    """Split one explanation step into its sub-question and its answer.

    "What event is before #1 has a Participant? consorted@675"
    becomes question "What event is before #1 has a Participant?" and answer "consorted".
    The original string is kept in "raw" just in case.
    """
    step = step or ""
    if "?" in step:
        q, a = step.rsplit("?", 1)
        q = q.strip() + "?"
    else:
        q, a = "", step
    answer = _OFFSET_RE.sub("", a).strip()
    return {"question": q, "answer": answer, "raw": step}


def _split_answers(ans) -> list[str]:
    """Some MEQA answers hold several items, like "port, USS Cole". We turn them into a list."""
    if isinstance(ans, list):
        return [str(a).strip() for a in ans if str(a).strip()]
    return [a.strip() for a in str(ans).split(",") if a.strip()]


def chunk_words(text: str, size: int, stride: int) -> list[tuple[int, str]]:
    """Cut a long article into windows of `size` words, starting a new window every `stride` words.

    When stride is smaller than size, windows overlap.
    The overlap keeps a sentence from being cut in half and lost between two passages.
    Returns (start word, text) for each window.
    """
    words = text.split()
    if len(words) <= size:
        return [(0, " ".join(words))]
    chunks, start = [], 0
    while True:
        chunks.append((start, " ".join(words[start:start + size])))
        if start + size >= len(words):
            break
        start += stride
    return chunks


def prepare_meqa(meqa_dir: Path, chunk_size: int = 100, chunk_stride: int = 50) -> tuple[list[dict], list[dict], dict]:
    """Make the MEQA corpus and questions.

    chunk_size and chunk_stride are optional.
    100 words with a 50-word step means every word appears in two passages.
    Smaller chunks give more precise hits but split more evidence apart.
    If you change them, rebuild the index. The manifest records the values.
    """
    meqa_dir = Path(meqa_dir)
    raw = {split: json.loads((meqa_dir / fname).read_text()) for split, fname in MEQA_SPLITS.items()}

    # Many questions ask about the same news article, so we keep each article once.
    # There are only 213 different articles in all of MEQA.
    articles: dict[str, str] = {}
    for split in MEQA_SPLITS:
        for ex in raw[split]:
            articles.setdefault(f"a{_h(ex['context'])}", ex["context"])

    # Articles are long (about 600 words, up to 4,000), so we cut them into overlapping windows.
    passages = []
    for art_id in sorted(articles):
        for k, (start, text) in enumerate(chunk_words(articles[art_id], chunk_size, chunk_stride)):
            passages.append({
                "doc_id": f"meqa:{art_id}:{k:03d}", "title": "", "text": text, "source": "meqa",
                "meta": {"article_id": art_id, "chunk_index": k, "start_word": start},
            })
    art_to_ids = defaultdict(list)
    for p in passages:
        art_to_ids[p["meta"]["article_id"]].append(p["doc_id"])

    questions, art_splits = [], defaultdict(set)
    seen_ids: dict[str, int] = defaultdict(int)
    for split in MEQA_SPLITS:
        for ex in raw[split]:
            # The release reuses 137 example_ids for different questions.
            # We add the split name, and "#2", "#3" for repeats, so every question id is unique.
            base_qid = f"{split}:{ex['example_id']}"
            seen_ids[base_qid] += 1
            qid = base_qid if seen_ids[base_qid] == 1 else f"{base_qid}#{seen_ids[base_qid]}"
            art_id = f"a{_h(ex['context'])}"
            art_splits[art_id].add(split)
            answers = _split_answers(ex["answer"])

            # 56 questions have an empty answer. We mark them here.
            # The team still has to decide whether to drop them or score them as "should abstain".
            flags = []
            if not answers:
                flags.append("empty_answer")
            if not ex["explanation"]:
                flags.append("no_explanation")
            questions.append({
                "qid": qid,
                "example_id": ex["example_id"],
                "dataset": "meqa",
                "split": split,
                # Questions about the same article are grouped together.
                "group_id": art_id,
                "question": ex["question"],
                "answer": ex["answer"],
                # A list, so evaluation can score multi-item answers in any order.
                "answers": answers,
                "hops": [_parse_meqa_step(s) for s in ex["explanation"]],
                "gold_article_id": art_id,
                # MEQA does not say which passage holds each answer, so this stays empty.
                "gold_doc_ids": [],
                # All chunks of this question's own article. Used for the "search only here" setting.
                "oracle_doc_ids": art_to_ids[art_id],
                "flags": flags,
            })
    stats = {
        "n_questions": len(questions),
        "per_split": {s: len(raw[s]) for s in MEQA_SPLITS},
        "n_articles": len(articles), "n_passages": len(passages),
        "chunk_size_words": chunk_size, "chunk_stride_words": chunk_stride,
        "articles_in_multiple_splits": {"+".join(sorted(v)): n for v, n in
                                        _count(tuple(sorted(s)) for s in art_splits.values() if len(s) > 1).items()},
        "empty_answer_questions": sum("empty_answer" in q["flags"] for q in questions),
        "qid_unique": len({q["qid"] for q in questions}) == len(questions),
        "reused_example_ids": sum(1 for v in seen_ids.values() if v > 1),
    }
    return passages, questions, stats


# ============================ small helpers ============================

def _count(it):
    out = defaultdict(int)
    for x in it:
        out[x] += 1
    return dict(out)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read a file written by write_jsonl."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
