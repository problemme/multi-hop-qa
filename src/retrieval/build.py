"""This file builds the search indexes for all datasets with one command.

It runs prepare.py to clean the data, then bm25.py to build the index,
and writes everything into one folder per dataset.
It also writes manifest.json, which records the settings and an index_version.
Same data and same settings always give the same index_version.
So if two people's versions match, they are searching exactly the same index.

Run it like this (from the repo root):

    PYTHONPATH=src python -m retrieval.build \\
        --morehopqa /path/to/morehopqa_final.json \\
        --meqa-dir  /path/to/folder_with_collected_files \\
        --out       /path/to/indexes

You can give only --morehopqa or only --meqa-dir to build just one dataset.

For MPR, point --mpr-dir at the unzipped folder with question_answer_0.json to question_answer_11.json:

    PYTHONPATH=src python -m retrieval.build --mpr-dir /path/to/mpr --out /path/to/indexes

This builds one index per user, in folders mpr_u0 to mpr_u11.
--mpr-users is optional, for example --mpr-users 0 1 2 builds only those users.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from .bm25 import BM25Index
from .prepare import prepare_meqa, prepare_morehopqa, prepare_mpr, write_jsonl
from .text import TOKENIZER_VERSION, tokenize

# Default settings. Every one of them can be changed from the command line.
# k1 and b are the standard BM25 values (see bm25.py).
# Stopwords are removed because it usually helps BM25.
# MEQA articles are cut into 100-word chunks that start every 50 words (see prepare.py).
DEFAULTS = dict(k1=1.2, b=0.75, remove_stopwords=True, meqa_chunk_size=100, meqa_chunk_stride=50)


def _sha256(path: Path) -> str:
    """Fingerprint of a whole file. Proves which version of the raw data was used."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_one(dataset: str, passages: list[dict], questions: list[dict], stats: dict,
              out_dir: Path, sources: dict[str, str], cfg: dict) -> dict:
    """Build and save the index for one dataset, then write its manifest."""
    out_dir = Path(out_dir)

    # The title is searched together with the text. Wikipedia titles are often the key entity.
    toks = [tokenize((p["title"] + " " + p["text"]).strip(), cfg["remove_stopwords"]) for p in passages]
    index = BM25Index.build(toks, k1=cfg["k1"], b=cfg["b"])
    write_jsonl(out_dir / "passages.jsonl", passages)
    write_jsonl(out_dir / "questions.jsonl", questions)
    index.save(out_dir)

    # index_version is a fingerprint of the corpus plus every setting.
    # Changing the data or any setting gives a new version, so old results are never mixed up with new ones.
    corpus_hash = hashlib.sha256("\n".join(p["doc_id"] + "\t" + p["text"] for p in passages).encode()).hexdigest()
    settings = {"tokenizer_version": TOKENIZER_VERSION, "remove_stopwords": cfg["remove_stopwords"],
                "k1": cfg["k1"], "b": cfg["b"]}
    if dataset == "meqa":
        settings.update(chunk_size_words=cfg["meqa_chunk_size"], chunk_stride_words=cfg["meqa_chunk_stride"])
    version = hashlib.sha256((corpus_hash + json.dumps(settings, sort_keys=True)).encode()).hexdigest()[:12]
    manifest = {
        "dataset": dataset,
        "index_version": version,
        "corpus_sha256": corpus_hash,
        **settings,
        "n_passages": len(passages),
        "n_vocab": len(index.vocab),
        "indexed_fields": "title + passage text only (no questions, answers, decompositions, explanations)",
        "source_files_sha256": sources,
        "stats": stats,
        # The build time is for information only. It is not part of index_version.
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--morehopqa", type=Path, help="morehopqa_final.json (human-verified, 1118 q)")
    ap.add_argument("--meqa-dir", type=Path, help="folder with collected_{train,dev,test}.json")
    ap.add_argument("--mpr-dir", type=Path, help="folder with question_answer_<user>.json files")
    # Optional. Without it, every user file found in --mpr-dir is built. Each takes a few seconds.
    ap.add_argument("--mpr-users", type=int, nargs="+", default=None)
    ap.add_argument("--out", type=Path, required=True)
    # The options below are only for experiments. Leave them alone for the main runs.
    ap.add_argument("--k1", type=float, default=DEFAULTS["k1"])
    ap.add_argument("--b", type=float, default=DEFAULTS["b"])
    ap.add_argument("--keep-stopwords", action="store_true")
    ap.add_argument("--meqa-chunk-size", type=int, default=DEFAULTS["meqa_chunk_size"])
    ap.add_argument("--meqa-chunk-stride", type=int, default=DEFAULTS["meqa_chunk_stride"])
    a = ap.parse_args(argv)
    cfg = dict(k1=a.k1, b=a.b, remove_stopwords=not a.keep_stopwords,
               meqa_chunk_size=a.meqa_chunk_size, meqa_chunk_stride=a.meqa_chunk_stride)
    if not (a.morehopqa or a.meqa_dir or a.mpr_dir):
        ap.error("give --morehopqa, --meqa-dir and/or --mpr-dir")

    if a.morehopqa:
        p, q, s = prepare_morehopqa(a.morehopqa)
        m = build_one("morehopqa", p, q, s, a.out / "morehopqa",
                      {a.morehopqa.name: _sha256(a.morehopqa)}, cfg)
        print(f"[morehopqa] {m['n_passages']} passages, {len(q)} questions, version {m['index_version']}")
    if a.meqa_dir:
        p, q, s = prepare_meqa(a.meqa_dir, cfg["meqa_chunk_size"], cfg["meqa_chunk_stride"])
        srcs = {f.name: _sha256(f) for f in sorted(a.meqa_dir.glob("collected_*.json"))}
        m = build_one("meqa", p, q, s, a.out / "meqa", srcs, cfg)
        print(f"[meqa] {m['n_passages']} passages from {s['n_articles']} articles, {len(q)} questions, "
              f"version {m['index_version']}")
    if a.mpr_dir:
        found = sorted(int(f.stem.rsplit("_", 1)[1]) for f in a.mpr_dir.glob("question_answer_*.json"))
        users = found if a.mpr_users is None else a.mpr_users
        if not users:
            ap.error(f"no question_answer_<user>.json files in {a.mpr_dir}")
        for u in users:
            f = a.mpr_dir / f"question_answer_{u}.json"
            p, q, s = prepare_mpr(f, u)
            m = build_one(f"mpr_u{u}", p, q, s, a.out / f"mpr_u{u}", {f.name: _sha256(f)}, cfg)
            print(f"[mpr_u{u}] {m['n_passages']} passages ({s['n_duplicate_statements_merged']} duplicates merged), "
                  f"{len(q)} questions, version {m['index_version']}")


if __name__ == "__main__":
    main()
