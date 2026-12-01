# retrieval

Owner: Zhenghao. BM25 retrieval over the source passages of MoreHopQA and MEQA, implemented against docs/interfaces.md.

Build the indexes once with `python -m retrieval.build`, then call `load_retriever(dataset, index_root).retrieve(query, top_k=5)`.
Use `load_questions(dataset, index_root)` to get questions without gold labels. Only evaluation should pass `with_gold=True`.

The built indexes live in the shared Drive folder, not in Git.
Settings, the question file format, retrieval results and open decisions are in docs/retrieval.md.
