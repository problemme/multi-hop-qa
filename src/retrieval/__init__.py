"""This is the retrieval package. It finds the most relevant passages for a query with BM25.

Other modules only need two functions from here.
load_retriever() opens a built index, and its retrieve() returns the top passages.
load_questions() gives the questions without gold answers, so models cannot see them by accident.

For MPR, every user has their own index, so retriever_for() picks the right one for a question.

Example:
    from retrieval import load_retriever, load_questions
    r = load_retriever("morehopqa", "/content/drive/MyDrive/557_final/indexes")
    hits = r.retrieve("Who directed The Prince and Me?", top_k=5)

    from retrieval import retriever_for
    ROOT = "/content/drive/MyDrive/557_final/indexes"
    for q in load_questions("mpr", ROOT, split="dev", users=[0, 1, 2], n_hops=[3, 4, 5]):
        hits = retriever_for(q, ROOT).retrieve(q["question"], top_k=5)
"""
from .retriever import Retriever, load_questions, load_retriever, retriever_for
from .text import TOKENIZER_VERSION, tokenize

__all__ = ["Retriever", "load_retriever", "load_questions", "retriever_for", "tokenize", "TOKENIZER_VERSION"]
