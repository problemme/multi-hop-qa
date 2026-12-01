"""This is the retrieval package. It finds the most relevant passages for a query with BM25.

Other modules only need two functions from here.
load_retriever() opens a built index, and its retrieve() returns the top passages.
load_questions() gives the questions without gold answers, so models cannot see them by accident.

Example:
    from retrieval import load_retriever, load_questions
    r = load_retriever("morehopqa", "/content/drive/MyDrive/557_final/indexes")
    hits = r.retrieve("Who directed The Prince and Me?", top_k=5)
"""
from .retriever import Retriever, load_questions, load_retriever
from .text import TOKENIZER_VERSION, tokenize

__all__ = ["Retriever", "load_retriever", "load_questions", "tokenize", "TOKENIZER_VERSION"]
