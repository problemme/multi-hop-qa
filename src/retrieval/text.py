"""This file turns text into a list of words (tokens) for BM25.

The index and the queries must be split into words in exactly the same way.
That is why this logic lives in one place and nowhere else.
If you change anything here, also change TOKENIZER_VERSION.
An old index will then refuse to load, which reminds you to rebuild it.
"""
from __future__ import annotations

import re
import unicodedata

# Bump this string whenever the rules below change.
TOKENIZER_VERSION = "v1-lower-nfkd-alnum-stop"

# Common English words that carry no meaning for matching, so we drop them.
# The list is written out here instead of downloaded from NLTK, so results never depend on a download.
# Question words like "who" and "which" are included, because the passages rarely contain them.
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split())

# A word is a run of lowercase letters or digits. Punctuation is thrown away.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase the text and remove accents, so "Pérez" and "perez" match."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.lower().split())


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Split text into words.

    remove_stopwords is on by default. Turning it off keeps words like "the",
    which usually makes BM25 a little worse, but you can try it as an experiment.
    """
    toks = _TOKEN_RE.findall(normalize(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks
