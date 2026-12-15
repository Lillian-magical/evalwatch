"""A small help-center bot for the demo: BM25 retrieval plus an extractive answer.

No model and no API key: it retrieves passages from corpus.jsonl with BM25 and answers with
the retrieved sentence that best matches the question. That keeps every number in the
demo free and reproducible. The point is not the bot; it is what evalwatch shows when the
bot changes.

Two versions, like a main branch and a pull request:

* ``answer``: chunks of two sentences with the article title prepended, and light
  stemming ("returns" and "returning" both match "return").
* ``answer_pr``: a "simplify the retriever" change that drops the titles and the stemming.
  It looks harmless in review.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

CORPUS = Path(__file__).with_name("corpus.jsonl")
TOP_K = 3

_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "me",
        "of",
        "on",
        "or",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str  # what the answer is drawn from
    indexed: str  # what retrieval searches


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _tokens(text: str, *, stem: bool) -> list[str]:
    words = [w for w in _WORD.findall(text.lower()) if w not in _STOP]
    return [_stem(w) for w in words] if stem else words


class BM25:
    def __init__(self, chunks: list[Chunk], *, stem: bool, k1: float = 1.5, b: float = 0.75):
        self.chunks, self.stem, self.k1, self.b = chunks, stem, k1, b
        self.docs = [Counter(_tokens(c.indexed, stem=stem)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> list[Chunk]:
        terms = _tokens(query, stem=self.stem)
        scored = []
        for i, doc in enumerate(self.docs):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            if s > 0:
                scored.append((s, -i))
        scored.sort(reverse=True)
        return [self.chunks[-i] for _, i in scored[:k]]


def _articles() -> list[dict[str, str]]:
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()]


def _chunk(*, with_title: bool) -> list[Chunk]:
    chunks = []
    for a in _articles():
        sentences = _SENTENCE.split(a["text"])
        for i in range(0, len(sentences), 2):
            text = " ".join(sentences[i : i + 2])
            indexed = f"{a['title']}. {text}" if with_title else text
            chunks.append(Chunk(a["id"], text, indexed))
    return chunks


@cache
def _index(version: str) -> BM25:
    if version == "main":
        return BM25(_chunk(with_title=True), stem=True)
    return BM25(_chunk(with_title=False), stem=False)


def _respond(question: str, version: str) -> dict:
    index = _index(version)
    hits = index.search(question, TOP_K)
    if not hits:
        return {"output": "Sorry, I couldn't find that in our help pages.", "retrieved_ids": []}
    # Answer with the sentence from the top passages that shares the most words with the
    # question, preferring higher-ranked passages on ties.
    q = set(_tokens(question, stem=index.stem))
    best, best_score = hits[0].text, -1.0
    for rank, chunk in enumerate(hits):
        for sentence in _SENTENCE.split(chunk.text):
            overlap = len(q & set(_tokens(sentence, stem=index.stem)))
            score = overlap - rank * 0.5
            if score > best_score:
                best, best_score = sentence, score
    return {
        "output": best,
        "model": f"bm25-extractive-{version}",
        "retrieved_ids": list(dict.fromkeys(c.doc_id for c in hits)),
        "retrieved_context": [c.text for c in hits],
    }


def answer(question: str) -> dict:
    """The main-branch bot."""
    return _respond(question, "main")


def answer_pr(question: str) -> dict:
    """The pull request: no titles in chunks, no stemming."""
    return _respond(question, "pr")
