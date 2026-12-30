"""Split documents into chunks and rank them with BM25, written from scratch."""
import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to was "
    "what when where which who why with does do".split()
)


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    text: str


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def chunk_pages(source: str, pages: list[str], size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Overlapping word windows, so an answer on a boundary is not cut in half."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks = []
    for number, page in enumerate(pages, start=1):
        words = page.split()
        for start in range(0, len(words), size - overlap):
            chunks.append(Chunk(source, number, " ".join(words[start:start + size])))
            if start + size >= len(words):
                break
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = (sum(self.lengths) / len(chunks) if chunks else 0) or 1
        self.doc_freq = Counter(term for c in self.counts for term in c)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        total = len(self.chunks)
        results = []
        for chunk, counts, length in zip(self.chunks, self.counts, self.lengths):
            score = 0.0
            for term in set(tokenize(query)):
                tf = counts[term]
                if not tf:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                norm = self.k1 * (1 - self.b + self.b * length / self.average)
                score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                results.append((chunk, score))
        results.sort(key=lambda r: r[1], reverse=True)
        return results[:top_k]
