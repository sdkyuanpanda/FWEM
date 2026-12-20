"""BM25 ranking of passages for a query (Robertson and Zaragoza, 2009). No dependency."""

import math
import re
from collections import Counter

K1 = 1.2
B = 0.75


def words(text: str) -> list[str]:
    """Returns the words of a text in lower case, in order."""
    return re.findall(r"\w+", text.lower())


def scores(passages: list[str], query: str, k1: float = K1, b: float = B) -> list[float]:
    """Returns the BM25 score of each passage for a query."""
    counts = [Counter(words(text)) for text in passages]
    sizes = [sum(count.values()) for count in counts]
    mean = max(sum(sizes), 1) / max(len(sizes), 1)
    having = Counter(word for count in counts for word in count)
    total = len(passages)
    asked = sorted(set(words(query)))
    found = []
    for count, size in zip(counts, sizes, strict=True):
        norm = k1 * (1 - b + b * size / mean)
        score = 0.0
        for word in asked:
            f = count[word]
            if f:
                idf = math.log(1 + (total - having[word] + 0.5) / (having[word] + 0.5))
                score += idf * f * (k1 + 1) / (f + norm)
        found.append(score)
    return found


def rank(passages: list[str], query: str) -> list[int]:
    """Returns the indices of the passages, best BM25 score first. A tie keeps the text order."""
    found = scores(passages, query)
    return sorted(range(len(passages)), key=lambda n: -found[n])
