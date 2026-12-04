"""Two-video choice metrics: position bias vs. content signal (Section 4.3).

For one pair (still video, changed video) the model is prompted twice:

* order A: the changed video is "Video 1"
* order B: the changed video is "Video 2"

and for each prompt we read the score gap

    g = log P("Video 1") - log P("Video 2")

(the two candidates share every token but the last, so this is the difference
of the next-token log-probabilities of "1" and "2").

A preference for an answer position adds the same amount ``b`` to both gaps;
the content adds ``s`` in order A and ``-s`` in order B. From
``g_A = b + s`` and ``g_B = b - s``::

    b = (g_A + g_B) / 2      # position bias   (> 0: towards "Video 1")
    s = (g_A - g_B) / 2      # content signal  (> 0: towards the changed video)

Per condition we report

* ``answer``  - % of pairs answered correctly in both orders, ``s > |b|`` (chance 25%)
* ``score``   - % of pairs whose signal points to the changed video, ``s > 0`` (chance 50%)
* ``single``  - % correct in a single order, averaged over both orders (chance 50%);
  this is the number comparable with the human baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Iterable, Sequence


def decompose(g_a: float, g_b: float) -> tuple[float, float]:
    """Return ``(b, s)`` from the score gaps of one pair in orders A and B."""
    return (g_a + g_b) / 2.0, (g_a - g_b) / 2.0


@dataclass(frozen=True)
class PairResult:
    g_a: float
    g_b: float

    @property
    def bias(self) -> float:
        return decompose(self.g_a, self.g_b)[0]

    @property
    def signal(self) -> float:
        return decompose(self.g_a, self.g_b)[1]

    @property
    def correct_a(self) -> bool:  # correct answer in order A is "Video 1"
        return self.g_a > 0

    @property
    def correct_b(self) -> bool:  # correct answer in order B is "Video 2"
        return self.g_b < 0

    @property
    def correct_both(self) -> bool:
        # equivalent to s > |b|
        return self.correct_a and self.correct_b

    @property
    def score_points_to_change(self) -> bool:
        return self.signal > 0


@dataclass(frozen=True)
class ConditionSummary:
    n: int
    answer: float  # % correct in both orders
    score: float   # % with s > 0
    single: float  # % correct in a single order, averaged over orders


def summarize(pairs: Iterable[tuple[float, float]]) -> ConditionSummary:
    """Summarize a condition from ``(g_A, g_B)`` per pair."""
    results = [PairResult(a, b) for a, b in pairs]
    n = len(results)
    if n == 0:
        raise ValueError("no pairs")
    answer = sum(r.correct_both for r in results) / n
    score = sum(r.score_points_to_change for r in results) / n
    single = sum(r.correct_a + r.correct_b for r in results) / (2 * n)
    return ConditionSummary(n, 100 * answer, 100 * score, 100 * single)


def binomial_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def above_chance_threshold(n: int, p: float, alpha: float = 0.05) -> int:
    """Smallest count k with a one-sided binomial p-value P(X >= k) < alpha."""
    for k in range(n + 1):
        if binomial_sf(k, n, p) < alpha:
            return k
    raise ValueError("no count reaches significance")


def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
