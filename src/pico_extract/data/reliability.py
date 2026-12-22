"""How far the crowd labels agree with the expert labels on the doubly annotated test docs.

The training set has crowd labels only, so a field is worth training on only if the crowd
labels for it roughly match what experts mark. Gold (expert) labels are the reference
throughout: precision = share of crowd-marked units that experts also marked.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

Span = tuple[int, int]


def prf(tp: float, n_pred: float, n_ref: float) -> dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def token_counts(pred: Sequence[bool], ref: Sequence[bool]) -> tuple[int, int, int]:
    """(true positives, predicted positives, reference positives) for one doc."""
    if len(pred) != len(ref):
        raise ValueError("label sequences differ in length")
    tp = sum(1 for a, b in zip(pred, ref, strict=True) if a and b)
    return tp, sum(map(bool, pred)), sum(map(bool, ref))


def _overlaps(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def span_counts(pred: Sequence[Span], ref: Sequence[Span], exact: bool) -> tuple[int, int, int, int]:
    """(matched predicted spans, n predicted, matched reference spans, n reference).

    exact=True needs identical boundaries; exact=False accepts any token overlap. Precision
    and recall are counted separately because one long span can overlap several short ones."""

    def match(a: Span, b: Span) -> bool:
        return a == b if exact else _overlaps(a, b)

    tp_pred = sum(1 for p in pred if any(match(p, r) for r in ref))
    tp_ref = sum(1 for r in ref if any(match(p, r) for p in pred))
    return tp_pred, len(pred), tp_ref, len(ref)


def span_prf(tp_pred: int, n_pred: int, tp_ref: int, n_ref: int) -> dict[str, float]:
    p = tp_pred / n_pred if n_pred else 0.0
    r = tp_ref / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def bootstrap_ci(
    rows: Sequence[tuple],
    stat: Callable[[Sequence[tuple]], float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval of `stat` over documents resampled with replacement."""
    rng = random.Random(seed)
    n = len(rows)
    vals = sorted(stat([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = vals[int(alpha / 2 * n_boot)]
    hi = vals[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def summed(rows: Sequence[tuple], score: Callable[..., dict[str, float]], key: str = "f1") -> float:
    """Micro-average: sum the per-doc counts, then score."""
    totals = [sum(col) for col in zip(*rows, strict=True)]
    return score(*totals)[key]
