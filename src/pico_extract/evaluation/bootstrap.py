"""Percentile bootstrap over documents, for one system and for the difference of two."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence

from pico_extract.evaluation.scoring import metrics

N_BOOT = 2000
SEED = 0
ALPHA = 0.05


def total(rows: Sequence[Counter[str]]) -> Counter[str]:
    out: Counter[str] = Counter()
    for r in rows:
        out.update(r)
    return out


def _resampled_metrics(
    systems: Sequence[Sequence[Counter[str]]], n_boot: int, seed: int
) -> Iterator[list[dict[str, float | None]]]:
    """For each resample, the metrics of every system on the same drawn documents."""
    n = len(systems[0])
    rng = random.Random(seed)
    # Counts that are zero everywhere stay zero in every resample, and metrics() assumes 0.
    columns = [{k: [r[k] for r in rows] for k, t in total(rows).items() if t} for rows in systems]
    for _ in range(n_boot):
        docs = rng.choices(range(n), k=n)
        yield [metrics({k: sum(map(col.__getitem__, docs)) for k, col in cols.items()}) for cols in columns]


def percentile_interval(values: Sequence[float], alpha: float = ALPHA) -> tuple[float, float]:
    v = sorted(values)
    return v[int(alpha / 2 * len(v))], v[min(len(v) - 1, int((1 - alpha / 2) * len(v)))]


def _summary(value: float | None, draws: list[float | None]) -> dict:
    defined = [d for d in draws if d is not None]
    out = {"value": value, "ci": None if value is None else list(percentile_interval(defined))}
    if value is not None and len(defined) < len(draws):
        out["undefined_resamples"] = len(draws) - len(defined)
    return out


def evaluate(rows: Sequence[Counter[str]], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, dict]:
    """metric -> {'value', 'ci'}; an undefined metric has value None and ci None."""
    point = metrics(total(rows))
    draws = [m for (m,) in _resampled_metrics([rows], n_boot, seed)]
    return {k: _summary(v, [d[k] for d in draws]) for k, v in point.items()}


def compare(
    rows_a: Sequence[Counter[str]], rows_b: Sequence[Counter[str]], n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, dict]:
    """metric -> A minus B with a paired interval: each resample draws documents once and scores
    both systems on them. Both row lists must be in the same document order (see score_all)."""
    if len(rows_a) != len(rows_b):
        raise ValueError("the two systems were scored on different documents")

    def diff(a: dict, b: dict) -> dict[str, float | None]:
        return {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in a}

    point = diff(metrics(total(rows_a)), metrics(total(rows_b)))
    draws = [diff(a, b) for a, b in _resampled_metrics([rows_a, rows_b], n_boot, seed)]
    return {k: _summary(v, [d[k] for d in draws]) for k, v in point.items()}
