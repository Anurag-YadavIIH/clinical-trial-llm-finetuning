import pytest

from pico_extract.data.reliability import bootstrap_ci, prf, span_counts, span_prf, summed, token_counts


def test_token_counts_and_prf():
    tp, n_pred, n_ref = token_counts([1, 1, 0, 0], [1, 0, 1, 0])
    assert (tp, n_pred, n_ref) == (1, 2, 2)
    assert prf(tp, n_pred, n_ref) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert prf(0, 0, 0)["f1"] == 0.0


def test_token_counts_length_mismatch():
    with pytest.raises(ValueError):
        token_counts([1], [1, 0])


def test_span_counts_exact_vs_overlap():
    pred, ref = [(0, 3), (5, 6)], [(1, 3), (8, 9)]
    assert span_counts(pred, ref, exact=True) == (0, 2, 0, 2)
    assert span_counts(pred, ref, exact=False) == (1, 2, 1, 2)
    # one long predicted span covering two reference spans: precision 1, recall 1
    assert span_prf(*span_counts([(0, 10)], [(1, 2), (4, 5)], exact=False))["f1"] == 1.0


def test_bootstrap_ci_brackets_point_estimate():
    rows = [(1, 1, 1)] * 30 + [(0, 1, 1)] * 10
    point = summed(rows, prf)
    lo, hi = bootstrap_ci(rows, lambda r: summed(r, prf), n_boot=500)
    assert lo <= point <= hi
    assert bootstrap_ci(rows, lambda r: summed(r, prf), n_boot=500) == (lo, hi)  # seeded
