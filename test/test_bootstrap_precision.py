import numpy as np
import pytest

from sacrebleu.metrics import TER
from sacrebleu.significance import Result, _bootstrap_resample, _paired_ar_test, _paired_bs_test


STATS = [[2**24+1, 2**24+7], [2**24+3, 2**24+13],
         [2**24+5, 2**24+21]]
BASELINE = [[row[0]-2, row[1]] for row in STATS]
SEED = 19
N = 59


def ter_ratio(rows):
    edits = sum(row[0] for row in rows)
    length = sum(row[1] for row in rows)
    return 100 * edits / length


def exact_scores(stats, indices):
    return np.array([ter_ratio([stats[int(i)] for i in idx]) for idx in indices])


def exact_interval(scores):
    ordered = sorted(scores.tolist())
    lo = len(ordered)//40
    return sum(ordered)/len(ordered), (ordered[-lo-1]-ordered[lo])/2


def test_single_bootstrap_preserves_large_counts(monkeypatch):
    monkeypatch.setenv("SACREBLEU_SEED", str(SEED))
    _, scores = _bootstrap_resample(STATS, TER(), N)
    indices = np.random.default_rng(SEED).choice(len(STATS), (N,len(STATS)), replace=True)
    np.testing.assert_allclose([s.score for s in scores], exact_scores(STATS, indices),
                               atol=1e-12, rtol=0)


def paired_input(monkeypatch):
    metric = TER()
    monkeypatch.setattr(metric, "_extract_corpus_statistics", lambda *args: STATS)
    return {"TER": (BASELINE, Result(ter_ratio(BASELINE)))}, {"TER": metric}


def test_paired_bootstrap_interval_preserves_large_counts(monkeypatch):
    baseline, metrics = paired_input(monkeypatch)
    _, results = _paired_bs_test(baseline, "system", ["a"]*len(STATS), None,
                                 metrics, N, seed=SEED)
    idx = np.random.default_rng(SEED).choice(len(STATS), (N,len(STATS)), replace=True)
    mean, ci = exact_interval(exact_scores(STATS, idx))
    np.testing.assert_allclose([results["TER"].mean, results["TER"].ci], [mean,ci], rtol=0,atol=1e-12)


def test_paired_bootstrap_probability_preserves_large_counts(monkeypatch):
    baseline, metrics = paired_input(monkeypatch)
    _, results = _paired_bs_test(baseline, "system", ["a"]*len(STATS), None,
                                 metrics, N, seed=SEED)
    idx = np.random.default_rng(SEED).choice(len(STATS), (N,len(STATS)), replace=True)
    diffs = abs(exact_scores(STATS,idx)-exact_scores(BASELINE,idx))
    expected = (1 + np.count_nonzero(diffs-diffs.mean() > abs(ter_ratio(STATS)-ter_ratio(BASELINE))))/(N+1)
    assert results["TER"].p_value == pytest.approx(expected, abs=1e-14)


def test_ar_bootstrap_interval_preserves_large_counts(monkeypatch):
    baseline, metrics = paired_input(monkeypatch)
    _, results = _paired_ar_test(baseline, "system", ["a"]*len(STATS), None,
                                 metrics, N, n_ar_confidence=N, seed=SEED)
    rng = np.random.default_rng(SEED)
    rng.integers(2, size=(N,len(STATS)), dtype=bool)
    idx = rng.choice(len(STATS), (N,len(STATS)), replace=True)
    mean, ci = exact_interval(exact_scores(STATS, idx))
    np.testing.assert_allclose([results["TER"].mean, results["TER"].ci], [mean,ci], rtol=0,atol=1e-12)
