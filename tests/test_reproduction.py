"""Guards the Python reproduction: if a dependency upgrade or a code change moves any of
the published numbers, these tests fail before the README goes out of date."""
import numpy as np
import pytest

from model import CUTOFFS, auc, confusion, fit_model, load, predict, prepare, split


@pytest.fixture(scope="module")
def fitted():
    df = prepare(load())
    train, test = split(df)
    return df, train, test, fit_model(train)


def test_sample_sizes(fitted):
    df, train, test, _ = fitted
    assert (len(df), len(train), len(test)) == (9976, 6983, 2993)


def test_fit_matches_report(fitted):
    *_, fit = fitted
    assert fit.prsquared == pytest.approx(0.2181, abs=1e-4)
    assert fit.aic == pytest.approx(6145.15, abs=0.01)
    assert np.exp(fit.params["term_60"]) == pytest.approx(0.0664, abs=1e-4)
    assert np.exp(10_000 * fit.params["total_debit_limit"]) == pytest.approx(1.335, abs=1e-3)


def test_backtest_matches_report(fitted):
    _, _, test, fit = fitted
    y, p = test["gradeA"].values, predict(fit, test)
    assert auc(y, p) == pytest.approx(0.823, abs=1e-3)
    expected = {0.25: (1548, 731, 146, 568), 0.30: (1752, 527, 232, 482), 0.50: (2177, 102, 499, 215)}
    for c in CUTOFFS:
        m = confusion(y, p, c)
        assert (m["TN"], m["FP"], m["FN"], m["TP"]) == expected[c]


def test_auc_helper_on_a_known_case():
    # perfect ranking -> 1, reversed ranking -> 0
    assert auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
