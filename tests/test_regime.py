"""Régimen HMM (solo filtering) y exponente de Hurst. Datos sintéticos con semilla fija."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM

from gold_quant_bot.models.regime import (
    RegimeModel,
    filter_regime_probs,
    fit_regime_hmm,
    rolling_hurst,
)


def regime_data(
    n_blocks: int = 8, block: int = 250, seed: int = 11
) -> tuple[pd.DataFrame, np.ndarray]:
    """Bloques alternos de baja (0.05 %) y alta (0.25 %) volatilidad."""
    rng = np.random.default_rng(seed)
    truth = np.repeat(np.arange(n_blocks) % 2, block)
    sigma = np.where(truth == 0, 0.0005, 0.0025)
    ret = rng.normal(0.0, sigma)
    index = pd.date_range("2024-01-01", periods=len(ret), freq="15min", tz="UTC")
    return pd.DataFrame({"log_ret": ret, "abs_ret": np.abs(ret)}, index=index), truth


@pytest.fixture(scope="module")
def fitted() -> tuple[RegimeModel, pd.DataFrame, np.ndarray]:
    X, truth = regime_data()
    # Solo el retorno: |retorno| no es gaussiano y degrada el HMM (ver docstring de regime.py).
    X = X[["log_ret"]]
    model = fit_regime_hmm(X.iloc[:1000], n_states=2, seed=0)
    return model, X, truth


def test_states_are_ordered_by_volatility(fitted: tuple) -> None:
    model, X, _ = fitted
    variances = model.state_variance("log_ret")
    assert variances[0] < variances[1]
    other = fit_regime_hmm(X.iloc[1000:], n_states=2, seed=5)
    assert other.state_variance("log_ret")[0] < other.state_variance("log_ret")[1]


def test_filter_recovers_true_regimes_out_of_sample(fitted: tuple) -> None:
    model, X, truth = fitted
    probs = filter_regime_probs(model, X)
    out = probs["regime_state"].to_numpy()[1000:]
    # Los únicos errores admisibles son el retraso causal al cambiar de régimen.
    assert (out == truth[1000:]).mean() > 0.95


def test_probabilities_are_valid(fitted: tuple) -> None:
    model, X, _ = fitted
    probs = filter_regime_probs(model, X)
    p = probs[["regime_p0", "regime_p1"]].to_numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
    assert np.diag(model.transmat).min() > 0.95  # regímenes persistentes, no ruido
    assert ((p >= 0) & (p <= 1)).all()


def test_filter_is_causal_under_truncation(fitted: tuple) -> None:
    model, X, _ = fitted
    full = filter_regime_probs(model, X)
    for cut in (1, 2, 250, 777, 1501):
        pd.testing.assert_frame_equal(filter_regime_probs(model, X.iloc[:cut]), full.iloc[:cut])


def test_filter_matches_hmmlearn_only_at_last_step(fitted: tuple) -> None:
    """En el último paso, filtrado == suavizado; antes, el suavizado usa el futuro."""
    model, X, _ = fitted
    hmm = GaussianHMM(n_components=2, covariance_type="diag")
    hmm.startprob_ = model.startprob
    hmm.transmat_ = model.transmat
    hmm.means_ = model.means
    hmm.covars_ = model.covars
    Z = model.scale(X)
    smoothed = hmm.predict_proba(Z)
    ours = filter_regime_probs(model, X)[["regime_p0", "regime_p1"]].to_numpy()
    np.testing.assert_allclose(ours[-1], smoothed[-1], atol=1e-8)
    assert np.abs(ours[:-1] - smoothed[:-1]).max() > 0.05


def test_missing_rows_only_propagate(fitted: tuple) -> None:
    model, X, _ = fitted
    gappy = X.copy()
    gappy.iloc[300] = np.nan
    probs = filter_regime_probs(model, gappy)
    p_prev = probs.iloc[299][["regime_p0", "regime_p1"]].to_numpy(dtype=float)
    p_gap = probs.iloc[300][["regime_p0", "regime_p1"]].to_numpy(dtype=float)
    np.testing.assert_allclose(p_gap, p_prev @ model.transmat, atol=1e-12)


def test_fit_rejects_bad_input() -> None:
    X, _ = regime_data(2, 50)
    with pytest.raises(ValueError):
        fit_regime_hmm(X, n_states=1)
    with pytest.raises(ValueError):
        fit_regime_hmm(X.iloc[:5], n_states=2)
    two_cols = fit_regime_hmm(X[["log_ret", "abs_ret"]], n_states=2, seed=0)
    with pytest.raises(KeyError):
        filter_regime_probs(two_cols, X[["log_ret"]])


# --- Hurst ------------------------------------------------------------------------


def _series(values: np.ndarray) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=len(values), freq="15min", tz="UTC")
    return pd.Series(values, index=index)


def test_hurst_random_walk_trending_and_mean_reverting() -> None:
    rng = np.random.default_rng(4)
    n = 3000
    walk = np.cumsum(rng.normal(0, 1, n))
    eps = rng.normal(0, 1, n)
    persistent = np.zeros(n)
    for t in range(1, n):
        persistent[t] = 0.6 * persistent[t - 1] + eps[t]
    trending = np.cumsum(persistent)
    reverting = np.zeros(n)
    for t in range(1, n):
        reverting[t] = 0.7 * reverting[t - 1] + eps[t]

    h_walk = rolling_hurst(_series(walk), window=500).iloc[-1000:].mean()
    h_trend = rolling_hurst(_series(trending), window=500).iloc[-1000:].mean()
    h_rev = rolling_hurst(_series(reverting), window=500).iloc[-1000:].mean()
    assert 0.4 < h_walk < 0.6
    assert h_trend > h_walk + 0.1
    assert h_rev < h_walk - 0.1


def test_hurst_is_causal_and_needs_full_window() -> None:
    rng = np.random.default_rng(9)
    s = _series(np.cumsum(rng.normal(0, 1, 900)))
    full = rolling_hurst(s, window=200)
    assert full.iloc[:199].isna().all()
    assert full.iloc[199:].notna().all()
    for cut in (150, 200, 451, 899):
        pd.testing.assert_series_equal(rolling_hurst(s.iloc[:cut], window=200), full.iloc[:cut])
