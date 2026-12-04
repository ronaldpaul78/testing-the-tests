"""Varianza de Sharpe entre ensayos en frecuencia diaria (decisión previa al ensayo 5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.experiments.trials import daily_equivalent_sharpes, sharpe_variance_daily

# Sharpe anualizados de la estrategia de los ensayos 1-4, tal como están en el log.
LOG = pd.DataFrame({"n_trials": [1, 2, 3, 4], "sharpe_annualized": [-0.425, 0.065, -1.110, 0.116]})


def test_conversion_to_daily_frequency() -> None:
    daily = daily_equivalent_sharpes(LOG)
    np.testing.assert_allclose(daily.to_numpy(), LOG["sharpe_annualized"] / math.sqrt(252))


def test_variance_includes_the_new_trial_and_uses_ddof_1() -> None:
    new = 0.8
    expected = np.var(np.array([-0.425, 0.065, -1.110, 0.116, new]) / math.sqrt(252), ddof=1)
    assert sharpe_variance_daily(LOG, new) == pytest.approx(expected)
    # Equivale a la varianza anual dividida entre 252.
    annual = np.var([-0.425, 0.065, -1.110, 0.116, new], ddof=1)
    assert sharpe_variance_daily(LOG, new) == pytest.approx(annual / 252)


def test_is_not_the_mixed_frequency_variance() -> None:
    # Con Sharpe por periodo de 15m/1h mezclados el resultado sería otro: lo descarta.
    per_period_mixed = [-0.002761, 0.000422, -0.007221, 0.001517]
    wrong = np.var(per_period_mixed, ddof=1)
    assert sharpe_variance_daily(LOG) != pytest.approx(wrong, rel=1e-3)


def test_degenerate_cases() -> None:
    assert sharpe_variance_daily(LOG.iloc[:1]) == 0.0
    nan_log = pd.DataFrame({"sharpe_annualized": [np.nan, 0.5]})
    assert sharpe_variance_daily(nan_log) == 0.0
    with pytest.raises(ValueError):
        sharpe_variance_daily(pd.DataFrame({"x": [1]}))
