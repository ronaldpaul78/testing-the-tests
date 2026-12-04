"""Prueba de truncamiento (SPEC §5): f(df[:t]) == f(df)[:t] para todo feature.

Para añadir un feature nuevo, añade una entrada a FEATURES.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.data.news_filter import (
    NewsCalendar,
    NewsEvent,
    NewsFilterConfig,
    bar_block_mask,
)
from gold_quant_bot.features.kalman import kalman_regression, kalman_trend
from gold_quant_bot.features.pipeline import build_features
from gold_quant_bot.features.sessions import session_features
from gold_quant_bot.features.volatility import atr, log_returns
from gold_quant_bot.models.events import cusum_flags
from gold_quant_bot.models.regime import filter_regime_probs, fit_regime_hmm, rolling_hurst

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame | pd.Series]

_FIXED_NEWS_CALENDAR = NewsCalendar(
    (
        NewsEvent(
            timestamp=pd.Timestamp("2024-03-04 13:30:00", tz="UTC"),
            event="Synthetic NFP",
            impact="high",
            currency="USD",
            scheduled=True,
        ),
        NewsEvent(
            timestamp=pd.Timestamp("2024-03-07 15:00:00", tz="UTC"),
            event="Synthetic Emergency Event",
            impact="high",
            currency="USD",
            scheduled=False,
        ),
    )
)
_FIXED_NEWS_CFG = NewsFilterConfig()


def _frozen_regime_model() -> object:
    """HMM entrenado UNA vez con datos sintéticos propios y congelado (SPEC §5)."""
    rng = np.random.default_rng(123)
    ret = np.concatenate([rng.normal(0, 0.0005, 300), rng.normal(0, 0.002, 300)])
    index = pd.date_range("2023-01-01", periods=ret.size, freq="15min", tz="UTC")
    return fit_regime_hmm(pd.DataFrame({"log_ret": ret}, index=index), n_states=2, seed=0)


_FROZEN_REGIME = _frozen_regime_model()

FEATURES: dict[str, FeatureFn] = {
    "log_returns": lambda d: log_returns(d["close"]),
    "atr_14": lambda d: atr(d, 14),
    "sessions": lambda d: session_features(d.index),
    "kalman_trend": lambda d: kalman_trend(np.log(d["close"])),
    "kalman_regression": lambda d: kalman_regression(np.log(d["close"]), np.log(d["dxy"])),
    "pipeline_with_dxy": lambda d: build_features(d),
    "pipeline_without_dxy": lambda d: build_features(d.drop(columns=["dxy"])),
    "news_block_mask": lambda d: bar_block_mask(
        d.index, pd.Timedelta("15min"), _FIXED_NEWS_CALENDAR, _FIXED_NEWS_CFG
    ),
    "regime_filter": lambda d: filter_regime_probs(
        _FROZEN_REGIME,  # type: ignore[arg-type]
        log_returns(d["close"]).to_frame("log_ret"),
    ),
    "hurst": lambda d: rolling_hurst(np.log(d["close"]), window=200, max_lag=20),
    "cusum_events": lambda d: cusum_flags(
        log_returns(d["close"]),
        2.0 * log_returns(d["close"]).rolling(96, min_periods=96).std(),
    ),
}

# Cortes en los bordes y junto a los huecos NaN del fixture (100, 101, 700), más una
# malla densa. Con solo los 9 primeros, una fuga de una vela en el ATR (`shift(-1)` en el
# cierre previo) pasaba la prueba: en esos cortes el cierre siguiente caía por azar
# dentro del rango de la vela (hallazgo de la auditoría de mutaciones del artículo).
CUT_POINTS = tuple(sorted({1, 2, 15, 101, 102, 450, 701, 902, 1203, *range(23, 1500, 61)}))


def assert_no_leakage(fn: FeatureFn, data: pd.DataFrame) -> None:
    full = fn(data)
    for cut in CUT_POINTS:
        partial = fn(data.iloc[:cut])
        expected = full.iloc[:cut]
        if isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(partial, expected, check_exact=True)
        else:
            pd.testing.assert_frame_equal(partial, expected, check_exact=True)


@pytest.fixture
def data(ohlc_xau: pd.DataFrame, dxy_series: pd.Series) -> pd.DataFrame:
    return ohlc_xau.assign(dxy=dxy_series)


@pytest.mark.parametrize("name", sorted(FEATURES))
def test_feature_is_causal(name: str, data: pd.DataFrame) -> None:
    assert_no_leakage(FEATURES[name], data)


def test_harness_detects_leaky_feature(data: pd.DataFrame) -> None:
    """La prueba debe fallar con un feature que mira al futuro."""

    def leaky(d: pd.DataFrame) -> pd.Series:
        return d["close"].rolling(5, center=True).mean()

    with pytest.raises(AssertionError):
        assert_no_leakage(leaky, data)


def test_kalman_outputs_are_finite_after_warmup(data: pd.DataFrame) -> None:
    trend = kalman_trend(np.log(data["close"]))
    reg = kalman_regression(np.log(data["close"]), np.log(data["dxy"]))
    assert trend["kf_level"].iloc[50:].notna().all()
    valid = reg["kr_zscore"].dropna()
    assert len(valid) > 1000
    assert np.isfinite(valid).all()
