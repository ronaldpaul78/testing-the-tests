"""Datos sintéticos con semilla fija. No son precios reales: solo sirven para
verificar propiedades matemáticas (causalidad, costos, riesgo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ohlc_xau() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1500
    index = pd.date_range("2024-03-01", periods=n, freq="15min", tz="UTC")
    close = 2000.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.8, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)
    # Huecos realistas: algunas velas sin cotización.
    df.iloc[[100, 101, 700]] = np.nan
    return df


@pytest.fixture
def dxy_series(ohlc_xau: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(7)
    n = len(ohlc_xau)
    values = 104.0 * np.exp(np.cumsum(rng.normal(0, 0.0003, n)))
    s = pd.Series(values, index=ohlc_xau.index, name="DXY")
    s.iloc[[300, 900, 901, 902]] = np.nan
    return s
