"""Retornos logarítmicos y ATR, ambos causales (solo usan datos hasta t)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    """r_t = ln(C_t / C_{t-1}). La primera vela queda en NaN."""
    return np.log(close).diff().rename("log_ret")


def true_range(ohlc: pd.DataFrame) -> pd.Series:
    """Rango verdadero: max(H-L, |H-C_prev|, |L-C_prev|)."""
    prev_close = ohlc["close"].shift(1)
    ranges = pd.concat(
        [
            ohlc["high"] - ohlc["low"],
            (ohlc["high"] - prev_close).abs(),
            (ohlc["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1, skipna=True).rename("true_range")


def atr(ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR de Wilder: media exponencial recursiva con alfa = 1/period.

    `adjust=False` hace la recursión estrictamente causal, por lo que truncar la
    serie no cambia ningún valor anterior.
    """
    if period < 1:
        raise ValueError("period debe ser >= 1")
    tr = true_range(ohlc)
    return (
        tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().rename(f"atr_{period}")
    )
