"""Construcción única de features, compartida por backtest y ejecución en vivo.

`build_features` recibe velas OHLC en UTC (y opcionalmente la columna `dxy`, ya
alineada con `data.synchronizer.align_auxiliary`) y devuelve solo columnas
causales: el valor en la fila t usa información disponible al cierre de t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gold_quant_bot.features.kalman import kalman_regression, kalman_trend
from gold_quant_bot.features.sessions import session_features
from gold_quant_bot.features.volatility import atr, log_returns


@dataclass(frozen=True)
class FeatureConfig:
    """Hiperparámetros de los features. Cambiarlos es un experimento (SPEC §6)."""

    atr_period: int = 14
    momentum_bars: tuple[int, ...] = (4, 16)
    # Escalas pensadas para log-precios de 15m (retornos del orden de 1e-3).
    kalman_process_var: float = 1e-8
    kalman_obs_var: float = 1e-6
    regression_delta: float = 1e-5
    regression_obs_var: float = 1e-6


def build_features(ohlc: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Devuelve la matriz de features alineada con el índice de `ohlc`."""
    cfg = config or FeatureConfig()
    missing = {"open", "high", "low", "close"} - set(ohlc.columns)
    if missing:
        raise ValueError(f"Faltan columnas OHLC: {sorted(missing)}")
    if not isinstance(ohlc.index, pd.DatetimeIndex) or ohlc.index.tz is None:
        raise ValueError("Se requiere un DatetimeIndex con zona horaria UTC")

    log_close = np.log(ohlc["close"])
    ret = log_returns(ohlc["close"])
    atr_series = atr(ohlc, cfg.atr_period)

    parts: list[pd.DataFrame | pd.Series] = [
        ret,
        (atr_series / ohlc["close"]).rename("atr_pct"),
    ]
    for bars in cfg.momentum_bars:
        parts.append(
            ret.rolling(bars, min_periods=bars).sum().rename(f"mom_{bars}")
        )

    trend = kalman_trend(
        log_close, process_var=cfg.kalman_process_var, obs_var=cfg.kalman_obs_var
    )
    parts.append(trend[["kf_velocity", "kf_zscore"]])
    parts.append(
        ((log_close - trend["kf_level"]) / (atr_series / ohlc["close"])).rename("kf_dist_atr")
    )

    if "dxy" in ohlc.columns:
        reg = kalman_regression(
            log_close,
            np.log(ohlc["dxy"]),
            delta=cfg.regression_delta,
            obs_var=cfg.regression_obs_var,
        )
        parts.append(reg[["kr_beta", "kr_zscore"]])

    parts.append(session_features(ohlc.index))
    return pd.concat(parts, axis=1)
