"""Momentum de series temporales (Moskowitz, Ooi y Pedersen, 2012) para N activos.

Agnóstico al activo: recibe índices de retorno total (sesiones × activos, NaN donde un
activo no cotiza) y devuelve pesos objetivo para `backtest.portfolio`.

Especificación canónica aprobada (ensayo 5):
- señal: log(TR_t / TR_{t−L}) con L = 252 sesiones válidas del activo;
- volatilidad: desviación EWMA (com = 60, mínimo 60 observaciones) de los log-retornos
  diarios del TR, anualizada con √252;
- peso_i = signo(señal_i) × mín(σ* / σ_i, tope) / N, con σ* = 15 %, tope = 1, N = nº de
  activos de la cesta (exposición bruta ≤ 1, sin apalancamiento);
- rebalanceo mensual: decisión al cierre de la primera sesión de cada mes (cambio de mes
  respecto a la sesión anterior del calendario común), ejecución en la apertura siguiente;
- sin señal o sin volatilidad válidas → peso 0 (plano).
Todo es causal: el valor en t solo usa datos hasta t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_STALE_SESSIONS = 5  # si un activo no cotiza en la fecha de decisión, se usa su último valor


@dataclass(frozen=True)
class TsmomSpec:
    lookback: int = 252
    vol_com: float = 60.0
    vol_min_periods: int = 60
    target_vol: float = 0.15
    max_weight: float = 1.0
    annualization: float = 252.0
    rebalance: str = "monthly"  # "monthly" o "every_n"
    every_n: int = 21
    long_only: bool = False  # True = línea base "valor de la señal" (mismo tamaño, siempre largo)

    def __post_init__(self) -> None:
        if self.lookback < 2 or self.vol_com <= 0 or self.vol_min_periods < 2:
            raise ValueError("Parámetros de señal o volatilidad no válidos")
        if not 0 < self.target_vol <= 1 or not 0 < self.max_weight <= 1:
            raise ValueError("target_vol y max_weight deben estar en (0, 1]")
        if self.rebalance not in ("monthly", "every_n") or self.every_n < 1:
            raise ValueError("rebalance debe ser 'monthly' o 'every_n' con every_n >= 1")


def momentum(tr: pd.Series, lookback: int) -> pd.Series:
    """log(TR_t / TR_{t−L}) contando solo sesiones en las que el activo cotiza."""
    valid = tr.dropna()
    mom = np.log(valid / valid.shift(lookback))
    return mom.reindex(tr.index)


def ewma_volatility(tr: pd.Series, com: float, min_periods: int, annualization: float) -> pd.Series:
    """Desviación EWMA de los log-retornos diarios del TR, anualizada."""
    valid = tr.dropna()
    returns = np.log(valid).diff()
    vol = returns.ewm(com=com, min_periods=min_periods).std() * math.sqrt(annualization)
    return vol.reindex(tr.index)


def rebalance_flags(
    index: pd.DatetimeIndex,
    spec: TsmomSpec,
    *,
    anchor: int = 0,
    calendar_tz: str = "America/New_York",
) -> pd.Series:
    """True en las sesiones de decisión. Mensual: primera sesión de cada mes."""
    flags = np.zeros(len(index), dtype=bool)
    if spec.rebalance == "monthly":
        local = index.tz_convert(calendar_tz)
        month = local.year * 12 + local.month
        flags[1:] = month[1:] != month[:-1]
    else:
        pos = np.arange(len(index))
        flags = (pos >= anchor) & ((pos - anchor) % spec.every_n == 0)
    return pd.Series(flags, index=index, name="rebalance")


def tsmom_targets(
    tr: pd.DataFrame,
    spec: TsmomSpec,
    *,
    anchor: int = 0,
    calendar_tz: str = "America/New_York",
) -> pd.DataFrame:
    """Pesos objetivo (NaN fuera de las fechas de decisión)."""
    n_assets = tr.shape[1]
    weights = pd.DataFrame(np.nan, index=tr.index, columns=tr.columns)
    flags = rebalance_flags(tr.index, spec, anchor=anchor, calendar_tz=calendar_tz).to_numpy()
    for asset in tr.columns:
        mom = momentum(tr[asset], spec.lookback).ffill(limit=MAX_STALE_SESSIONS)
        vol = ewma_volatility(
            tr[asset], spec.vol_com, spec.vol_min_periods, spec.annualization
        ).ffill(limit=MAX_STALE_SESSIONS)
        direction = np.ones(len(mom)) if spec.long_only else np.sign(mom.to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.minimum(spec.target_vol / vol.to_numpy(), spec.max_weight)
        w = direction * size / n_assets
        w = np.where(np.isfinite(mom.to_numpy()) & np.isfinite(w), w, 0.0)
        weights.loc[flags, asset] = w[flags]
    return weights


def first_decision_position(targets: pd.DataFrame) -> int:
    """Primera sesión de decisión con alguna posición distinta de cero."""
    active = (targets.fillna(0.0).abs().sum(axis=1) > 0).to_numpy()
    if not active.any():
        raise ValueError("La estrategia nunca toma posición")
    return int(np.flatnonzero(active)[0])


def equal_weight_targets(
    index: pd.DatetimeIndex,
    assets: list[str],
    flags: pd.Series,
    *,
    scale: float,
    start: int,
) -> pd.DataFrame:
    """Línea base pasiva: scale / N en cada activo, en las fechas de decisión desde `start`."""
    if not 0 < scale <= 1:
        raise ValueError("scale debe estar en (0, 1]")
    weights = pd.DataFrame(np.nan, index=index, columns=assets)
    active = flags.to_numpy() & (np.arange(len(index)) >= start)
    weights.loc[active, :] = scale / len(assets)
    return weights
