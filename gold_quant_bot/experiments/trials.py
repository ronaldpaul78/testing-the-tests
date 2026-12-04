"""Reglas del registro de ensayos que dependen de varios ensayos a la vez (SPEC §6).

Decisión aprobada antes del ensayo 5 (2026-11-29): los ensayos 1-4 midieron su Sharpe
por periodo en velas de 15 minutos y de 1 hora, y el ensayo 5 lo hará en sesiones
diarias. Para que la varianza entre ensayos V[SR] del Deflated Sharpe Ratio sea
coherente, todos los Sharpe se expresan en frecuencia DIARIA:

    SR_diario = SR_anualizado / sqrt(252)

usando la columna `sharpe_annualized` del log (la estrategia que cada ensayo evaluó).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252.0


def daily_equivalent_sharpes(
    log: pd.DataFrame, periods_per_year: float = TRADING_DAYS_PER_YEAR
) -> pd.Series:
    """Sharpe de cada ensayo del log convertido a frecuencia diaria."""
    if "sharpe_annualized" not in log.columns:
        raise ValueError("El log necesita la columna sharpe_annualized")
    annual = pd.to_numeric(log["sharpe_annualized"], errors="coerce")
    return (annual / math.sqrt(periods_per_year)).rename("sharpe_daily")


def sharpe_variance_daily(
    log: pd.DataFrame,
    new_sharpe_annualized: float | None = None,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float:
    """V[SR] (ddof=1) en frecuencia diaria de todos los ensayos, incluido el nuevo.

    Con menos de dos valores finitos devuelve 0.0 (el DSR usa entonces SR0 = 0).
    """
    values = daily_equivalent_sharpes(log, periods_per_year).dropna().tolist()
    if new_sharpe_annualized is not None:
        values.append(new_sharpe_annualized / math.sqrt(periods_per_year))
    finite = [v for v in values if np.isfinite(v)]
    return float(np.var(finite, ddof=1)) if len(finite) >= 2 else 0.0
