"""Muestreo de eventos con el filtro CUSUM simétrico (López de Prado), causal.

En lugar de evaluar cada vela, se genera un evento cuando el retorno acumulado
desde el último evento supera un umbral. El umbral en t solo usa información
hasta t (p. ej. un múltiplo de la volatilidad móvil).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cusum_flags(returns: pd.Series, threshold: pd.Series) -> pd.Series:
    """Serie booleana: True en las velas donde el CUSUM dispara un evento.

    S⁺_t = max(0, S⁺_{t-1} + r_t) y S⁻_t = min(0, S⁻_{t-1} + r_t). Si S⁺_t ≥ h_t o
    S⁻_t ≤ −h_t hay evento y ese acumulador se reinicia. Las velas con retorno o
    umbral ausente no modifican los acumuladores.
    """
    if not returns.index.equals(threshold.index):
        raise ValueError("returns y threshold deben compartir índice")
    r = returns.to_numpy(dtype=float)
    h = threshold.to_numpy(dtype=float)
    flags = np.zeros(r.size, dtype=bool)
    s_pos = 0.0
    s_neg = 0.0
    for t in range(r.size):
        if not (np.isfinite(r[t]) and np.isfinite(h[t]) and h[t] > 0):
            continue
        s_pos = max(0.0, s_pos + r[t])
        s_neg = min(0.0, s_neg + r[t])
        if s_pos >= h[t]:
            flags[t] = True
            s_pos = 0.0
        if s_neg <= -h[t]:
            flags[t] = True
            s_neg = 0.0
    return pd.Series(flags, index=returns.index, name="cusum_event")


def cusum_events(returns: pd.Series, threshold: pd.Series) -> pd.DatetimeIndex:
    """Marcas temporales de los eventos CUSUM."""
    flags = cusum_flags(returns, threshold)
    return pd.DatetimeIndex(returns.index[flags.to_numpy()])
