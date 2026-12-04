"""Índice de retorno total construido hacia delante (agnóstico al activo).

r_t = (C_t + D_t) / C_prev − 1, donde C es el cierre (ajustado solo por splits), D_t la
distribución por unidad cuya fecha ex es t (0 si no hay) y C_prev el último cierre válido.
Se construye de izquierda a derecha: truncar los datos nunca cambia el pasado (a diferencia
de una serie ajustada hacia atrás, que se reescala con cada dividendo nuevo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def total_return_index(close: pd.Series, distributions: pd.Series | None = None) -> pd.Series:
    """Índice (empieza en 1.0 en el primer cierre válido); NaN donde no hay cierre."""
    if distributions is not None and not distributions.index.equals(close.index):
        raise ValueError("Las distribuciones deben tener el mismo índice que los cierres")
    c = close.to_numpy(dtype=float)
    d = (
        np.zeros_like(c)
        if distributions is None
        else np.nan_to_num(distributions.to_numpy(dtype=float), nan=0.0)
    )
    out = np.full(c.size, np.nan)
    level = np.nan
    prev = np.nan
    for t in range(c.size):
        if not np.isfinite(c[t]):
            continue
        if not np.isfinite(prev):
            level = 1.0
        else:
            level *= (c[t] + d[t]) / prev
        out[t] = level
        prev = c[t]
    return pd.Series(out, index=close.index, name="tr")
