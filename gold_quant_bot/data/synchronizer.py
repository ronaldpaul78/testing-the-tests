"""Alineación temporal estricta en UTC (SPEC §3.1) y DXY sintético (SPEC §2).

Convención: cada vela se etiqueta con su hora de apertura y su valor (close) solo
se conoce al cierre. Las series auxiliares usan la misma convención, así que en la
fila t sólo hay información disponible al cierre de la vela t.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

# Pesos oficiales del índice ICE US Dollar Index.
DXY_CONSTANT = 50.14348112
DXY_WEIGHTS: dict[str, float] = {
    "EURUSD": -0.576,
    "USDJPY": 0.136,
    "GBPUSD": -0.119,
    "USDCAD": 0.091,
    "USDSEK": 0.042,
    "USDCHF": 0.036,
}

MAX_FFILL_LIMIT = 2


def ensure_utc_index(obj: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Devuelve una copia con índice UTC ordenado y sin duplicados.

    Un índice sin zona horaria se rechaza: adivinar la zona es una fuente clásica
    de desfases de una o varias horas.
    """
    if not isinstance(obj.index, pd.DatetimeIndex):
        raise TypeError("El índice debe ser un DatetimeIndex")
    if obj.index.tz is None:
        raise ValueError("Índice sin zona horaria: conviértelo explícitamente a UTC")
    out = obj.copy()
    out.index = out.index.tz_convert("UTC")
    if out.index.has_duplicates:
        raise ValueError("Índice con marcas de tiempo duplicadas")
    return out.sort_index()


def align_auxiliary(
    base_index: pd.DatetimeIndex,
    aux: pd.DataFrame | pd.Series,
    bar: pd.Timedelta,
    limit: int = MAX_FFILL_LIMIT,
) -> pd.DataFrame | pd.Series:
    """Alinea una serie auxiliar a la rejilla de velas del activo principal.

    Para cada vela base t se toma el último valor auxiliar con marca <= t (nunca
    posterior), siempre que no tenga más de `limit` velas de antigüedad. Es el
    equivalente a `ffill(limit=limit)` sin perder los datos auxiliares que caen
    en horas en que el activo principal no cotiza.
    """
    if not 0 <= limit <= MAX_FFILL_LIMIT:
        raise ValueError(f"limit debe estar entre 0 y {MAX_FFILL_LIMIT}")
    if base_index.tz is None:
        raise ValueError("El índice base debe estar en UTC")
    if bar <= pd.Timedelta(0):
        raise ValueError("bar debe ser positivo")
    aux_utc = ensure_utc_index(aux)
    is_series = isinstance(aux_utc, pd.Series)
    aux_frame = aux_utc.to_frame() if is_series else aux_utc
    left = pd.DataFrame(index=base_index.tz_convert("UTC").sort_values())
    merged = pd.merge_asof(
        left,
        aux_frame,
        left_index=True,
        right_index=True,
        direction="backward",
        tolerance=bar * limit if limit > 0 else pd.Timedelta(0),
        allow_exact_matches=True,
    )
    return merged.iloc[:, 0] if is_series else merged


def synthetic_dxy(pairs: Mapping[str, pd.Series]) -> pd.Series:
    """DXY con la fórmula oficial de ICE a partir de los seis pares.

    Requiere las seis series en la misma rejilla UTC. Si falta algún par en una
    vela, el resultado en esa vela es NaN (no se inventa).
    """
    missing = set(DXY_WEIGHTS) - set(pairs)
    if missing:
        raise KeyError(f"Faltan pares para el DXY: {sorted(missing)}")
    frame = pd.DataFrame({name: ensure_utc_index(pairs[name]) for name in DXY_WEIGHTS})
    if (frame <= 0).any().any():
        raise ValueError("Los precios deben ser positivos")
    log_dxy = np.log(DXY_CONSTANT) + sum(
        weight * np.log(frame[name]) for name, weight in DXY_WEIGHTS.items()
    )
    return pd.Series(np.exp(log_dxy), index=frame.index, name="DXY")
