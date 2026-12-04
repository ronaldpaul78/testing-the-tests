"""Sesiones de mercado, rollover y día de trading con zona horaria (SPEC §3.7).

Todas las funciones son puntuales: el valor en t depende solo de la marca t.
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

LONDON_TZ = "Europe/London"
NEW_YORK_TZ = "America/New_York"

LONDON_OPEN = time(8, 0)
LONDON_CLOSE = time(17, 0)
NEW_YORK_OPEN = time(8, 0)
NEW_YORK_CLOSE = time(17, 0)
BROKER_DAY_CLOSE_HOUR_NY = 17  # 17:00 America/New_York
ROLLOVER_MINUTES = 60


def _require_utc(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        raise ValueError("Se requiere un índice con zona horaria (UTC)")
    return index.tz_convert("UTC")


def _local_minutes(index: pd.DatetimeIndex, tz: str) -> np.ndarray:
    local = index.tz_convert(tz)
    return np.asarray(local.hour * 60 + local.minute)


def _in_window(minutes: np.ndarray, start: time, end: time) -> np.ndarray:
    lo = start.hour * 60 + start.minute
    hi = end.hour * 60 + end.minute
    return (minutes >= lo) & (minutes < hi)


def broker_trading_day(index: pd.DatetimeIndex) -> pd.Index:
    """Fecha del día de trading: empieza a las 17:00 de Nueva York.

    Una vela a las 17:00 NY o después pertenece al día siguiente.
    """
    utc = _require_utc(index)
    shifted = utc.tz_convert(NEW_YORK_TZ) + pd.Timedelta(hours=24 - BROKER_DAY_CLOSE_HOUR_NY)
    return pd.Index(shifted.date, name="trading_day")


def session_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Indicadores de sesión, rollover y codificación cíclica de hora y día."""
    utc = _require_utc(index)
    london_min = _local_minutes(utc, LONDON_TZ)
    ny_min = _local_minutes(utc, NEW_YORK_TZ)

    london = _in_window(london_min, LONDON_OPEN, LONDON_CLOSE)
    new_york = _in_window(ny_min, NEW_YORK_OPEN, NEW_YORK_CLOSE)
    rollover_start = BROKER_DAY_CLOSE_HOUR_NY * 60
    rollover = (ny_min >= rollover_start) & (ny_min < rollover_start + ROLLOVER_MINUTES)

    hour_frac = np.asarray(utc.hour + utc.minute / 60.0)
    dow = np.asarray(utc.day_of_week, dtype=float)
    return pd.DataFrame(
        {
            "sess_london": london.astype(np.int8),
            "sess_new_york": new_york.astype(np.int8),
            "sess_overlap": (london & new_york).astype(np.int8),
            "rollover": rollover.astype(np.int8),
            "hour_sin": np.sin(2 * np.pi * hour_frac / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour_frac / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        },
        index=index,
    )
