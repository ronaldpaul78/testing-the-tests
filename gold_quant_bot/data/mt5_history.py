"""Descarga de velas históricas desde MetaTrader 5 (solo lectura).

Particularidades de MT5 que este módulo corrige:
- La columna `time` viene en la HORA DEL SERVIDOR codificada como si fuera UTC, y el
  servidor de OANDA Global Markets cambió de regla (medido con la apertura semanal
  del oro, que es el domingo a las 18:00 de Nueva York):
    * desde la semana del 2021-04-11: Nueva York + 7 h (UTC+2 en invierno, UTC+3
      con el horario de verano de EE. UU.);
    * de 2013 a la semana del 2021-04-04: UTC+2 fijo, sin horario de verano;
    * antes de 2013 la hora es irregular: esos datos no se descargan.
- Huecos largos de datos (p. ej. abril-mayo de 2021): se inserta una vela vacía tras
  el último dato para que retornos, ATR y CUSUM no conecten precios separados por
  semanas como si fueran velas consecutivas.
- Las velas se construyen con el precio BID. Se convierten a punto medio sumando
  medio spread, y se guardan `bid_close`, `ask_close` y `spread_close` (en precio).
- La última vela puede estar aún formándose: se descarta si no ha cerrado.

Este módulo nunca envía órdenes y se niega a usar una cuenta que no sea demo.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gold_quant_bot.data.fetcher import validate_ohlcv
from gold_quant_bot.data.oanda_history import write_parquet_atomic

SERVER_OFFSET_FROM_NEW_YORK = pd.Timedelta(hours=7)
NEW_YORK_TZ = "America/New_York"
# Sábado entre la última semana con UTC+2 fijo y la primera con Nueva York + 7 h.
SERVER_RULE_SWITCH = pd.Timestamp("2021-04-10 00:00")
LEGACY_SERVER_OFFSET_FROM_UTC = pd.Timedelta(hours=2)
DEFAULT_START = datetime(2013, 1, 1, tzinfo=UTC)
# Hueco "anómalo" según la temporalidad: más que un fin de semana con festivo (intradía);
# en velas diarias, un festivo junto al fin de semana separa 4 días: el umbral es mayor.
DATA_HOLE = pd.Timedelta(days=3, hours=12)
DATA_HOLE_BY_BAR = {"15m": DATA_HOLE, "1h": DATA_HOLE, "1d": pd.Timedelta(days=6)}
BAR_LENGTH = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "1d": pd.Timedelta(days=1),
}
MT5_TIMEFRAME_NAME = {"15m": "TIMEFRAME_M15", "1h": "TIMEFRAME_H1", "1d": "TIMEFRAME_D1"}

MT5_RATE_DTYPE = np.dtype(
    [
        ("time", "<i8"),
        ("open", "<f8"),
        ("high", "<f8"),
        ("low", "<f8"),
        ("close", "<f8"),
        ("tick_volume", "<u8"),
        ("spread", "<i4"),
        ("real_volume", "<u8"),
    ]
)


def server_time_to_utc(naive: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convierte la hora del servidor (sin zona) a UTC según la regla de cada época.

    Antes de `SERVER_RULE_SWITCH`: UTC+2 fijo. Después: Nueva York + 7 h. Las horas
    inexistentes o ambiguas por el cambio de horario caen en domingo por la mañana del
    servidor, con el mercado cerrado: si aparecieran, se lanza error en vez de adivinar.
    """
    if naive.tz is not None:
        raise ValueError("Se espera la hora del servidor sin zona horaria")
    legacy = np.asarray(naive < SERVER_RULE_SWITCH)
    utc_ns = np.empty(len(naive), dtype="int64")
    if legacy.any():
        old = (naive[legacy] - LEGACY_SERVER_OFFSET_FROM_UTC).tz_localize("UTC")
        utc_ns[legacy] = old.as_unit("ns").asi8
    if (~legacy).any():
        new_york = (naive[~legacy] - SERVER_OFFSET_FROM_NEW_YORK).tz_localize(
            NEW_YORK_TZ, ambiguous="raise", nonexistent="raise"
        )
        utc_ns[~legacy] = new_york.tz_convert("UTC").as_unit("ns").asi8
    return pd.DatetimeIndex(utc_ns.view("datetime64[ns]")).tz_localize("UTC")


def mark_data_holes(
    frame: pd.DataFrame, bar: pd.Timedelta, max_gap: pd.Timedelta = DATA_HOLE
) -> pd.DataFrame:
    """Inserta una vela vacía (NaN) justo después de cada hueco mayor que `max_gap`."""
    gaps = frame.index.to_series().diff()
    starts = frame.index[np.flatnonzero((gaps > max_gap).to_numpy()) - 1]
    if len(starts) == 0:
        return frame
    markers = pd.DataFrame(np.nan, index=starts + bar, columns=frame.columns)
    return pd.concat([frame, markers]).sort_index()


def rates_to_ohlc(
    rates: np.ndarray,
    *,
    point: float,
    bar: str = "15m",
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convierte el array de `copy_rates_*` en velas UTC de punto medio, validadas."""
    if rates is None or len(rates) == 0:
        raise ValueError("MT5 no devolvió velas")
    if point <= 0:
        raise ValueError("point debe ser positivo")
    now_utc = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC")
    index = server_time_to_utc(pd.DatetimeIndex(pd.to_datetime(rates["time"], unit="s")))
    spread = rates["spread"].astype(float) * point
    half = spread / 2.0
    frame = pd.DataFrame(
        {
            "open": rates["open"] + half,
            "high": rates["high"] + half,
            "low": rates["low"] + half,
            "close": rates["close"] + half,
            "volume": rates["tick_volume"].astype(float),
            "bid_close": rates["close"].astype(float),
            "ask_close": rates["close"] + spread,
            "spread_close": spread,
        },
        index=index,
    )
    closed = frame.index + BAR_LENGTH[bar] <= now_utc
    frame = frame.loc[closed]
    if frame.empty:
        raise ValueError("No hay velas cerradas")
    validated = validate_ohlcv(frame, as_of=now_utc)
    marked = mark_data_holes(validated, BAR_LENGTH[bar], DATA_HOLE_BY_BAR[bar])
    return validate_ohlcv(marked, as_of=now_utc)


def download_mt5_rates(
    symbol: str,
    bar: str,
    out_path: Path,
    *,
    start: datetime = DEFAULT_START,
    mt5_module: Any | None = None,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Descarga todo el historial disponible de `symbol` y lo guarda en Parquet."""
    if bar not in BAR_LENGTH:
        raise ValueError(f"bar debe ser uno de {sorted(BAR_LENGTH)}")
    if mt5_module is None:
        import MetaTrader5 as mt5_module  # solo Windows; import diferido
    mt5 = mt5_module
    if not mt5.initialize():
        raise RuntimeError(f"No se pudo conectar con MetaTrader 5: {mt5.last_error()}")
    try:
        account = mt5.account_info()
        if account is None or account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("Por seguridad, la descarga solo se permite con una cuenta demo")
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Símbolo no disponible en MT5: {symbol}")
        info = mt5.symbol_info(symbol)
        timeframe = getattr(mt5, MT5_TIMEFRAME_NAME[bar])
        end = datetime.now(UTC) + pd.Timedelta(days=1)
        rates = mt5.copy_rates_range(symbol, timeframe, start, end)
        if rates is None:
            raise RuntimeError(f"copy_rates_range falló: {mt5.last_error()}")
        now_utc = now or pd.Timestamp.now(tz="UTC")
        frame = rates_to_ohlc(rates, point=float(info.point), bar=bar, now=now_utc)
        write_parquet_atomic(frame, Path(out_path), as_of=now_utc)
        return frame
    finally:
        mt5.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gold_quant_bot.data.mt5_history")
    parser.add_argument("--symbol", required=True, help="Símbolo tal como aparece en MT5")
    parser.add_argument("--bar", choices=sorted(BAR_LENGTH), default="15m")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--start",
        default=DEFAULT_START.date().isoformat(),
        help="Fecha inicial (UTC). Antes de 2013 la hora del servidor es irregular.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    frame = download_mt5_rates(args.symbol, args.bar, args.out, start=start)
    print(
        f"{args.symbol}: {len(frame)} velas {frame.index.min()} -> {frame.index.max()}",
        f"en {args.out}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
