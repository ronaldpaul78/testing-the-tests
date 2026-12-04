"""Descarga de velas desde MetaTrader 5 (sin MT5 real: módulo falso inyectado)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.data.mt5_history import (
    MT5_RATE_DTYPE,
    download_mt5_rates,
    rates_to_ohlc,
    server_time_to_utc,
)


def server_epoch(text: str) -> int:
    """MT5 codifica la hora del servidor como si fuera UTC."""
    return int(pd.Timestamp(text, tz="UTC").timestamp())


def make_rates(rows: list[tuple[str, float, float, float, float, int]]) -> np.ndarray:
    data = [(server_epoch(t), o, h, lo, c, 10, spread, 0) for t, o, h, lo, c, spread in rows]
    return np.array(data, dtype=MT5_RATE_DTYPE)


# --- Zona horaria del servidor ----------------------------------------------------


def test_weekly_open_maps_to_new_york_17h_in_summer_and_winter() -> None:
    # Apertura semanal del servidor (lunes 00:00) = domingo 17:00 Nueva York.
    naive = pd.DatetimeIndex(["2024-07-08 00:00", "2024-01-08 00:00"])
    utc = server_time_to_utc(naive)
    assert list(utc) == [
        pd.Timestamp("2024-07-07 21:00", tz="UTC"),  # verano: UTC-4 en NY
        pd.Timestamp("2024-01-07 22:00", tz="UTC"),  # invierno: UTC-5 en NY
    ]


def test_dst_transition_weeks_have_no_gaps_or_overlaps() -> None:
    # Semana del cambio de hora de marzo de 2024 en EE. UU. (10 de marzo).
    naive = pd.date_range("2024-03-08 20:00", "2024-03-12 04:00", freq="15min")
    naive = naive[naive.day_of_week < 5]  # el servidor no tiene velas en fin de semana
    utc = server_time_to_utc(naive)
    assert utc.is_monotonic_increasing and not utc.has_duplicates
    assert str(utc.tz) == "UTC"


def test_rejects_timezone_aware_input() -> None:
    with pytest.raises(ValueError, match="hora del servidor"):
        server_time_to_utc(pd.DatetimeIndex(["2024-01-08 00:00"], tz="UTC"))


# --- Conversión de velas ----------------------------------------------------------


def test_rates_become_mid_prices_with_real_spread() -> None:
    rates = make_rates([("2024-01-08 10:00", 2000.0, 2001.0, 1999.0, 2000.5, 140)])
    df = rates_to_ohlc(rates, point=0.001, now=pd.Timestamp("2024-02-01", tz="UTC"))
    row = df.iloc[0]
    # MT5 construye las velas con el BID: el punto medio suma medio spread (0.07).
    assert row["spread_close"] == pytest.approx(0.140)
    assert row["open"] == pytest.approx(2000.07)
    assert row["close"] == pytest.approx(2000.57)
    assert row["bid_close"] == pytest.approx(2000.5)
    assert row["ask_close"] == pytest.approx(2000.64)
    assert df.index[0] == pd.Timestamp("2024-01-08 08:00", tz="UTC")


def test_bar_still_forming_is_dropped() -> None:
    rates = make_rates(
        [
            ("2024-01-08 10:00", 2000, 2001, 1999, 2000, 100),
            ("2024-01-08 10:15", 2000, 2001, 1999, 2000, 100),
        ]
    )
    # Ahora = 08:20 UTC: la vela que abrió a las 08:15 UTC (10:15 servidor) no ha cerrado.
    df = rates_to_ohlc(rates, point=0.001, now=pd.Timestamp("2024-01-08 08:20", tz="UTC"))
    assert list(df.index) == [pd.Timestamp("2024-01-08 08:00", tz="UTC")]


def test_empty_rates_raise() -> None:
    with pytest.raises(ValueError, match="velas"):
        rates_to_ohlc(np.array([], dtype=MT5_RATE_DTYPE), point=0.001)


# --- Descarga con un módulo MT5 falso ---------------------------------------------


class FakeMT5:
    TIMEFRAME_M15 = 15
    TIMEFRAME_H1 = 16385
    TIMEFRAME_D1 = 16408

    def __init__(self, rates: np.ndarray, demo: bool = True) -> None:
        self._rates = rates
        self._demo = demo
        self.shutdown_called = False
        self.orders_sent = 0

    ACCOUNT_TRADE_MODE_DEMO = 0

    def initialize(self) -> bool:
        return True

    def last_error(self) -> tuple[int, str]:
        return (1, "Success")

    def account_info(self) -> Any:
        return SimpleNamespace(trade_mode=0 if self._demo else 2, server="Fake-Demo")

    def symbol_select(self, name: str, enable: bool) -> bool:
        return True

    def symbol_info(self, name: str) -> Any:
        return SimpleNamespace(point=0.001, digits=3)

    def copy_rates_range(self, name: str, tf: int, start: datetime, end: datetime) -> np.ndarray:
        return self._rates

    def order_send(self, *args: Any, **kwargs: Any) -> None:  # nunca debe llamarse
        self.orders_sent += 1

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_download_writes_validated_parquet(tmp_path: Path) -> None:
    rates = make_rates(
        [
            (f"2024-01-08 {h:02d}:{m:02d}", 2000, 2001, 1999, 2000.5, 140)
            for h in range(10, 12)
            for m in (0, 15, 30, 45)
        ]
    )
    fake = FakeMT5(rates)
    out = tmp_path / "XAU_USD_15m.parquet"
    df = download_mt5_rates(
        "XAUUSD.sml", "15m", out, mt5_module=fake, now=pd.Timestamp("2024-02-01", tz="UTC")
    )
    assert len(df) == 8
    assert pd.read_parquet(out).shape[0] == 8
    assert fake.shutdown_called
    assert fake.orders_sent == 0


def test_download_refuses_live_account(tmp_path: Path) -> None:
    fake = FakeMT5(make_rates([("2024-01-08 10:00", 1, 1, 1, 1, 1)]), demo=False)
    with pytest.raises(RuntimeError, match="demo"):
        download_mt5_rates("XAUUSD.sml", "15m", tmp_path / "x.parquet", mt5_module=fake)
    assert fake.shutdown_called


# --- Cambio de regla horaria del servidor (abril de 2021) y huecos largos --------


@pytest.mark.parametrize(
    ("server_open", "utc_open"),
    [
        # Época UTC+2 fijo: la apertura del oro (domingo 18:00 NY) es lunes 00:00 del
        # servidor en verano y lunes 01:00 en invierno.
        ("2019-07-08 00:00", "2019-07-07 22:00"),
        ("2019-01-07 01:00", "2019-01-06 23:00"),
        ("2021-04-05 00:00", "2021-04-04 22:00"),  # última semana de la regla antigua
        # Época Nueva York + 7 h: siempre lunes 01:00 del servidor.
        ("2021-04-12 01:00", "2021-04-11 22:00"),  # primera semana de la regla nueva
        ("2024-07-08 01:00", "2024-07-07 22:00"),
        ("2024-01-08 01:00", "2024-01-07 23:00"),
    ],
)
def test_gold_weekly_open_is_sunday_18h_new_york_in_both_eras(
    server_open: str, utc_open: str
) -> None:
    utc = server_time_to_utc(pd.DatetimeIndex([server_open]))[0]
    assert utc == pd.Timestamp(utc_open, tz="UTC")
    ny = utc.tz_convert("America/New_York")
    assert (ny.day_name(), ny.hour) == ("Sunday", 18)


def test_long_data_hole_gets_an_empty_marker_bar() -> None:
    from gold_quant_bot.data.mt5_history import mark_data_holes
    from gold_quant_bot.features.volatility import log_returns

    idx = pd.DatetimeIndex(
        ["2021-04-20 10:00", "2021-04-20 11:00", "2021-05-20 10:00", "2021-05-20 11:00"],
        tz="UTC",
    )
    frame = pd.DataFrame({"close": [1800.0, 1801.0, 1880.0, 1881.0]}, index=idx)
    marked = mark_data_holes(frame, pd.Timedelta(hours=1))
    assert len(marked) == 5
    assert (
        marked.loc[pd.Timestamp("2021-04-20 12:00", tz="UTC"), "close"]
        != marked.loc[pd.Timestamp("2021-04-20 12:00", tz="UTC"), "close"]
    )  # NaN
    ret = log_returns(marked["close"])
    # El salto de 30 días no se convierte en un retorno de una vela.
    assert np.isnan(ret.loc[pd.Timestamp("2021-05-20 10:00", tz="UTC")])


def test_weekend_gaps_are_not_marked() -> None:
    from gold_quant_bot.data.mt5_history import mark_data_holes

    idx = pd.DatetimeIndex(["2024-01-05 21:00", "2024-01-07 23:00"], tz="UTC")
    frame = pd.DataFrame({"close": [2040.0, 2045.0]}, index=idx)
    assert len(mark_data_holes(frame, pd.Timedelta(hours=1))) == 2


# --- Velas diarias (D1) --------------------------------------------------------------


def test_daily_bars_open_at_the_broker_day_start_in_both_eras() -> None:
    from gold_quant_bot.features.sessions import broker_trading_day

    rates = make_rates(
        [
            ("2024-01-08 00:00", 2030, 2040, 2020, 2035, 30),  # NY+7: lunes 00:00 servidor
            ("2019-07-08 00:00", 1400, 1410, 1390, 1405, 30),  # UTC+2 fijo, verano
        ]
    )
    df = rates_to_ohlc(rates, point=0.001, bar="1d", now=pd.Timestamp("2025-01-01", tz="UTC"))
    df = df.dropna()  # las dos velas están a años de distancia: hay un marcador de hueco
    ny = df.index.tz_convert("America/New_York")
    # La vela del lunes empieza el domingo a las 17:00 NY (18:00 EDT en la época antigua,
    # cuando el servidor no seguía el horario de verano).
    assert sorted(ny.strftime("%Y-%m-%d %a %H:%M")) == [
        "2019-07-07 Sun 18:00",
        "2024-01-07 Sun 17:00",
    ]
    assert sorted(str(d) for d in broker_trading_day(df.index)) == ["2019-07-08", "2024-01-08"]


def test_daily_holiday_gaps_are_not_marked_but_long_holes_are() -> None:
    from gold_quant_bot.data.mt5_history import DATA_HOLE_BY_BAR, mark_data_holes

    day = pd.Timedelta(days=1)
    # Jueves -> lunes (Viernes Santo + fin de semana) = 4 días: no es un hueco anómalo.
    idx = pd.DatetimeIndex(["2024-03-27 21:00", "2024-03-31 21:00"], tz="UTC")
    frame = pd.DataFrame({"close": [2190.0, 2230.0]}, index=idx)
    assert len(mark_data_holes(frame, day, DATA_HOLE_BY_BAR["1d"])) == 2
    # 30 días sin datos: sí se marca.
    idx2 = pd.DatetimeIndex(["2021-04-19 21:00", "2021-05-19 21:00"], tz="UTC")
    marked = mark_data_holes(
        pd.DataFrame({"close": [1770.0, 1870.0]}, index=idx2), day, DATA_HOLE_BY_BAR["1d"]
    )
    assert len(marked) == 3 and marked["close"].isna().sum() == 1


def test_daily_bar_still_forming_is_dropped() -> None:
    rates = make_rates([("2024-01-08 00:00", 2030, 2040, 2020, 2035, 30)])
    # La vela del lunes 8 (abre el domingo 7 a las 22:00 UTC) cierra el lunes 8 a las 22:00.
    with pytest.raises(ValueError, match="cerradas"):
        rates_to_ohlc(rates, point=0.001, bar="1d", now=pd.Timestamp("2024-01-08 21:00", tz="UTC"))
