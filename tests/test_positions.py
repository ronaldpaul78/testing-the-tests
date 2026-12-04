"""Backtest de serie de posiciones (prerrequisito del ensayo 5, velas diarias).

Velas construidas a mano y resultados calculados a mano en cada prueba.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.backtest.engine import CostModel
from gold_quant_bot.backtest.positions import run_position_backtest

NO_COSTS = CostModel(spread=0.0, slippage=0.0, rollover_spread_mult=1.0)


def daily(rows: list[tuple[float, float]], start_ny_sunday: str = "2024-01-07") -> pd.DataFrame:
    """Velas diarias (open, close) que abren a las 17:00 NY, de domingo a jueves."""
    opens = pd.date_range(
        start_ny_sunday + " 17:00", periods=len(rows) * 2 + 7, freq="D", tz="America/New_York"
    )
    opens = opens[opens.day_of_week.isin([6, 0, 1, 2, 3])][: len(rows)]
    o = np.array([r[0] for r in rows], dtype=float)
    c = np.array([r[1] for r in rows], dtype=float)
    return pd.DataFrame(
        {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c},
        index=opens.tz_convert("UTC"),
    )


def target_from(df: pd.DataFrame, values: list[float]) -> pd.Series:
    return pd.Series(values, index=df.index, dtype=float)


def test_buy_and_hold_without_costs() -> None:
    df = daily([(100, 100), (100, 110), (110, 121), (121, 121), (121, 133.1)])
    res = run_position_backtest(df, target_from(df, [1, 1, 1, 1, 1]), NO_COSTS)
    # Compra al open de la vela 1 (100): 0.01 onzas por unidad de capital.
    assert res.equity.iloc[-1] == pytest.approx(1.331)
    assert res.bar_returns.iloc[0] == 0.0
    assert res.bar_returns.sum() == pytest.approx(np.log(1.331), abs=1e-15)
    assert len(res.trades) == 1


def test_gap_before_execution_belongs_to_previous_position() -> None:
    # La señal larga se decide al cierre de la vela 0; la vela 1 abre +10 %: ese salto
    # no se gana, porque la compra ocurre precisamente a ese open.
    df = daily([(100, 100), (110, 110), (110, 110)])
    res = run_position_backtest(df, target_from(df, [1, 1, 1]), NO_COSTS)
    assert res.equity.iloc[-1] == pytest.approx(1.0)
    assert res.trades.iloc[0]["price"] == pytest.approx(110.0)


def test_costs_are_paid_only_when_the_position_changes() -> None:
    costs = CostModel(spread_bps=2.0, slippage_bps=1.0, rollover_spread_mult=1.0)
    df = daily([(100, 100)] * 8)
    res = run_position_backtest(
        df, target_from(df, [1, 1, 1, 1, 1, -1, -1, -1]), costs, execute_at_reopen=False
    )
    # Costo por onza = medio spread 0.01 + slippage 0.01 = 0.02.
    entry_cost = 0.01 * 0.02
    flip_units = 0.01 + (1 - entry_cost) / 100
    assert len(res.trades) == 2
    assert res.equity.iloc[-1] == pytest.approx(1 - entry_cost - flip_units * 0.02)
    assert (res.cost_trading > 0).sum() == 2


def test_every_execution_pays_the_reopen_multiplier() -> None:
    costs = CostModel(spread_bps=2.0, slippage_bps=0.0, rollover_spread_mult=2.0)
    df = daily([(100, 100)] * 3)
    at_reopen = run_position_backtest(df, target_from(df, [1, 1, 1]), costs)
    # Sin "ejecución en la reapertura", el multiplicador solo se aplica si la vela de
    # ejecución cae en la ventana de rollover; aquí las velas son a las 10:00 UTC.
    intraday = df.set_axis(pd.date_range("2024-01-09 10:00", periods=3, freq="h", tz="UTC"))
    plain = run_position_backtest(
        intraday, target_from(intraday, [1, 1, 1]), costs, execute_at_reopen=False
    )
    assert at_reopen.cost_trading.sum() == pytest.approx(0.01 * 0.02)  # medio spread x2
    assert plain.cost_trading.sum() == pytest.approx(0.01 * 0.01)


def test_overnight_swap_with_triple_wednesday_long_and_short() -> None:
    costs = CostModel(
        spread=0.0,
        slippage=0.0,
        rollover_spread_mult=1.0,
        swap_long_annual=-0.0592,
        swap_short_annual=0.0367,
    )
    df = daily([(100, 100)] * 5)  # lunes..viernes de trading
    long = run_position_backtest(df, target_from(df, [1] * 5), costs)
    short = run_position_backtest(df, target_from(df, [-1] * 5), costs)
    # Entra el martes; atraviesa martes (x1), miércoles (x3) y jueves (x1) = 5 noches
    # sobre un nocional de 1.0.
    assert long.equity.iloc[-1] == pytest.approx(1 - 0.0592 * 5 / 360)
    assert short.equity.iloc[-1] == pytest.approx(1 + 0.0367 * 5 / 360)
    assert long.cost_swap.sum() == pytest.approx(-0.0592 * 5 / 360)


def test_weekend_counts_one_night() -> None:
    costs = CostModel(spread=0.0, slippage=0.0, rollover_spread_mult=1.0, swap_long_annual=-0.36)
    df = daily([(100, 100)] * 7)  # lunes..viernes, lunes, martes
    tgt = target_from(df, [0, 0, 0, 1, 1, 1, 0])  # entra el viernes, sale el martes
    res = run_position_backtest(df, tgt, costs)
    # Mantiene: viernes -> lunes (1 noche) y lunes -> martes (1 noche).
    assert res.cost_swap.sum() == pytest.approx(-0.36 * 2 / 360)


def test_flat_target_has_no_returns_and_no_trades() -> None:
    df = daily([(100, 100), (100, 105), (105, 95)])
    res = run_position_backtest(df, target_from(df, [0, 0, 0]), NO_COSTS)
    assert (res.bar_returns == 0).all() and res.trades.empty


def test_missing_bar_is_skipped_without_inventing_prices() -> None:
    df = daily([(100, 100), (100, 100), (100, 100), (110, 110), (110, 110)])
    df.iloc[2] = np.nan
    res = run_position_backtest(df, target_from(df, [1, 1, 1, 1, 1]), NO_COSTS)
    assert res.bar_returns.iloc[2] == 0.0
    assert res.equity.iloc[-1] == pytest.approx(1.1)


def test_weight_and_units_reporting() -> None:
    df = daily([(100, 100), (100, 120), (120, 120)])
    res = run_position_backtest(df, target_from(df, [0.5, 0.5, 0.5]), NO_COSTS)
    # 0.5 de capital en 0.005 onzas; al subir a 120, equity 1.1 y peso 0.6/1.1.
    assert res.units.iloc[1] == pytest.approx(0.005)
    assert res.weight.iloc[1] == pytest.approx(0.6 / 1.1)


def test_truncation_gives_identical_past_results() -> None:
    rng = np.random.default_rng(3)
    n = 320
    close = 1500 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.concatenate([[1500.0], close[:-1] * np.exp(rng.normal(0, 0.002, n - 1))])
    idx = pd.date_range("2018-01-01 22:00", periods=n, freq="B", tz="UTC")
    df = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
        },
        index=idx,
    )
    monthly = rng.choice([-1.0, 0.0, 1.0], n // 21 + 1)
    tgt = pd.Series(np.repeat(monthly, 21)[:n], index=idx)
    costs = CostModel(
        spread_bps=2.0,
        slippage_bps=1.0,
        rollover_spread_mult=2.0,
        swap_long_annual=-0.0592,
        swap_short_annual=0.0367,
    )
    full = run_position_backtest(df, tgt, costs)
    for cut in (40, 151, 319):
        part = run_position_backtest(df.iloc[:cut], tgt.iloc[:cut], costs)
        pd.testing.assert_series_equal(
            part.bar_returns, full.bar_returns.iloc[:cut], check_exact=True
        )
    assert full.bar_returns.sum() == pytest.approx(np.log(full.equity.iloc[-1]), abs=1e-12)


def test_input_validation() -> None:
    df = daily([(100, 100)] * 3)
    with pytest.raises(ValueError, match="índice"):
        run_position_backtest(df, pd.Series([1.0], index=df.index[:1]), NO_COSTS)
    with pytest.raises(ValueError, match="máxima"):
        run_position_backtest(df, target_from(df, [2, 2, 2]), NO_COSTS)
    ok = run_position_backtest(df, target_from(df, [2, 2, 2]), NO_COSTS, max_abs_position=2.0)
    assert ok.trades.iloc[0]["target_to"] == 2.0


def test_nan_target_keeps_the_previous_decision() -> None:
    df = daily([(100, 100), (100, 110), (110, 121), (121, 121)])
    res = run_position_backtest(df, target_from(df, [1, np.nan, np.nan, 0]), NO_COSTS)
    assert len(res.trades) == 1  # la decisión 0 de la última vela no llega a ejecutarse
    assert res.equity.iloc[-1] == pytest.approx(1.21)


def test_reopen_multiplier_also_applies_to_legacy_summer_daily_bars() -> None:
    """En los veranos de 2014-2020 la vela D1 de MT5 abre a las 18:00 EDT (22:00 UTC),
    fuera de la hora de rollover: la ejecución en la reapertura debe pagar igual el x2."""
    costs = CostModel(spread_bps=2.0, slippage_bps=0.0, rollover_spread_mult=2.0)
    idx = pd.DatetimeIndex(["2019-07-08 22:00", "2019-07-09 22:00", "2019-07-10 22:00"], tz="UTC")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=idx)
    res = run_position_backtest(df, pd.Series(1.0, index=idx), costs)
    assert res.cost_trading.sum() == pytest.approx(0.01 * 0.02)
