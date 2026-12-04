"""Motor de backtest: ejecución sin look-ahead y costos reales (SPEC §3.6 y §3.8).

Velas construidas a mano, con resultados calculados a mano en cada prueba.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.backtest.engine import (
    CostModel,
    run_backtest,
    signals_from_predictions,
)
from gold_quant_bot.models.labeling import BarrierConfig

# Spread 0.4 (medio spread 0.2) y slippage 0.1, sin comisión, salvo que se diga otra cosa.
COSTS = CostModel(spread=0.4, rollover_spread_mult=4.0, slippage=0.1, commission_rate=0.0)
WED = "2024-03-06 10:00"  # miércoles, lejos del rollover


def bars(rows: list[tuple[float, float, float, float]], start: str = WED) -> pd.DataFrame:
    index = pd.date_range(start, periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)


def flat(n: int, price: float = 100.0) -> list[tuple[float, float, float, float]]:
    return [(price, price, price, price)] * n


def signal(
    df: pd.DataFrame, pos: int, side: int = 1, tp: float = 5.0, sl: float = 5.0
) -> pd.DataFrame:
    return pd.DataFrame({"side": [side], "tp_dist": [tp], "sl_dist": [sl]}, index=[df.index[pos]])


def test_executes_at_next_open_not_signal_close() -> None:
    df = bars([(100, 100, 100, 100), (110, 110.5, 109.5, 110), *flat(4, 110)])
    res = run_backtest(df, signal(df, 0), COSTS, max_holding=3)
    trade = res.trades.iloc[0]
    assert trade["t_entry"] == df.index[1]
    assert trade["entry_price"] == pytest.approx(110 + 0.2 + 0.1)
    assert trade["exit_reason"] == "vertical"
    assert trade["t_exit"] == df.index[3]
    assert trade["exit_price"] == pytest.approx(110 - 0.2 - 0.1)
    assert trade["net_ret"] == pytest.approx(np.log(109.7 / 110.3))


def test_take_profit_fills_at_limit_price() -> None:
    df = bars([*flat(2), (100, 102, 100, 101), *flat(3)])
    res = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), COSTS, max_holding=5)
    trade = res.trades.iloc[0]
    assert trade["exit_reason"] == "take_profit"
    assert trade["exit_price"] == pytest.approx(101.3)  # entrada 100.3 + 1
    assert trade["t_exit"] == df.index[2]


def test_same_bar_touching_both_is_a_stop() -> None:
    df = bars([(100, 100, 100, 100), (100, 102, 98, 100), *flat(3)])
    trade = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), COSTS, max_holding=3).trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(99.3 - 0.1)


def test_gap_through_stop_fills_at_open() -> None:
    df = bars([*flat(2), (95, 95, 94, 94.5), *flat(3, 94.5)])
    trade = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), COSTS, max_holding=4).trades.iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(95 - 0.2 - 0.1)


def test_short_pays_spread_on_both_sides() -> None:
    df = bars([*flat(2), (100, 100, 97, 98), *flat(3, 98)])
    trade = run_backtest(
        df, signal(df, 0, side=-1, tp=2.0, sl=2.0), COSTS, max_holding=4
    ).trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(100 - 0.2 - 0.1)  # vende al bid
    assert trade["exit_reason"] == "take_profit"
    assert trade["exit_price"] == pytest.approx(97.7)  # 99.7 - 2, recompra límite
    assert trade["net_ret"] == pytest.approx(-np.log(97.7 / 99.7))


def test_rollover_widens_spread_following_new_york_dst() -> None:
    # 20:45 UTC en julio: la vela de entrada (21:00 UTC = 17:00 NY) está en rollover.
    df = bars(flat(6), start="2024-07-10 20:45")
    trade = run_backtest(df, signal(df, 0), COSTS, max_holding=2).trades.iloc[0]
    assert trade["entry_price"] == pytest.approx(100 + 0.8 + 0.1)
    # En enero, 21:00 UTC son las 16:00 NY: sin rollover.
    df_w = bars(flat(6), start="2024-01-10 20:45")
    trade_w = run_backtest(df_w, signal(df_w, 0), COSTS, max_holding=2).trades.iloc[0]
    assert trade_w["entry_price"] == pytest.approx(100 + 0.2 + 0.1)


def test_uses_real_spread_from_data_when_available() -> None:
    df = bars(flat(6)).assign(spread_close=[0.6, 1.0, 0.4, 0.4, 0.4, 0.4])
    trade = run_backtest(df, signal(df, 0), COSTS, max_holding=2).trades.iloc[0]
    # La entrada al open de la vela 1 usa el último spread conocido: el cierre de la vela 0.
    assert trade["entry_price"] == pytest.approx(100 + 0.3 + 0.1)


def test_commission_is_charged_on_both_sides() -> None:
    costs = CostModel(spread=0.4, slippage=0.1, commission_rate=0.0001)
    df = bars(flat(6))
    trade = run_backtest(df, signal(df, 0), costs, max_holding=2).trades.iloc[0]
    assert trade["net_ret"] == pytest.approx(trade["gross_ret"] - 0.0002)


def test_no_overlapping_positions_and_reentry_after_exit() -> None:
    df = bars(flat(12))
    sig = pd.concat([signal(df, 0), signal(df, 1), signal(df, 3), signal(df, 4)])
    trades = run_backtest(df, sig, COSTS, max_holding=3).trades
    # Señal 0 -> posición de la vela 1 a la 3. La 1 se ignora; la de la vela 3 (decidida al
    # cierre de la salida) es válida y ocupa 4..6, así que la de la vela 4 se ignora.
    assert list(trades.index) == [df.index[0], df.index[3]]


def test_bar_returns_add_up_to_trade_returns() -> None:
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 400)))
    open_ = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.normal(0, 0.15, 400))
    df = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + wiggle,
            "low": np.minimum(open_, close) - wiggle,
            "close": close,
        },
        index=pd.date_range(WED, periods=400, freq="15min", tz="UTC"),
    )
    sig = pd.DataFrame(
        {"side": rng.choice([-1, 1], 60), "tp_dist": 0.6, "sl_dist": 0.4},
        index=df.index[5:365:6],
    )
    res = run_backtest(df, sig, CostModel(commission_rate=0.00005), max_holding=8)
    assert len(res.trades) > 20
    assert res.bar_returns.sum() == pytest.approx(res.trades["net_ret"].sum(), abs=1e-12)
    assert res.equity.iloc[-1] == pytest.approx(np.exp(res.trades["net_ret"].sum()))
    assert res.bar_returns.index.equals(df.index)


def test_truncation_does_not_change_closed_trades() -> None:
    rng = np.random.default_rng(8)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 500)))
    open_ = np.concatenate([[100.0], close[:-1]])
    df = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + 0.1,
            "low": np.minimum(open_, close) - 0.1,
            "close": close,
        },
        index=pd.date_range(WED, periods=500, freq="15min", tz="UTC"),
    )
    sig = pd.DataFrame(
        {"side": rng.choice([-1, 1], 80), "tp_dist": 0.5, "sl_dist": 0.5},
        index=df.index[2:482:6],
    )
    full = run_backtest(df, sig, COSTS, max_holding=10).trades
    for cut in (100, 257, 400):
        part = run_backtest(df.iloc[:cut], sig.loc[: df.index[cut - 1]], COSTS, max_holding=10)
        closed = part.trades[part.trades["exit_reason"] != "end_of_data"]
        pd.testing.assert_frame_equal(closed, full.loc[closed.index])


def test_open_position_is_closed_at_end_of_data_and_last_bar_signal_ignored() -> None:
    df = bars(flat(4))
    sig = pd.concat([signal(df, 1), signal(df, 3)])
    trades = run_backtest(df, sig, COSTS, max_holding=10).trades
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "end_of_data"
    assert trades.iloc[0]["t_exit"] == df.index[3]


def test_missing_bars_are_skipped_without_inventing_prices() -> None:
    df = bars(flat(8))
    df.iloc[2] = np.nan
    res = run_backtest(df, signal(df, 0), COSTS, max_holding=4)
    assert res.bar_returns.notna().all()
    assert res.trades.iloc[0]["t_exit"] == df.index[4]


def test_signal_expires_if_no_quotes_before_vertical_barrier() -> None:
    df = bars(flat(8))
    df.iloc[1:3] = np.nan
    res = run_backtest(df, signal(df, 0), COSTS, max_holding=2)
    assert res.trades.empty
    assert (res.bar_returns == 0).all()


def test_signals_from_predictions() -> None:
    df = bars(flat(5))
    atr = pd.Series(2.0, index=df.index)
    pred = pd.DataFrame({"take": [True, False, True]}, index=df.index[:3])
    side = pd.Series([1, 1, -1], index=df.index[:3])
    sig = signals_from_predictions(
        pred, side, atr, BarrierConfig(take_profit_atr=2.0, stop_loss_atr=1.0)
    )
    assert list(sig.index) == [df.index[0], df.index[2]]
    assert sig["tp_dist"].tolist() == [4.0, 4.0]
    assert sig["sl_dist"].tolist() == [2.0, 2.0]
    assert sig["side"].tolist() == [1, -1]


def test_input_validation() -> None:
    df = bars(flat(5))
    with pytest.raises(ValueError, match="velas"):
        run_backtest(df, signal(bars(flat(5), start="2025-01-01"), 0), COSTS, max_holding=2)
    with pytest.raises(ValueError, match="side"):
        run_backtest(df, signal(df, 0, side=0), COSTS, max_holding=2)
    with pytest.raises(ValueError):
        run_backtest(df, signal(df, 0, tp=-1.0), COSTS, max_holding=2)
    with pytest.raises(ValueError):
        CostModel(spread=-0.1)


# --- Costos proporcionales y swaps (preparación del ensayo 5, velas diarias) -------


def daily_bars(start_ny_sunday: str, n_days: int, price: float = 100.0) -> pd.DataFrame:
    """Velas diarias que abren a las 17:00 de Nueva York (como las D1 de MT5 en UTC)."""
    opens = pd.date_range(
        start_ny_sunday + " 17:00", periods=n_days * 2, freq="D", tz="America/New_York"
    )
    opens = opens[opens.day_of_week.isin([6, 0, 1, 2, 3])][:n_days]  # domingo-jueves
    index = opens.tz_convert("UTC")
    return pd.DataFrame({"open": price, "high": price, "low": price, "close": price}, index=index)


SWAP = CostModel(
    spread=0.0,
    slippage=0.0,
    rollover_spread_mult=1.0,
    swap_long_annual=-0.036,
    swap_short_annual=0.018,
)


def test_spread_and_slippage_in_bps_scale_with_price() -> None:
    costs = CostModel(spread_bps=2.0, slippage_bps=1.0, rollover_spread_mult=1.0)
    for price in (1000.0, 4000.0):
        df = bars(flat(6, price))
        trade = run_backtest(df, signal(df, 0, tp=50, sl=50), costs, max_holding=2).trades.iloc[0]
        assert trade["entry_price"] == pytest.approx(price + price * 1e-4 + price * 1e-4)


def test_daily_swap_with_triple_wednesday() -> None:
    # Lunes..viernes de trading (la vela del lunes abre el domingo 17:00 NY).
    df = daily_bars("2024-01-07", 5)
    sig = signal(df, 0, tp=50.0, sl=50.0)  # decide el lunes, entra al open del martes
    res = run_backtest(df, sig, SWAP, max_holding=4)
    trade = res.trades.iloc[0]
    # Rollovers atravesados: martes (x1), miércoles (x3), jueves (x1) = 5 noches.
    assert trade["exit_reason"] == "vertical"
    assert trade["cost_swap"] == pytest.approx(-0.036 * 5 / 360)
    assert trade["net_ret"] == pytest.approx(trade["gross_ret"] + trade["cost_swap"])
    assert res.bar_returns.sum() == pytest.approx(res.trades["net_ret"].sum(), abs=1e-15)


def test_weekend_is_one_night_and_short_uses_its_own_rate() -> None:
    df = daily_bars("2024-01-07", 8)  # lunes..viernes y lunes..miércoles siguientes
    # Decide el miércoles (pos 2), entra el jueves, sale al cierre del lunes (pos 5).
    res = run_backtest(df, signal(df, 2, side=-1, tp=50.0, sl=50.0), SWAP, max_holding=3)
    trade = res.trades.iloc[0]
    # Rollovers: jueves (x1) y viernes -> lunes (x1, el fin de semana va en el miércoles).
    assert trade["cost_swap"] == pytest.approx(0.018 * 2 / 360)


def test_intraday_swap_follows_new_york_close_in_summer_and_winter() -> None:
    costs = CostModel(spread=0.0, slippage=0.0, rollover_spread_mult=1.0, swap_long_annual=-0.36)
    # Velas de 15m de 20:00 a 21:45 UTC: entrada 20:15, salida vertical 21:30.
    # Verano: el rollover (17:00 EDT) es a las 21:00 UTC -> se atraviesa una noche.
    # Invierno: el rollover (17:00 EST) es a las 22:00 UTC -> no se atraviesa.
    for start, expected in (("2024-07-09 20:00", -0.36 / 360), ("2024-01-09 20:00", 0.0)):
        df = bars(flat(8), start=start)
        trade = run_backtest(df, signal(df, 0, tp=50, sl=50), costs, max_holding=6).trades.iloc[0]
        assert trade["cost_swap"] == pytest.approx(expected)


def test_default_costs_have_no_swap() -> None:
    df = daily_bars("2024-01-07", 5)
    trade = run_backtest(df, signal(df, 0, tp=50.0, sl=50.0), COSTS, max_holding=4).trades.iloc[0]
    assert trade["cost_swap"] == 0.0


def test_invalid_new_cost_fields() -> None:
    with pytest.raises(ValueError):
        CostModel(spread_bps=-1.0)
    with pytest.raises(ValueError):
        CostModel(swap_day_count=300)
    with pytest.raises(ValueError):
        CostModel(triple_swap_weekday=7)


# --- Déficit de ejecución por operación (`cost_execution`), calculado a mano ---------


def test_execution_cost_vertical_exit_pays_both_sides() -> None:
    df = bars([(100, 100, 100, 100), (110, 110.5, 109.5, 110), *flat(4, 110)])
    trade = run_backtest(df, signal(df, 0), COSTS, max_holding=3).trades.iloc[0]
    # Medio: 110 -> 110 (retorno 0); real: 110.3 -> 109.7.
    assert trade["cost_execution"] == pytest.approx(np.log(110.3 / 109.7), rel=1e-12)


def test_execution_cost_take_profit_limit_pays_half_spread_only() -> None:
    df = bars([*flat(2), (100, 102, 100, 101), *flat(3)])
    trade = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), COSTS, max_holding=5).trades.iloc[0]
    # Entrada 100.3 (medio 100); TP límite 101.3 al bid, equivalente a 101.5 de medio.
    expected = np.log(101.5 / 100.0) - np.log(101.3 / 100.3)
    assert trade["cost_execution"] == pytest.approx(expected, rel=1e-12)


def test_execution_cost_gap_stop_and_short_take_profit() -> None:
    df = bars([*flat(2), (95, 95, 94, 94.5), *flat(3, 94.5)])
    trade = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), COSTS, max_holding=4).trades.iloc[0]
    # Stop por hueco: se llena al bid de la apertura (94.8) menos slippage; medio 95.
    expected = np.log(95.0 / 100.0) - np.log(94.7 / 100.3)
    assert trade["cost_execution"] == pytest.approx(expected, rel=1e-12)

    df2 = bars([*flat(2), (100, 100, 97, 98), *flat(3, 98)])
    short = run_backtest(
        df2, signal(df2, 0, side=-1, tp=2.0, sl=2.0), COSTS, max_holding=4
    ).trades.iloc[0]
    # Corto: vende a 99.7 (medio 100); TP límite 97.7 al ask, equivalente a 97.5 de medio.
    expected_short = np.log(100.0 / 97.5) - np.log(99.7 / 97.7)
    assert short["cost_execution"] == pytest.approx(expected_short, rel=1e-12)
    assert short["cost_execution"] > 0


def test_execution_cost_is_zero_without_spread_or_slippage() -> None:
    free = CostModel(spread=0.0, rollover_spread_mult=1.0, slippage=0.0, commission_rate=0.0)
    df = bars([*flat(2), (100, 102, 100, 101), *flat(3)])
    trade = run_backtest(df, signal(df, 0, tp=1.0, sl=1.0), free, max_holding=5).trades.iloc[0]
    assert trade["cost_execution"] == pytest.approx(0.0, abs=1e-15)
