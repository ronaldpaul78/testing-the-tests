"""Motor de cartera multi-activo (agnóstico al activo). Valores calculados a mano."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.backtest.portfolio import PortfolioCosts, run_portfolio_backtest

FREE = PortfolioCosts(trade_bps=0.0, borrow_annual=0.0, long_distribution_factor=1.0)


def sessions(n: int, start: str = "2024-01-02") -> pd.DatetimeIndex:
    """Sesiones de lunes a viernes a las 09:30 NY (apertura), en UTC."""
    days = pd.bdate_range(start, periods=n)
    return (
        (days + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
    )


def frame(idx: pd.DatetimeIndex, **cols: list[float]) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()}, index=idx)


def decide(idx: pd.DatetimeIndex, at: int, **weights: float) -> pd.DataFrame:
    t = pd.DataFrame(np.nan, index=idx, columns=list(weights))
    for k, w in weights.items():
        t.iloc[at, t.columns.get_loc(k)] = w
    return t


def test_single_asset_executes_at_next_open_and_gap_belongs_to_old_position() -> None:
    idx = sessions(4)
    opens = frame(idx, A=[100, 110, 121, 121])
    closes = frame(idx, A=[100, 110, 121, 133.1])
    res = run_portfolio_backtest(opens, closes, decide(idx, 0, A=1.0), FREE)
    # Compra en la apertura de la sesión 1 (110): el salto 100 -> 110 no se gana.
    assert res.equity.iloc[-1] == pytest.approx(133.1 / 110)
    assert res.bar_returns.sum() == pytest.approx(np.log(res.equity.iloc[-1]), abs=1e-15)
    assert len(res.trades) == 1


def test_two_assets_and_trading_cost_on_traded_notional() -> None:
    idx = sessions(3)
    px = frame(idx, A=[100, 100, 100], B=[50, 50, 50])
    costs = PortfolioCosts(trade_bps=10.0, borrow_annual=0.0)
    res = run_portfolio_backtest(px, px, decide(idx, 0, A=0.5, B=0.5), costs)
    # Nocional negociado 1.0 x 10 bps = 0.001.
    assert res.equity.iloc[-1] == pytest.approx(1 - 0.001)
    assert res.costs["trading"].sum() == pytest.approx(0.001)
    # El costo sale del efectivo: nocional 1.0 sobre un capital de 0.999.
    assert res.gross_exposure.iloc[-1] == pytest.approx(1 / 0.999)


def test_distributions_long_net_of_withholding_short_pays_in_full() -> None:
    idx = sessions(4)
    px = frame(idx, A=[100, 100, 100, 100])
    dist = frame(idx, A=[0, 0, 2.0, 0])  # fecha ex en la sesión 2
    costs = PortfolioCosts(
        trade_bps=0.0,
        borrow_annual=0.0,
        long_distribution_factor=0.70,
        short_distribution_factor=1.0,
    )
    long = run_portfolio_backtest(px, px, decide(idx, 0, A=1.0), costs, distributions=dist)
    short = run_portfolio_backtest(px, px, decide(idx, 0, A=-1.0), costs, distributions=dist)
    # 0.01 unidades x 2.0 = 0.02: el largo cobra el 70 %, el corto paga el 100 %.
    assert long.equity.iloc[-1] == pytest.approx(1 + 0.014)
    assert short.equity.iloc[-1] == pytest.approx(1 - 0.020)
    assert long.costs["distributions"].sum() == pytest.approx(0.014)


def test_distribution_uses_units_held_before_the_ex_date_trade() -> None:
    idx = sessions(3)
    px = frame(idx, A=[100, 100, 100])
    dist = frame(idx, A=[0, 2.0, 0])
    # Se decide comprar al cierre de la sesión 0 y la fecha ex es la sesión 1 (la de la
    # ejecución): la posición se abre DESPUÉS de la fecha ex, así que no cobra.
    res = run_portfolio_backtest(px, px, decide(idx, 0, A=1.0), FREE, distributions=dist)
    assert res.costs["distributions"].sum() == 0.0


def test_borrow_fee_accrues_calendar_days_on_short_notional() -> None:
    idx = sessions(4, start="2024-01-04")  # jueves, viernes, lunes, martes
    px = frame(idx, A=[100, 100, 100, 100])
    costs = PortfolioCosts(trade_bps=0.0, borrow_annual=0.036)
    res = run_portfolio_backtest(px, px, decide(idx, 0, A=-1.0), costs)
    # Corto desde el viernes: viernes -> lunes (3 días) + lunes -> martes (1 día).
    assert res.costs["borrow"].sum() == pytest.approx(1.0 * 0.036 * 4 / 360)
    assert res.equity.iloc[-1] == pytest.approx(1 - 0.036 * 4 / 360)


def test_long_positions_pay_no_borrow() -> None:
    idx = sessions(4)
    px = frame(idx, A=[100, 100, 100, 100])
    res = run_portfolio_backtest(px, px, decide(idx, 0, A=1.0), PortfolioCosts(trade_bps=0.0))
    assert res.costs["borrow"].sum() == 0.0


def test_missing_price_delays_only_that_asset() -> None:
    idx = sessions(4)
    opens = frame(idx, A=[100, 100, 100, 100], B=[50, np.nan, 55, 55])
    closes = frame(idx, A=[100, 100, 100, 100], B=[50, np.nan, 55, 55])
    res = run_portfolio_backtest(opens, closes, decide(idx, 0, A=0.5, B=0.5), FREE)
    trades = res.trades.set_index("asset")
    assert trades.loc["A", "time"] == idx[1]
    assert trades.loc["B", "time"] == idx[2]  # B no cotiza en la sesión 1


def test_integer_shares_round_toward_zero() -> None:
    idx = sessions(3)
    px = frame(idx, SPY=[680, 680, 680])
    res = run_portfolio_backtest(
        px, px, decide(idx, 0, SPY=1 / 6), FREE, initial_capital=10_000.0, fractional=False
    )
    assert res.units.iloc[-1]["SPY"] == 2.0  # 1666.67 USD / 680 = 2.45 -> 2


def test_nan_target_keeps_position_and_zero_closes_it() -> None:
    idx = sessions(5)
    px = frame(idx, A=[100, 100, 110, 110, 110])
    t = decide(idx, 0, A=1.0)
    t.iloc[2, 0] = 0.0  # cierra en la apertura de la sesión 3
    res = run_portfolio_backtest(px, px, t, FREE)
    assert res.units["A"].iloc[2] > 0 and res.units["A"].iloc[3] == 0.0
    assert res.equity.iloc[-1] == pytest.approx(1.1)


def test_truncation_gives_identical_past() -> None:
    rng = np.random.default_rng(5)
    n = 300
    idx = sessions(n)
    cols = ["A", "B", "C"]
    closes = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)), index=idx, columns=cols
    )
    opens = closes.shift(1).fillna(100.0) * np.exp(rng.normal(0, 0.002, (n, 3)))
    closes.iloc[50, 1] = np.nan
    opens.iloc[50, 1] = np.nan
    dist = pd.DataFrame(0.0, index=idx, columns=cols)
    dist.iloc[::40, 0] = 0.4
    targets = pd.DataFrame(np.nan, index=idx, columns=cols)
    for k in range(0, n, 21):
        w = rng.choice([-1.0, 1.0], 3) * rng.uniform(0.05, 0.33, 3)
        targets.iloc[k] = w
    costs = PortfolioCosts(trade_bps=15.0, borrow_annual=0.025)
    full = run_portfolio_backtest(opens, closes, targets, costs, distributions=dist)
    for cut in (30, 151, 299):
        part = run_portfolio_backtest(
            opens.iloc[:cut],
            closes.iloc[:cut],
            targets.iloc[:cut],
            costs,
            distributions=dist.iloc[:cut],
        )
        pd.testing.assert_series_equal(
            part.bar_returns, full.bar_returns.iloc[:cut], check_exact=True
        )
    assert full.bar_returns.sum() == pytest.approx(np.log(full.equity.iloc[-1]), abs=1e-12)


def test_validation() -> None:
    idx = sessions(3)
    px = frame(idx, A=[1, 1, 1], B=[1, 1, 1])
    with pytest.raises(ValueError, match="bruta"):
        run_portfolio_backtest(px, px, decide(idx, 0, A=0.8, B=-0.8), FREE)
    with pytest.raises(ValueError, match="columnas"):
        run_portfolio_backtest(px, px[["A"]], decide(idx, 0, A=0.5), FREE)
