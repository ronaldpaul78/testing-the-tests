"""Backtest de cartera multi-activo con contabilidad de efectivo (agnóstico al activo).

Sirve para cualquier conjunto de instrumentos con velas de sesión (ETFs, cripto al
contado, etc.): el núcleo no sabe nada del tipo de activo.

Convenciones (sin look-ahead):
- `targets` (sesiones × activos) son pesos objetivo con signo sobre el capital, decididos
  al CIERRE de la sesión t. NaN = sin decisión para ese activo (se mantiene la posición).
- Cada activo se ejecuta en la siguiente APERTURA en la que cotiza. El tamaño usa el
  capital marcado a esa apertura (precio de apertura o, si un activo no cotiza, su último
  cierre). Entre decisiones se mantienen las unidades fijas.
- Costo de negociación: `trade_bps` por lado sobre el nocional negociado.
- Distribuciones (dividendos u otros flujos por unidad) en su fecha ex, sobre las unidades
  mantenidas al cierre anterior, antes de negociar: largos × `long_distribution_factor`
  (p. ej. 0.70 con retención del 30 %), cortos × `short_distribution_factor` (pago completo).
- Préstamo de cortos: `borrow_annual` sobre el nocional corto al último cierre, por días
  naturales entre sesiones (base `day_count`). Efectivo: `cash_annual` (0 % por defecto).
- Los precios NaN no se inventan: el activo se marca a su último cierre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PortfolioCosts:
    trade_bps: float = 5.0
    borrow_annual: float = 0.01
    long_distribution_factor: float = 1.0
    short_distribution_factor: float = 1.0
    cash_annual: float = 0.0
    day_count: int = 360

    def __post_init__(self) -> None:
        if self.trade_bps < 0 or self.borrow_annual < 0:
            raise ValueError("Los costos no pueden ser negativos")
        if not (0 <= self.long_distribution_factor <= 1 and self.short_distribution_factor >= 0):
            raise ValueError("Factores de distribución fuera de rango")
        if self.day_count not in (360, 365):
            raise ValueError("day_count debe ser 360 o 365")


@dataclass(frozen=True)
class PortfolioResult:
    bar_returns: pd.Series  # log-retorno del capital por sesión
    equity: pd.Series  # capital al cierre (empieza en initial_capital)
    units: pd.DataFrame  # unidades al cierre
    weights: pd.DataFrame  # exposición con signo al cierre (fracción del capital)
    gross_exposure: pd.Series  # suma de |pesos| al cierre
    costs: pd.DataFrame  # trading, borrow, distributions (+ cobro / − pago), cash_interest
    trades: pd.DataFrame  # time, asset, units_traded, price, cost


def _validate(opens: pd.DataFrame, closes: pd.DataFrame, targets: pd.DataFrame) -> None:
    for name, df in (("opens", opens), ("closes", closes), ("targets", targets)):
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
            raise ValueError(f"{name} necesita un DatetimeIndex con zona horaria")
    if not (opens.index.equals(closes.index) and opens.index.equals(targets.index)):
        raise ValueError("opens, closes y targets deben compartir el índice")
    if not (list(opens.columns) == list(closes.columns) == list(targets.columns)):
        raise ValueError("opens, closes y targets deben tener las mismas columnas")
    if not opens.index.is_monotonic_increasing or opens.index.has_duplicates:
        raise ValueError("El índice debe estar ordenado y sin duplicados")


def run_portfolio_backtest(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    targets: pd.DataFrame,
    costs: PortfolioCosts,
    *,
    distributions: pd.DataFrame | None = None,
    initial_capital: float = 1.0,
    fractional: bool = True,
    max_gross: float = 1.0,
    calendar_tz: str = "America/New_York",
) -> PortfolioResult:
    """Simula una cartera con pesos objetivo, costos, distribuciones y préstamo de cortos."""
    _validate(opens, closes, targets)
    if distributions is not None and not (
        distributions.index.equals(opens.index)
        and list(distributions.columns) == list(opens.columns)
    ):
        raise ValueError("distributions debe tener el mismo índice y columnas")
    w_all = targets.to_numpy(dtype=float)
    gross_rows = np.nansum(np.abs(w_all), axis=1)
    if (gross_rows > max_gross + 1e-9).any():
        raise ValueError(f"Exposición bruta objetivo por encima de {max_gross}")
    if initial_capital <= 0:
        raise ValueError("initial_capital debe ser positivo")

    index = opens.index
    assets = list(opens.columns)
    n, m = len(index), len(assets)
    o = opens.to_numpy(dtype=float)
    c = closes.to_numpy(dtype=float)
    d = (
        np.zeros((n, m))
        if distributions is None
        else np.nan_to_num(distributions.to_numpy(dtype=float), nan=0.0)
    )
    local_days = index.tz_convert(calendar_tz).normalize().tz_localize(None)
    day_num = (local_days - pd.Timestamp("1970-01-01")).days.to_numpy()

    cash = float(initial_capital)
    units = np.zeros(m)
    last_close = np.full(m, np.nan)
    pending = np.full(m, np.nan)
    prev_day: int | None = None
    prev_equity = float(initial_capital)

    bar_ret = np.zeros(n)
    equity_out = np.zeros(n)
    units_out = np.zeros((n, m))
    weights_out = np.zeros((n, m))
    cost_cols = np.zeros((n, 4))  # trading, borrow, distributions, cash_interest
    trades: list[dict[str, object]] = []

    for j in range(n):
        traded_any = np.isfinite(o[j]) | np.isfinite(c[j])
        if traded_any.any() and prev_day is not None:
            days = int(day_num[j] - prev_day)
            # Flujos nocturnos sobre la posición mantenida al cierre anterior.
            held_long = units > 0
            held_short = units < 0
            dist_cash = float(
                np.sum(units[held_long] * d[j, held_long]) * costs.long_distribution_factor
                + np.sum(units[held_short] * d[j, held_short]) * costs.short_distribution_factor
            )
            short_notional = float(np.sum(np.abs(units[held_short]) * last_close[held_short]))
            borrow = short_notional * costs.borrow_annual * days / costs.day_count
            interest = cash * costs.cash_annual * days / costs.day_count
            cash += dist_cash - borrow + interest
            cost_cols[j, 1] = borrow
            cost_cols[j, 2] = dist_cash
            cost_cols[j, 3] = interest
        if traded_any.any():
            # Capital marcado a la apertura (último cierre si el activo no abre).
            mark_open = np.where(np.isfinite(o[j]), o[j], last_close)
            held = units != 0
            equity_open = cash + float(np.sum(units[held] * mark_open[held]))
            for k in range(m):
                if not (np.isfinite(pending[k]) and np.isfinite(o[j, k])):
                    continue
                target_units = pending[k] * equity_open / o[j, k]
                if not fractional:
                    target_units = float(np.trunc(target_units))
                delta = target_units - units[k]
                if delta != 0.0:
                    fee = abs(delta) * o[j, k] * costs.trade_bps / 1e4
                    cash -= delta * o[j, k] + fee
                    cost_cols[j, 0] += fee
                    trades.append(
                        {
                            "time": index[j],
                            "asset": assets[k],
                            "units_traded": delta,
                            "price": o[j, k],
                            "cost": fee,
                        }
                    )
                    units[k] = target_units
                pending[k] = np.nan
            prev_day = int(day_num[j])
        last_close = np.where(np.isfinite(c[j]), c[j], last_close)
        held = units != 0
        equity = cash + float(np.sum(units[held] * last_close[held]))
        if equity <= 0:
            raise ValueError(f"Capital agotado en {index[j]}")
        bar_ret[j] = np.log(equity / prev_equity)
        prev_equity = equity
        equity_out[j] = equity
        units_out[j] = units
        weights_out[j] = np.where(held, units * last_close, 0.0) / equity
        # Decisiones al cierre de esta sesión (se ejecutan en la próxima apertura).
        decided = np.isfinite(w_all[j])
        pending = np.where(decided, w_all[j], pending)

    weights = pd.DataFrame(weights_out, index=index, columns=assets)
    return PortfolioResult(
        bar_returns=pd.Series(bar_ret, index=index, name="bar_ret"),
        equity=pd.Series(equity_out, index=index, name="equity"),
        units=pd.DataFrame(units_out, index=index, columns=assets),
        weights=weights,
        gross_exposure=weights.abs().sum(axis=1).rename("gross_exposure"),
        costs=pd.DataFrame(
            cost_cols, index=index, columns=["trading", "borrow", "distributions", "cash_interest"]
        ),
        trades=pd.DataFrame(trades, columns=["time", "asset", "units_traded", "price", "cost"]),
    )
