"""Backtest de una serie de posiciones objetivo (estrategias de posición continua, p. ej.
momentum de series temporales en velas diarias). Prerrequisito del ensayo 5.

Convenciones (sin look-ahead):
- `target[t]` es la exposición deseada (fracción del capital, con signo) decidida al
  CIERRE de la vela t con información hasta t. NaN = mantener la decisión anterior.
- Se ejecuta en la APERTURA de la siguiente vela con cotización. El salto de precio
  entre el cierre anterior y esa apertura corresponde a la posición ANTERIOR.
- Solo se opera cuando el objetivo cambia. Entre cambios se mantienen las unidades
  (onzas) fijas y la exposición deriva con el precio, como en una cuenta real.
- Al ejecutar: unidades = objetivo × capital en la apertura / precio de apertura. Se
  paga (medio spread + slippage) × |unidades negociadas|.
- `execute_at_reopen=True`: toda ejecución paga el multiplicador de rollover del spread
  (en D1 todas las ejecuciones ocurren en la reapertura diaria). Con False, solo si la
  vela de ejecución cae en la hora de rollover, como en `engine.py`.
- Swap: en cada rollover de las 17:00 NY que se atraviesa con posición abierta, sobre
  el nocional de cierre: |unidades| × precio × tasa anual del lado × noches / base.
  Fines de semana = una noche (el triple semanal los cubre), como en `engine.py`.
- Las velas sin cotización (NaN) no generan retorno ni inventan precios.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gold_quant_bot.backtest.engine import CostModel, _bar_spreads, _reference_price
from gold_quant_bot.features.sessions import broker_trading_day, session_features


@dataclass(frozen=True)
class PositionResult:
    bar_returns: pd.Series  # log-retorno del capital por vela
    equity: pd.Series  # capital al cierre, empieza en 1.0
    units: pd.Series  # onzas mantenidas al cierre (por 1.0 de capital inicial)
    weight: pd.Series  # exposición al cierre = unidades × cierre / capital
    cost_trading: (
        pd.Series
    )  # costo de spread + slippage pagado en la vela (fracción del capital inicial)
    cost_swap: pd.Series  # swap cobrado (+) o pagado (−) en la vela
    trades: pd.DataFrame  # una fila por ejecución


def _nights(day_prev: np.datetime64, day_cur: np.datetime64, triple_weekday: int) -> int:
    crossed = pd.date_range(pd.Timestamp(day_prev), pd.Timestamp(day_cur), freq="D")[:-1]
    return sum(3 if d.day_of_week == triple_weekday else 1 for d in crossed if d.day_of_week < 5)


def run_position_backtest(
    ohlc: pd.DataFrame,
    target: pd.Series,
    costs: CostModel,
    *,
    execute_at_reopen: bool = True,
    max_abs_position: float = 1.0,
) -> PositionResult:
    """Simula una serie de exposiciones objetivo con costos de ejecución y swaps."""
    missing = {"open", "high", "low", "close"} - set(ohlc.columns)
    if missing:
        raise ValueError(f"Faltan columnas OHLC: {sorted(missing)}")
    if not isinstance(ohlc.index, pd.DatetimeIndex) or ohlc.index.tz is None:
        raise ValueError("Las velas necesitan un DatetimeIndex en UTC")
    if not ohlc.index.is_monotonic_increasing or ohlc.index.has_duplicates:
        raise ValueError("Las velas deben estar ordenadas y sin duplicados")
    if not target.index.equals(ohlc.index):
        raise ValueError("El objetivo debe tener exactamente el mismo índice que las velas")
    tgt = target.to_numpy(dtype=float)
    finite = tgt[np.isfinite(tgt)]
    if finite.size and np.abs(finite).max() > max_abs_position + 1e-12:
        raise ValueError(f"Exposición por encima de la máxima permitida ({max_abs_position})")

    index = ohlc.index
    n = len(index)
    opens = ohlc["open"].to_numpy(dtype=float)
    closes = ohlc["close"].to_numpy(dtype=float)
    valid = np.isfinite(opens) & np.isfinite(closes)

    half = _bar_spreads(ohlc, costs) / 2.0
    if execute_at_reopen:
        rollover = session_features(index)["rollover"].to_numpy(dtype=bool)
        # Quita el multiplicador donde ya estaba y lo aplica a todas las velas.
        half = np.where(rollover, half, half * costs.rollover_spread_mult)
    if costs.slippage_bps is not None:
        slip = _reference_price(ohlc) * costs.slippage_bps / 1e4
    else:
        slip = np.full(n, costs.slippage)
    days = pd.DatetimeIndex(pd.to_datetime(broker_trading_day(index))).as_unit("ns").to_numpy()

    bar_ret = np.zeros(n)
    equity = np.ones(n)
    units_out = np.zeros(n)
    weight_out = np.zeros(n)
    cost_trading = np.zeros(n)
    cost_swap = np.zeros(n)
    trades: list[dict[str, object]] = []

    capital = 1.0
    units = 0.0
    current_target = 0.0
    pending: float | None = None  # decisión aún no ejecutada
    last = -1  # última vela con cotización

    for j in range(n):
        if valid[j]:
            start_capital = capital
            if last >= 0:
                # Salto nocturno con la posición anterior y swap de los rollovers cruzados.
                capital += units * (opens[j] - closes[last])
                if units != 0.0 and days[j] != days[last]:
                    rate = costs.swap_long_annual if units > 0 else costs.swap_short_annual
                    nights = _nights(days[last], days[j], costs.triple_swap_weekday)
                    swap = abs(units) * closes[last] * rate * nights / costs.swap_day_count
                    capital += swap
                    cost_swap[j] = swap
            if pending is not None and pending != current_target:
                new_units = pending * capital / opens[j]
                traded = abs(new_units - units)
                cost = traded * (half[j] + slip[j])
                capital -= cost
                cost_trading[j] = cost
                trades.append(
                    {
                        "time": index[j],
                        "target_from": current_target,
                        "target_to": pending,
                        "units_traded": new_units - units,
                        "price": opens[j],
                        "cost": cost,
                    }
                )
                units = new_units
                current_target = pending
            pending = None
            capital += units * (closes[j] - opens[j])
            if capital <= 0:
                raise ValueError(f"Capital agotado en {index[j]}")
            bar_ret[j] = np.log(capital / start_capital)
            last = j
        # La decisión de esta vela (si la hay) se ejecutará en la siguiente con cotización.
        if np.isfinite(tgt[j]):
            pending = float(tgt[j])
        equity[j] = capital
        units_out[j] = units
        if last >= 0:
            weight_out[j] = units * closes[last] / capital

    trade_cols = ["time", "target_from", "target_to", "units_traded", "price", "cost"]
    trades_df = pd.DataFrame(trades, columns=trade_cols)
    return PositionResult(
        bar_returns=pd.Series(bar_ret, index=index, name="bar_ret"),
        equity=pd.Series(equity, index=index, name="equity"),
        units=pd.Series(units_out, index=index, name="units"),
        weight=pd.Series(weight_out, index=index, name="weight"),
        cost_trading=pd.Series(cost_trading, index=index, name="cost_trading"),
        cost_swap=pd.Series(cost_swap, index=index, name="cost_swap"),
        trades=trades_df,
    )
