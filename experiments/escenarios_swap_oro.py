"""Cifras de los dos escenarios de swap para Buy & Hold del oro (línea base, no estrategia).

Solo usa el periodo de investigación: datos D1 desde 2014-01-02 y estrictamente antes del
hold-out sellado (2025-11-27 19:30 UTC). Primera decisión fuera de muestra = cierre de
la primera sesión de 2015 (fin del calentamiento de 252 sesiones), ejecución en la
apertura siguiente, como haría la estrategia canónica.

Ejecutar desde la raíz:  .venv\\Scripts\\python experiments\\escenarios_swap_oro.py
"""

from __future__ import annotations

import pandas as pd

from gold_quant_bot.backtest.engine import CostModel
from gold_quant_bot.backtest.positions import run_position_backtest
from gold_quant_bot.experiments.holdout import seal_holdout
from gold_quant_bot.features.sessions import broker_trading_day

data = pd.read_parquet("data_store/XAU_USD_1d.parquet")
data = data.drop(columns=["spread_close", "bid_close", "ask_close"])
seal = seal_holdout(data.index)  # lee el sello existente; nunca lo mueve
data = data.loc[
    (data.index >= pd.Timestamp("2014-01-01", tz="UTC")) & (data.index < seal.holdout_start)
]
assert data.index.max() < seal.holdout_start

days = pd.DatetimeIndex(pd.to_datetime(broker_trading_day(data.index)))
valid = data["close"].notna().to_numpy()
first_2015 = next(i for i in range(len(data)) if valid[i] and days[i].year == 2015)
target = pd.Series(float("nan"), index=data.index)
target.iloc[first_2015] = 1.0

base = dict(spread_bps=2.0, rollover_spread_mult=2.0, slippage_bps=1.0)
scenarios = {
    "(a) swap actual": CostModel(**base, swap_long_annual=-0.0592, swap_short_annual=0.0367),
    "(b) swap cero": CostModel(**base),
    "(sin costos)": CostModel(spread=0.0, slippage=0.0, rollover_spread_mult=1.0),
}
entry_time = data.index[first_2015 + 1]
end_time = data.index[valid][-1]
years = (end_time - entry_time).total_seconds() / (365.25 * 86400)
p0 = float(data["open"].iloc[first_2015 + 1])
p1 = float(data["close"].loc[end_time])
print(f"Entrada: apertura de {entry_time} a {p0:.2f} | fin: cierre de {end_time} a {p1:.2f}")
print(f"Años: {years:.2f} | CAGR bruto del precio: {(p1 / p0) ** (1 / years) - 1:.2%}")
nights_per_year = 364 * 1.0  # 7 noches por semana (triple del miércoles) x 52 semanas
print(
    f"Costo anual efectivo del swap largo (a): {0.0592 * nights_per_year / 360:.3%} del nocional; "
    f"cobro del corto: {0.0367 * nights_per_year / 360:.3%}"
)
for name, costs in scenarios.items():
    res = run_position_backtest(data, target, costs)
    eq = res.equity.loc[end_time] / res.equity.loc[data.index[first_2015]]
    cagr = eq ** (1 / years) - 1
    print(
        f"{name:18s} capital final {eq:.3f} | CAGR {cagr:.2%} | "
        f"swap total {res.cost_swap.sum():+.3f} | costos de ejecución {res.cost_trading.sum():.5f}"
    )
