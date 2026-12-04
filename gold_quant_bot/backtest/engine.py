"""Motor de backtest de una posición a la vez, sin look-ahead (SPEC §3.6 y §3.8).

Convenciones (idénticas a `models.labeling`):
- Una señal se decide al cierre de la vela t y se ejecuta al OPEN de t+1.
- Las barreras (TP/SL, en unidades de precio) se fijan respecto al precio de entrada
  real y se vigilan con high/low desde la vela de entrada hasta t+max_holding.
- Misma vela con TP y SL: se asume el stop (conservador).
- Barrera vertical: salida al close de la vela t+max_holding.

Costos:
- Spread: se usa `spread_close` de la vela anterior si los datos lo traen (último
  spread conocido al abrir la vela); si no, el del `CostModel`, multiplicado durante
  el rollover (la hora que sigue a las 17:00 de Nueva York, con su horario de verano).
- Las órdenes a mercado (entrada, stop y salida vertical) pagan medio spread más el
  slippage. El take profit es una orden límite: se llena a su precio sin slippage.
- Comisión proporcional por lado, restada del log-retorno.
- Opcional: spread y slippage proporcionales al precio (`spread_bps`, `slippage_bps`),
  en lugar de valores fijos en dólares.
- Opcional: swap (financiación) por cada rollover del bróker (17:00 de Nueva York) que
  la posición atraviesa, como tasa anual sobre el nocional (`swap_long_annual`,
  `swap_short_annual`; negativo = costo), con base `swap_day_count` y swap triple en
  el rollover que cierra el día de trading `triple_swap_weekday` (convención MT5).

Los precios OHLC son el punto medio. Largos compran al ask y venden al bid; cortos al revés.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gold_quant_bot.features.sessions import broker_trading_day, session_features
from gold_quant_bot.models.labeling import BarrierConfig

TRADE_COLUMNS = [
    "t_entry",
    "t_exit",
    "side",
    "entry_price",
    "exit_price",
    "gross_ret",
    "cost_commission",
    "cost_swap",
    "net_ret",
    "exit_reason",
    # Déficit de ejecución (spread + slippage) en log-retorno: retorno de la misma operación
    # medido a precio medio menos `gross_ret`. Solo informa; no cambia ninguna otra columna.
    "cost_execution",
]


@dataclass(frozen=True)
class CostModel:
    """Costos de ejecución. Por defecto, en unidades de precio (XAU/USD: USD por onza)."""

    spread: float = 0.30
    rollover_spread_mult: float = 4.0
    slippage: float = 0.05
    commission_rate: float = 0.0
    # Si no son None, sustituyen a `spread` / `slippage` por un porcentaje del precio.
    spread_bps: float | None = None
    slippage_bps: float | None = None
    # Tasa anual de financiación sobre el nocional, por lado (negativo = se paga).
    swap_long_annual: float = 0.0
    swap_short_annual: float = 0.0
    swap_day_count: int = 360
    triple_swap_weekday: int = 2  # 0 = lunes ... 2 = miércoles (convención MT5)

    def __post_init__(self) -> None:
        if self.spread < 0 or self.slippage < 0 or self.commission_rate < 0:
            raise ValueError("Los costos no pueden ser negativos")
        if self.rollover_spread_mult < 1:
            raise ValueError("rollover_spread_mult debe ser >= 1")
        for name in ("spread_bps", "slippage_bps"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} no puede ser negativo")
        if self.swap_day_count not in (360, 365):
            raise ValueError("swap_day_count debe ser 360 o 365")
        if not 0 <= self.triple_swap_weekday <= 6:
            raise ValueError("triple_swap_weekday debe estar entre 0 y 6")


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame  # una fila por operación, indexada por la vela de la señal
    bar_returns: pd.Series  # log-retorno marcado a mercado por vela (0 sin posición)
    equity: pd.Series  # exp(cumsum(bar_returns)), empieza en ~1


def _reference_price(ohlc: pd.DataFrame) -> np.ndarray:
    opens = ohlc["open"].to_numpy(dtype=float)
    return np.where(np.isfinite(opens), opens, ohlc["close"].to_numpy(dtype=float))


def _bar_spreads(ohlc: pd.DataFrame, costs: CostModel) -> np.ndarray:
    rollover = session_features(ohlc.index)["rollover"].to_numpy(dtype=bool)
    if costs.spread_bps is not None:
        base = _reference_price(ohlc) * costs.spread_bps / 1e4
    else:
        base = np.full(len(ohlc), costs.spread)
    model = np.where(rollover, base * costs.rollover_spread_mult, base)
    if "spread_close" in ohlc.columns:
        known = ohlc["spread_close"].shift(1).to_numpy(dtype=float)
        return np.where(np.isfinite(known), known, model)
    return model


def _validate(ohlc: pd.DataFrame, signals: pd.DataFrame, max_holding: int) -> None:
    missing = {"open", "high", "low", "close"} - set(ohlc.columns)
    if missing:
        raise ValueError(f"Faltan columnas OHLC: {sorted(missing)}")
    if not isinstance(ohlc.index, pd.DatetimeIndex) or ohlc.index.tz is None:
        raise ValueError("Las velas necesitan un DatetimeIndex en UTC")
    if not ohlc.index.is_monotonic_increasing or ohlc.index.has_duplicates:
        raise ValueError("Las velas deben estar ordenadas y sin duplicados")
    if max_holding < 1:
        raise ValueError("max_holding debe ser >= 1")
    needed = {"side", "tp_dist", "sl_dist"} - set(signals.columns)
    if needed:
        raise ValueError(f"Faltan columnas en las señales: {sorted(needed)}")
    if len(signals.index.difference(ohlc.index)) > 0:
        raise ValueError("Hay señales en marcas que no existen en las velas")
    if not signals["side"].isin([1, -1]).all():
        raise ValueError("side debe ser 1 (largo) o -1 (corto)")
    dists = signals[["tp_dist", "sl_dist"]].to_numpy(dtype=float)
    if not (np.isfinite(dists).all() and (dists > 0).all()):
        raise ValueError("tp_dist y sl_dist deben ser positivos y finitos")


def run_backtest(
    ohlc: pd.DataFrame,
    signals: pd.DataFrame,
    costs: CostModel,
    max_holding: int,
) -> BacktestResult:
    """Simula las señales con costos reales y una sola posición abierta a la vez.

    `signals` se indexa por la vela de decisión y tiene `side` (+1/-1), `tp_dist` y
    `sl_dist` (distancias en precio, calculadas con información hasta esa vela).
    Una señal llega mientras hay posición abierta: se ignora. Al final de los datos,
    una posición abierta se cierra al último close (`end_of_data`).
    """
    _validate(ohlc, signals, max_holding)
    index = ohlc.index
    n = len(index)
    opens = ohlc["open"].to_numpy(dtype=float)
    highs = ohlc["high"].to_numpy(dtype=float)
    lows = ohlc["low"].to_numpy(dtype=float)
    closes = ohlc["close"].to_numpy(dtype=float)
    valid = np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
    half = _bar_spreads(ohlc, costs) / 2.0
    if costs.slippage_bps is not None:
        slip = _reference_price(ohlc) * costs.slippage_bps / 1e4
    else:
        slip = np.full(n, costs.slippage)
    has_swap = costs.swap_long_annual != 0.0 or costs.swap_short_annual != 0.0
    if has_swap:
        # Unidad explícita: broker_trading_day da fechas que pandas guarda en segundos.
        days = pd.DatetimeIndex(pd.to_datetime(broker_trading_day(index))).as_unit("ns")
        day_ns = days.asi8

    bar_returns = np.zeros(n)
    rows: list[dict[str, object]] = []
    signal_pos = index.get_indexer(signals.index)
    order = np.argsort(signal_pos, kind="stable")
    busy_until = -1  # última vela ocupada por la posición anterior

    for k in order:
        t = int(signal_pos[k])
        if t < busy_until:
            continue
        entry_bar = next((j for j in range(t + 1, n) if valid[j]), None)
        if entry_bar is None or entry_bar > t + max_holding:
            # Sin cotización antes de la barrera vertical: la señal caduca sin operar.
            continue
        side = int(signals["side"].iloc[k])
        tp_dist = float(signals["tp_dist"].iloc[k])
        sl_dist = float(signals["sl_dist"].iloc[k])

        entry = opens[entry_bar] + side * (half[entry_bar] + slip[entry_bar])
        take_profit = entry + side * tp_dist
        stop_loss = entry - side * sl_dist
        vertical = min(t + max_holding, n - 1)

        exit_bar, exit_price, reason = -1, np.nan, ""
        exit_mid = np.nan  # precio medio equivalente a la salida (sin spread ni slippage)
        for j in range(entry_bar, vertical + 1):
            if not valid[j]:
                continue
            # Precios a los que se cerraría: largos venden al bid, cortos compran al ask.
            q_open = opens[j] - side * half[j]
            q_high = highs[j] - side * half[j]
            q_low = lows[j] - side * half[j]
            adverse = q_low if side > 0 else q_high
            favorable = q_high if side > 0 else q_low
            if side * (adverse - stop_loss) <= 0:
                gap = side * (q_open - stop_loss) <= 0 and j > entry_bar
                fill = q_open if gap else stop_loss
                exit_bar, exit_price, reason = j, fill - side * slip[j], "stop"
                exit_mid = fill + side * half[j]
                break
            if side * (favorable - take_profit) >= 0:
                gap = side * (q_open - take_profit) >= 0 and j > entry_bar
                exit_bar, exit_price, reason = j, q_open if gap else take_profit, "take_profit"
                exit_mid = exit_price + side * half[j]
                break
            exit_bar = j
        if reason == "":
            reason = "vertical" if vertical == t + max_holding else "end_of_data"
            exit_price = closes[exit_bar] - side * (half[exit_bar] + slip[exit_bar])
            exit_mid = closes[exit_bar]

        gross = side * float(np.log(exit_price / entry))
        cost_execution = side * float(np.log(exit_mid / opens[entry_bar])) - gross
        commission = 2.0 * costs.commission_rate

        # Marcado a mercado con el close medio; la última vela cierra al precio real.
        # El swap se carga en la primera vela de cada nuevo día de trading atravesado.
        swap_total = 0.0
        rate = costs.swap_long_annual if side > 0 else costs.swap_short_annual
        prev = entry
        prev_bar = entry_bar
        for j in range(entry_bar, exit_bar + 1):
            if not valid[j]:
                continue
            mark = exit_price if j == exit_bar else closes[j]
            bar_returns[j] += side * float(np.log(mark / prev))
            prev = mark
            if has_swap and j > entry_bar and day_ns[j] != day_ns[prev_bar]:
                # Puede haber varios días entre velas (fin de semana): se cobra por cada
                # rollover diario, con triple en el que cierra `triple_swap_weekday`.
                crossed = pd.date_range(
                    pd.Timestamp(day_ns[prev_bar]), pd.Timestamp(day_ns[j]), freq="D"
                )[:-1]
                nights = sum(
                    3 if d.day_of_week == costs.triple_swap_weekday else 1
                    for d in crossed
                    if d.day_of_week < 5
                )
                charge = rate * nights / costs.swap_day_count
                bar_returns[j] += charge
                swap_total += charge
            prev_bar = j
        bar_returns[exit_bar] -= commission
        net = gross - commission + swap_total

        rows.append(
            {
                "signal": index[t],
                "t_entry": index[entry_bar],
                "t_exit": index[exit_bar],
                "side": side,
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_ret": gross,
                "cost_commission": commission,
                "cost_swap": swap_total,
                "net_ret": net,
                "exit_reason": reason,
                "cost_execution": cost_execution,
            }
        )
        busy_until = exit_bar

    if rows:
        trades = pd.DataFrame(rows).set_index("signal")[TRADE_COLUMNS]
    else:
        trades = pd.DataFrame(columns=TRADE_COLUMNS, index=pd.DatetimeIndex([], tz="UTC"))
    trades.index.name = "signal"
    returns = pd.Series(bar_returns, index=index, name="bar_ret")
    return BacktestResult(
        trades=trades, bar_returns=returns, equity=np.exp(returns.cumsum()).rename("equity")
    )


def signals_from_predictions(
    predictions: pd.DataFrame,
    side: pd.Series,
    atr: pd.Series,
    barrier: BarrierConfig,
) -> pd.DataFrame:
    """Convierte las predicciones del meta-modelo en señales para el motor.

    Solo pasan los eventos con `take=True`; las distancias usan el ATR conocido en t.
    """
    chosen = predictions.index[predictions["take"].to_numpy(dtype=bool)]
    width = atr.reindex(chosen)
    if width.isna().any():
        raise ValueError("Falta ATR en algún evento seleccionado")
    return pd.DataFrame(
        {
            "side": side.reindex(chosen).astype(int),
            "tp_dist": barrier.take_profit_atr * width,
            "sl_dist": barrier.stop_loss_atr * width,
        },
        index=chosen,
    )
