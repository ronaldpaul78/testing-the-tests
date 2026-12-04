"""Método de la Triple Barrera (López de Prado), con la convención de la SPEC §3.8.

Las etiquetas miran al futuro POR DEFINICIÓN: solo sirven como objetivo de
entrenamiento, nunca como feature (SPEC §3.4). Cada etiqueta devuelve su
intervalo [t_entrada, t_salida] para que la validación pueda purgar solapes.

Convención temporal:
- El evento se decide al cierre de la vela t (con el ATR conocido en t).
- La entrada ocurre al open de la vela t+1.
- Las barreras se vigilan con high/low desde la vela t+1 hasta t+max_holding.
- Si una misma vela toca las dos barreras, se asume el stop (supuesto conservador).
- Barrera vertical: salida al close de la vela t+max_holding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LABEL_TAKE_PROFIT = 1
LABEL_STOP_LOSS = -1
LABEL_VERTICAL = 0


@dataclass(frozen=True)
class BarrierConfig:
    take_profit_atr: float = 2.0
    stop_loss_atr: float = 1.0
    max_holding: int = 16  # velas; el embargo de la validación debe ser >= este valor

    def __post_init__(self) -> None:
        if self.take_profit_atr <= 0 or self.stop_loss_atr <= 0:
            raise ValueError("Los multiplicadores de barrera deben ser positivos")
        if self.max_holding < 1:
            raise ValueError("max_holding debe ser >= 1")


def triple_barrier_labels(
    ohlc: pd.DataFrame,
    events: pd.DatetimeIndex,
    atr: pd.Series,
    config: BarrierConfig | None = None,
    side: pd.Series | None = None,
) -> pd.DataFrame:
    """Etiqueta cada evento con la primera barrera que toca el precio.

    Parámetros:
        ohlc: velas con columnas open, high, low, close e índice UTC.
        events: marcas (de `ohlc.index`) en que se generó una señal.
        atr: ATR causal alineado con `ohlc` (su valor en t fija las barreras).
        side: +1 largo / -1 corto por evento. Por defecto, largo.

    Devuelve un DataFrame indexado por la marca del evento con columnas
    `t_entry`, `t_exit`, `side`, `entry_price`, `exit_price`, `ret` (log-retorno
    según el lado) y `label` (1 beneficio, -1 stop, 0 vertical). Se omiten los
    eventos sin suficientes velas futuras o sin datos válidos: no se inventan.
    """
    cfg = config or BarrierConfig()
    if not ohlc.index.equals(atr.index):
        raise ValueError("ohlc y atr deben compartir índice")
    unknown = events.difference(ohlc.index)
    if len(unknown) > 0:
        raise ValueError(f"Hay {len(unknown)} eventos que no están en el índice de velas")

    opens = ohlc["open"].to_numpy(dtype=float)
    highs = ohlc["high"].to_numpy(dtype=float)
    lows = ohlc["low"].to_numpy(dtype=float)
    closes = ohlc["close"].to_numpy(dtype=float)
    atr_values = atr.to_numpy(dtype=float)
    positions = ohlc.index.get_indexer(events)
    sides = (
        np.ones(len(events))
        if side is None
        else side.reindex(events).to_numpy(dtype=float)
    )
    n = len(ohlc)

    rows: list[dict[str, object]] = []
    for event_time, pos, direction in zip(events, positions, sides, strict=True):
        last = pos + cfg.max_holding
        if last >= n or direction not in (1.0, -1.0):
            continue
        entry = opens[pos + 1]
        width = atr_values[pos]
        if not (np.isfinite(entry) and np.isfinite(width) and width > 0):
            continue
        # El signo de `direction` ya coloca cada barrera del lado correcto.
        take_profit = entry + direction * cfg.take_profit_atr * width
        stop_loss = entry - direction * cfg.stop_loss_atr * width

        label = LABEL_VERTICAL
        exit_pos = last
        exit_price = closes[last]
        for j in range(pos + 1, last + 1):
            hi, lo = highs[j], lows[j]
            if not (np.isfinite(hi) and np.isfinite(lo)):
                continue
            hit_sl = lo <= stop_loss if direction > 0 else hi >= stop_loss
            hit_tp = hi >= take_profit if direction > 0 else lo <= take_profit
            if hit_sl:
                label, exit_pos, exit_price = LABEL_STOP_LOSS, j, stop_loss
                break
            if hit_tp:
                label, exit_pos, exit_price = LABEL_TAKE_PROFIT, j, take_profit
                break
        if not np.isfinite(exit_price):
            continue
        rows.append(
            {
                "event": event_time,
                "t_entry": ohlc.index[pos + 1],
                "t_exit": ohlc.index[exit_pos],
                "side": int(direction),
                "entry_price": entry,
                "exit_price": exit_price,
                "ret": direction * np.log(exit_price / entry),
                "label": label,
            }
        )

    columns = ["t_entry", "t_exit", "side", "entry_price", "exit_price", "ret", "label"]
    if not rows:
        empty = pd.DataFrame(columns=columns)
        empty.index = pd.DatetimeIndex([], tz="UTC", name="event")
        return empty
    return pd.DataFrame(rows).set_index("event")[columns]


def meta_labels(labels: pd.DataFrame) -> pd.Series:
    """Etiqueta binaria del meta-modelo: 1 si la operación terminó con ganancia."""
    return (labels["ret"] > 0).astype(np.int8).rename("meta_label")
