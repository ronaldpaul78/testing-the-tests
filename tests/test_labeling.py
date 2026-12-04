"""Triple Barrera sobre velas construidas a mano, con resultado conocido."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.models.labeling import (
    LABEL_STOP_LOSS,
    LABEL_TAKE_PROFIT,
    LABEL_VERTICAL,
    BarrierConfig,
    meta_labels,
    triple_barrier_labels,
)

CFG = BarrierConfig(take_profit_atr=2.0, stop_loss_atr=1.0, max_holding=3)


def make_bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    index = pd.date_range("2024-03-04 10:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)


def flat_atr(df: pd.DataFrame, value: float = 1.0) -> pd.Series:
    return pd.Series(value, index=df.index)


def test_take_profit_long_enters_next_open() -> None:
    bars = make_bars([
        (100, 100.5, 99.5, 100),   # t: señal
        (101, 101.5, 100.5, 101),  # entrada al open = 101 -> TP 103, SL 100
        (101, 103.2, 100.6, 103),  # toca 103
        (103, 103.5, 102.5, 103),
    ])
    out = triple_barrier_labels(bars, bars.index[:1], flat_atr(bars), CFG)
    row = out.iloc[0]
    assert row["entry_price"] == 101
    assert row["t_entry"] == bars.index[1]
    assert row["label"] == LABEL_TAKE_PROFIT
    assert row["t_exit"] == bars.index[2]
    assert row["exit_price"] == pytest.approx(103)


def test_same_bar_touching_both_barriers_counts_as_stop() -> None:
    bars = make_bars([
        (100, 100, 100, 100),
        (100, 102.5, 98.5, 100),  # TP 102 y SL 99 en la misma vela
        (100, 100, 100, 100),
        (100, 100, 100, 100),
    ])
    out = triple_barrier_labels(bars, bars.index[:1], flat_atr(bars), CFG)
    assert out.iloc[0]["label"] == LABEL_STOP_LOSS


def test_vertical_barrier_exits_at_close() -> None:
    bars = make_bars([
        (100, 100, 100, 100),
        (100, 100.4, 99.6, 100.2),
        (100.2, 100.6, 99.8, 100.4),
        (100.4, 100.8, 100.0, 100.7),
    ])
    out = triple_barrier_labels(bars, bars.index[:1], flat_atr(bars), CFG)
    row = out.iloc[0]
    assert row["label"] == LABEL_VERTICAL
    assert row["t_exit"] == bars.index[3]
    assert row["ret"] == pytest.approx(np.log(100.7 / 100))


def test_short_side_mirrors_barriers() -> None:
    bars = make_bars([
        (100, 100, 100, 100),
        (100, 100.2, 99.0, 99.2),
        (99.2, 99.4, 97.9, 98.0),  # TP corto = 100 - 2 = 98
        (98, 98, 98, 98),
    ])
    side = pd.Series([-1], index=bars.index[:1])
    out = triple_barrier_labels(bars, bars.index[:1], flat_atr(bars), CFG, side=side)
    row = out.iloc[0]
    assert row["label"] == LABEL_TAKE_PROFIT
    assert row["ret"] == pytest.approx(-np.log(98 / 100))


def test_events_without_enough_future_are_dropped() -> None:
    bars = make_bars([(100, 100, 100, 100)] * 4)
    out = triple_barrier_labels(bars, bars.index, flat_atr(bars), CFG)
    assert list(out.index) == [bars.index[0]]


def test_labels_only_depend_on_window_up_to_exit(ohlc_xau: pd.DataFrame) -> None:
    """Cambiar precios después de t_exit no puede alterar la etiqueta."""
    from gold_quant_bot.features.volatility import atr

    data = ohlc_xau.dropna()
    a = atr(data, 14)
    events = data.index[20:400:7]
    base = triple_barrier_labels(data, events, a, BarrierConfig(max_holding=16))
    first = base.iloc[0]
    tampered = data.copy()
    after = tampered.index > first["t_exit"]
    tampered.loc[after, ["open", "high", "low", "close"]] *= 1.5
    again = triple_barrier_labels(tampered, events[:1], a, BarrierConfig(max_holding=16))
    pd.testing.assert_series_equal(again.iloc[0], first)


def test_meta_labels_and_validation() -> None:
    bars = make_bars([(100, 100, 100, 100)] * 4)
    with pytest.raises(ValueError):
        triple_barrier_labels(bars, pd.DatetimeIndex(["2030-01-01"], tz="UTC"), flat_atr(bars))
    with pytest.raises(ValueError):
        BarrierConfig(max_holding=0)
    labels = pd.DataFrame({"ret": [0.01, -0.02, 0.0]})
    assert meta_labels(labels).tolist() == [1, 0, 0]
