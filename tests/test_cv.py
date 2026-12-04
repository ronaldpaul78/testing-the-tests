"""Validación purgada con embargo (SPEC §3.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.models.cv import (
    PurgedKFold,
    WalkForward,
    embargo_for,
    label_intervals,
)
from gold_quant_bot.models.labeling import BarrierConfig, triple_barrier_labels

BAR = pd.Timedelta("15min")


def synthetic_intervals(n: int = 400, seed: int = 0) -> pd.Series:
    """Eventos cada 15 min con salidas de 1 a 16 velas después (datos sintéticos)."""
    rng = np.random.default_rng(seed)
    starts = pd.date_range("2024-03-04", periods=n, freq="15min", tz="UTC")
    holding = rng.integers(1, 17, n)
    ends = starts + pd.to_timedelta(holding * 15, unit="min")
    return pd.Series(ends, index=starts, name="t_exit")


def overlaps(t0: pd.Series, t1: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    return np.asarray((t0 <= hi) & (t1 >= lo))


# --- Purged K-Fold ----------------------------------------------------------------


@pytest.mark.parametrize("n_splits", [3, 5, 7])
def test_kfold_test_folds_partition_and_are_contiguous(n_splits: int) -> None:
    iv = synthetic_intervals()
    tests = [test for _, test in PurgedKFold(n_splits, embargo=4 * BAR).split(iv)]
    joined = np.concatenate(tests)
    np.testing.assert_array_equal(np.sort(joined), np.arange(len(iv)))
    for test in tests:
        np.testing.assert_array_equal(test, np.arange(test[0], test[-1] + 1))


def test_kfold_never_trains_on_overlapping_labels() -> None:
    iv = synthetic_intervals()
    t0 = pd.Series(iv.index, index=iv.index)
    for train, test in PurgedKFold(5, embargo=16 * BAR).split(iv):
        lo, hi = iv.index[test].min(), iv.iloc[test].max()
        assert not overlaps(t0.iloc[train], iv.iloc[train], lo, hi).any()
        assert len(np.intersect1d(train, test)) == 0


def test_kfold_embargo_after_test_block() -> None:
    iv = synthetic_intervals()
    embargo = 16 * BAR
    for train, test in PurgedKFold(5, embargo=embargo).split(iv):
        test_end = iv.iloc[test].max()
        train_starts = iv.index[train]
        assert not ((train_starts > test_end) & (train_starts <= test_end + embargo)).any()


def test_kfold_keeps_far_samples() -> None:
    """La purga no debe vaciar el entrenamiento: solo quita lo que solapa."""
    iv = synthetic_intervals()
    for train, test in PurgedKFold(4, embargo=16 * BAR).split(iv):
        assert len(train) > 0.6 * (len(iv) - len(test))


# --- Walk-forward -----------------------------------------------------------------


def test_walk_forward_trains_only_on_resolved_past_labels() -> None:
    iv = synthetic_intervals()
    splits = list(WalkForward(n_splits=4, min_train=100, embargo=16 * BAR).split(iv))
    assert len(splits) == 4
    previous_test_end = -1
    previous_train = 0
    for train, test in splits:
        test_start = iv.index[test].min()
        # Toda etiqueta de entrenamiento se resolvió antes del embargo previo al test.
        assert (iv.iloc[train] < test_start - 16 * BAR).all()
        assert train.max() < test.min()
        assert test.min() > previous_test_end
        assert len(train) >= previous_train
        previous_test_end, previous_train = test.max(), len(train)


def test_walk_forward_rolling_window_limits_train_size() -> None:
    iv = synthetic_intervals()
    for train, _ in WalkForward(4, min_train=100, embargo=4 * BAR, max_train=120).split(iv):
        assert len(train) <= 120


def test_walk_forward_rejects_too_little_data() -> None:
    with pytest.raises(ValueError, match="min_train"):
        list(WalkForward(4, min_train=500, embargo=BAR).split(synthetic_intervals(300)))


# --- Utilidades y validaciones ----------------------------------------------------


def test_embargo_for_matches_vertical_barrier() -> None:
    assert embargo_for(BarrierConfig(max_holding=16), BAR) == 16 * BAR


def test_label_intervals_from_triple_barrier(ohlc_xau: pd.DataFrame) -> None:
    from gold_quant_bot.features.volatility import atr

    data = ohlc_xau.dropna()
    labels = triple_barrier_labels(data, data.index[20:300:5], atr(data, 14))
    iv = label_intervals(labels)
    assert iv.index.equals(labels.index)
    assert (iv >= iv.index).all()


@pytest.mark.parametrize(
    "bad",
    [
        "unsorted",
        "exit_before_start",
        "naive",
        "nan",
    ],
)
def test_invalid_intervals_are_rejected(bad: str) -> None:
    iv = synthetic_intervals(50)
    if bad == "unsorted":
        iv = iv.iloc[::-1]
    elif bad == "exit_before_start":
        iv.iloc[10] = iv.index[10] - BAR
    elif bad == "naive":
        iv.index = iv.index.tz_localize(None)
    else:
        iv.iloc[5] = pd.NaT
    with pytest.raises(ValueError):
        list(PurgedKFold(3, embargo=BAR).split(iv))


def test_negative_embargo_and_bad_splits_rejected() -> None:
    with pytest.raises(ValueError):
        PurgedKFold(3, embargo=-BAR)
    with pytest.raises(ValueError):
        PurgedKFold(1, embargo=BAR)
    with pytest.raises(ValueError):
        WalkForward(0, min_train=10, embargo=BAR)
