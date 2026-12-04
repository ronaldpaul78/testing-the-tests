"""Señal de momentum de series temporales (especificación canónica del ensayo 5)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.strategies.tsmom import (
    TsmomSpec,
    equal_weight_targets,
    ewma_volatility,
    first_decision_position,
    momentum,
    rebalance_flags,
    tsmom_targets,
)


def sessions(n: int, start: str = "2014-01-02") -> pd.DatetimeIndex:
    days = pd.bdate_range(start, periods=n)
    return (
        (days + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
    )


def random_tr(n: int, cols: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = np.exp(np.cumsum(rng.normal(0.0002, 0.01, (n, len(cols))), axis=0))
    return pd.DataFrame(data, index=sessions(n), columns=cols)


def test_momentum_counts_only_valid_sessions() -> None:
    tr = pd.Series([1.0, np.nan, 1.1, 1.21, 1.331], index=sessions(5))
    mom = momentum(tr, 2)
    # Sesiones válidas: 1.0, 1.1, 1.21, 1.331 -> en la 4.ª válida: log(1.331 / 1.1).
    assert np.isnan(mom.iloc[1])
    assert mom.iloc[3] == pytest.approx(math.log(1.21 / 1.0))
    assert mom.iloc[4] == pytest.approx(math.log(1.331 / 1.1))


def test_ewma_volatility_formula_is_pinned() -> None:
    tr = random_tr(200, ["A"])["A"]
    expected = np.log(tr).diff().ewm(com=60, min_periods=60).std() * math.sqrt(252)
    pd.testing.assert_series_equal(ewma_volatility(tr, 60, 60, 252), expected, check_names=False)


def test_monthly_flags_mark_first_session_of_each_month() -> None:
    idx = sessions(45, start="2014-01-27")
    flags = rebalance_flags(idx, TsmomSpec())
    marked = idx[flags.to_numpy()].tz_convert("America/New_York").strftime("%Y-%m-%d").tolist()
    assert marked == ["2014-02-03", "2014-03-03"]


def test_every_n_flags_are_anchored() -> None:
    idx = sessions(30)
    flags = rebalance_flags(idx, TsmomSpec(rebalance="every_n", every_n=7), anchor=5)
    assert np.flatnonzero(flags.to_numpy()).tolist() == [5, 12, 19, 26]


def test_weight_formula_sign_cap_and_division_by_n() -> None:
    tr = random_tr(400, ["A", "B", "C"], seed=1)
    spec = TsmomSpec()
    targets = tsmom_targets(tr, spec)
    decision = np.flatnonzero(rebalance_flags(tr.index, spec).to_numpy())[-1]
    for asset in tr.columns:
        mom = momentum(tr[asset], 252).iloc[decision]
        vol = ewma_volatility(tr[asset], 60, 60, 252).iloc[decision]
        expected = np.sign(mom) * min(0.15 / vol, 1.0) / 3
        assert targets[asset].iloc[decision] == pytest.approx(expected)
    assert targets.iloc[decision].abs().sum() <= 1.0 + 1e-12


def test_warmup_gives_zero_weights_and_long_only_is_always_positive() -> None:
    tr = random_tr(400, ["A", "B"], seed=2)
    canon = tsmom_targets(tr, TsmomSpec())
    long_only = tsmom_targets(tr, TsmomSpec(long_only=True))
    decided = canon.dropna()
    early = decided.index < tr.index[252]
    assert (decided.loc[early] == 0).all().all()
    later = long_only.dropna().loc[~early]
    assert (later > 0).all().all()
    np.testing.assert_allclose(later.abs().to_numpy(), canon.dropna().loc[~early].abs().to_numpy())


def test_targets_are_causal_under_truncation() -> None:
    tr = random_tr(600, ["A", "B", "C"], seed=3)
    tr.iloc[300, 1] = np.nan
    full = tsmom_targets(tr, TsmomSpec())
    for cut in (260, 431, 599):
        pd.testing.assert_frame_equal(tsmom_targets(tr.iloc[:cut], TsmomSpec()), full.iloc[:cut])


def test_first_decision_and_equal_weight_baseline() -> None:
    tr = random_tr(400, ["A", "B", "C", "D"], seed=4)
    spec = TsmomSpec()
    targets = tsmom_targets(tr, spec)
    start = first_decision_position(targets)
    assert tr.index[start] >= tr.index[252]
    ew = equal_weight_targets(
        tr.index, list(tr.columns), rebalance_flags(tr.index, spec), scale=0.8, start=start
    )
    rows = ew.dropna()
    assert (rows == 0.2).all().all()
    assert rows.index.min() == tr.index[start]


def test_spec_validation() -> None:
    with pytest.raises(ValueError):
        TsmomSpec(max_weight=1.5)
    with pytest.raises(ValueError):
        TsmomSpec(rebalance="weekly")


def test_low_volatility_asset_is_capped_at_max_weight() -> None:
    """Un activo tipo IEF (vol ~5 %) pediría 0.15 / 0.05 = 3x: el tope lo deja en 1x / N."""
    rng = np.random.default_rng(9)
    n = 400
    low = np.exp(np.cumsum(rng.normal(0.0003, 0.003, n)))
    high = np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    tr = pd.DataFrame({"LOW": low, "HIGH": high}, index=sessions(n))
    targets = tsmom_targets(tr, TsmomSpec()).dropna()
    late = targets.iloc[-1]
    assert abs(late["LOW"]) == pytest.approx(1.0 / 2)
    assert abs(late["HIGH"]) < 0.5
