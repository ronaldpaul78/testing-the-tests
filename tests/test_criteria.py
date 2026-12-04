"""Comprobador automático de criterios de aceptación."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.experiments.criteria import (
    AcceptanceCriteria,
    calendar_year_returns,
    evaluate_criteria,
    sensitivity_drop,
)


def daily(mean: float, sd: float, seed: int, n: int = 1500) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-05", periods=n).tz_localize("America/New_York").tz_convert("UTC")
    return pd.Series(rng.normal(mean, sd, n), index=idx)


STRONG = daily(0.0010, 0.004, 1)  # Sharpe anual ~4, caídas pequeñas
WEAK = daily(0.0008, 0.010, 2)  # CAGR claramente positivo (si no, se aplica la regla alternativa)
PASSIVE = daily(0.0002, 0.008, 3)
GOOD_SENS = [("L=202", 3.0, 2.8), ("L=302", 3.0, 3.2)]


def run(strategy: pd.Series = STRONG, base: pd.Series = WEAK, **kw: object) -> dict[str, bool]:
    args: dict[str, object] = {"n_trials": 1, "sharpe_variance": 0.0, "sensitivity": GOOD_SENS}
    args.update(kw)
    checks, _ = evaluate_criteria(strategy, base, PASSIVE, **args)  # type: ignore[arg-type]
    return {c.name: c.passed for c in checks}


def test_clear_winner_passes_everything() -> None:
    assert all(run().values())


def test_each_criterion_can_fail_on_its_own() -> None:
    assert not run(criteria=AcceptanceCriteria(dsr_min=1.0))["DSR"]
    assert not run(strategy=WEAK, base=STRONG)["Sharpe vs valor de la señal"]
    assert not run(criteria=AcceptanceCriteria(maxdd_reduction=0.99))["MaxDD"]
    assert not run(criteria=AcceptanceCriteria(calmar_multiple=1e6))["Calmar"]
    assert not run(criteria=AcceptanceCriteria(cagr_fraction=1e6))["CAGR"]
    assert not run(criteria=AcceptanceCriteria(positive_years_fraction=1.01))["Años positivos"]
    assert not run(sensitivity=[("L=202", 3.0, 2.0)])["Sensibilidad ±20 %"]


def test_dsr_uses_trial_count_and_variance() -> None:
    lenient = run(n_trials=1, sharpe_variance=0.0)["DSR"]
    strict = run(n_trials=5, sharpe_variance=0.5)["DSR"]  # varianza enorme -> SR0 alto
    assert lenient and not strict


def test_negative_baseline_cagr_switches_to_absolute_rule() -> None:
    losing = daily(-0.0008, 0.01, 4)
    res = run(base=losing)
    assert res["CAGR"] and res["Calmar"]
    flat_loser = daily(-0.0002, 0.004, 5)
    res2 = run(strategy=flat_loser, base=losing)
    assert not res2["CAGR"]


def test_sensitivity_requires_positive_canonical_sharpe() -> None:
    assert sensitivity_drop(0.5, 0.4) == pytest.approx(0.2)
    assert sensitivity_drop(-0.1, 0.5) == float("inf")
    assert not run(sensitivity=[("x", -0.1, 0.5)])["Sensibilidad ±20 %"]
    assert not run(sensitivity=[])["Sensibilidad ±20 %"]


def test_calendar_years_use_exchange_timezone() -> None:
    idx = pd.DatetimeIndex(["2015-12-31 14:30", "2016-01-04 14:30"], tz="UTC")
    years = calendar_year_returns(pd.Series([0.1, -0.2], index=idx))
    assert years.index.tolist() == [2015, 2016]
    assert years.iloc[0] == pytest.approx(np.expm1(0.1))


def test_index_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="mismas sesiones"):
        evaluate_criteria(
            STRONG, WEAK.iloc[1:], PASSIVE, n_trials=1, sharpe_variance=0.0, sensitivity=GOOD_SENS
        )


def test_criteria_dataclass_defaults_match_frozen_values() -> None:
    c = AcceptanceCriteria()
    assert (
        c.dsr_min,
        c.maxdd_reduction,
        c.calmar_multiple,
        c.cagr_fraction,
        c.positive_years_fraction,
        c.max_sensitivity_drop,
    ) == (0.95, 0.25, 1.25, 0.5, 0.6, 0.25)
    assert replace(c, dsr_min=0.9).dsr_min == 0.9


def test_negative_years_reduce_the_positive_fraction() -> None:
    idx = pd.DatetimeIndex(
        ["2015-06-01 13:30", "2016-06-01 13:30", "2017-06-01 13:30", "2018-06-01 13:30"], tz="UTC"
    )
    rets = pd.Series([0.05, -0.02, 0.03, -0.01], index=idx)
    flat = pd.Series([0.0] * 4, index=idx)
    checks, _ = evaluate_criteria(
        rets, flat, flat, n_trials=1, sharpe_variance=0.0, sensitivity=GOOD_SENS
    )
    years = {c.name: c for c in checks}["Años positivos"]
    assert years.value.startswith("2/4") and not years.passed
