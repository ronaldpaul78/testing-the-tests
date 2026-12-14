"""Prueba de humo del ejecutor del ensayo 5 con datos SINTÉTICOS (no toca los datos reales
ni el log). Garantiza que la única ejecución real no falle por un error de programación."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.experiments.holdout import HoldoutSeal
from gold_quant_bot.experiments.run import LOG_COLUMNS, ExperimentConfig

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "ensayo5_tsmom_etf.py"


def load_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ensayo5_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(basket: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2014-01-02", periods=900)
    idx = (
        (days + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
    )
    closes = pd.DataFrame(
        50 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (900, len(basket))), axis=0)),
        index=idx,
        columns=basket,
    )
    opens = closes.shift(1).fillna(50.0)
    dists = pd.DataFrame(0.0, index=idx, columns=basket)
    dists.iloc[::63, :] = 0.2
    return opens, closes, dists


def test_runner_end_to_end_on_synthetic_data(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = load_runner()
    # Sello ficticio posterior a los datos sintéticos: la prueba no lee el sello real del
    # hold-out, que no se publica con el repositorio.
    fake_seal = HoldoutSeal(
        holdout_start=pd.Timestamp("2030-01-01", tz="UTC"),
        sealed_at=pd.Timestamp("2029-01-01", tz="UTC"),
        months=12,
    )
    monkeypatch.setattr(runner, "seal_holdout", lambda index: fake_seal)
    monkeypatch.setattr(runner, "load_data", lambda holdout_start: synthetic(runner.BASKET))
    fake_log = pd.DataFrame(
        {"n_trials": [1, 2, 3, 4], "sharpe_annualized": [-0.425, 0.065, -1.110, 0.116]}
    )
    monkeypatch.setattr(runner, "read_log", lambda: fake_log)
    res = runner.run_all()
    assert set(res["scenarios"]) == {"base", "conservador"}
    for sc in res["scenarios"].values():
        assert len(sc["checks"]) == 8  # DSR, Sharpe x2, MaxDD, Calmar, CAGR, años, sensibilidad
        assert len(sc["sensitivity"]) == 8
        assert 0 < sc["gross_mean"] <= 1.0 + 1e-9
    row = runner.log_row(res)
    assert set(LOG_COLUMNS) <= set(row)
    assert row["n_trials"] == 5
    config = json.loads(row["config"])
    assert config["pipeline"] == "tsmom_portfolio_v1"
    with pytest.raises(ValueError, match="pipeline"):
        ExperimentConfig.from_json(row["config"])
    text = runner.report(res, verdict=False)
    assert "RECHAZADO" in text and "Escenario conservador" in text


def test_runner_refuses_to_run_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = load_runner()
    monkeypatch.setattr(runner, "_git_info", lambda: ("abc", False))
    monkeypatch.setattr(
        runner,
        "read_log",
        lambda: pd.DataFrame({"n_trials": [1, 2, 3, 4, 5], "sharpe_annualized": [0.0] * 5}),
    )
    with pytest.raises(SystemExit, match="exactamente"):
        runner.main(verify=False)
    monkeypatch.setattr(runner, "_git_info", lambda: ("abc", True))
    with pytest.raises(SystemExit, match="sin commit"):
        runner.main(verify=False)
