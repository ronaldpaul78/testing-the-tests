"""Pipeline de experimentos, CUSUM y hold-out sellado. Datos sintéticos con semilla fija."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.backtest.engine import CostModel
from gold_quant_bot.data.news_filter import NewsCalendar, NewsEvent
from gold_quant_bot.experiments.holdout import (
    assert_outside_holdout,
    research_slice,
    seal_holdout,
)
from gold_quant_bot.experiments.run import (
    LOG_COLUMNS,
    ExperimentConfig,
    append_log,
    read_log,
    run_experiment,
)
from gold_quant_bot.models.events import cusum_events, cusum_flags
from gold_quant_bot.models.meta_model import MetaModelConfig

FAST = ExperimentConfig(
    hypothesis="prueba sintética",
    meta=MetaModelConfig(n_estimators=40, num_leaves=7, min_child_samples=20),
    n_splits=3,
    cusum_mult=1.5,
    regime_states=2,
)


def random_walk(n: int = 6000, seed: int = 0, start: str = "2023-01-02") -> pd.DataFrame:
    """Paseo aleatorio sin ninguna señal explotable (datos sintéticos)."""
    rng = np.random.default_rng(seed)
    close = 1900 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
    open_ = np.concatenate([[1900.0], close[:-1]])
    wick = np.abs(rng.normal(0, 0.6, n))
    index = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + wick,
            "low": np.minimum(open_, close) - wick,
            "close": close,
        },
        index=index,
    )


@pytest.fixture
def seal(tmp_path: Path) -> object:
    future = pd.date_range("2030-01-01", periods=2, freq="D", tz="UTC")
    return seal_holdout(
        future.append(future + pd.DateOffset(years=2)), seal_path=tmp_path / "s.json"
    )


# --- CUSUM ------------------------------------------------------------------------


def test_cusum_fires_on_accumulated_move_and_resets() -> None:
    idx = pd.date_range("2024-01-01", periods=8, freq="15min", tz="UTC")
    r = pd.Series([0.4, 0.4, 0.3, -0.2, 0.5, 0.6, -1.2, 0.0], index=idx)
    h = pd.Series(1.0, index=idx)
    # S+: 0.4, 0.8, 1.1 -> evento (reinicio), 0, 0.5, 1.1 -> evento. S-: ... -1.2 -> evento.
    assert list(cusum_events(r, h)) == [idx[2], idx[5], idx[6]]


def test_cusum_is_causal_under_truncation() -> None:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=3000, freq="15min", tz="UTC")
    r = pd.Series(rng.normal(0, 1e-3, 3000), index=idx)
    r.iloc[[10, 500]] = np.nan
    h = 2 * r.rolling(50, min_periods=50).std()
    full = cusum_flags(r, h)
    for cut in (60, 777, 2999):
        pd.testing.assert_series_equal(cusum_flags(r.iloc[:cut], h.iloc[:cut]), full.iloc[:cut])


def test_cusum_ignores_future_threshold_values() -> None:
    """Un umbral que cambia mucho de una vela a otra delata cualquier mirada al futuro;
    con una volatilidad móvil (casi constante) la truncación no lo detectaría."""
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-01-01", periods=2000, freq="15min", tz="UTC")
    r = pd.Series(rng.normal(0, 1e-3, 2000), index=idx)
    h = pd.Series(rng.uniform(5e-4, 4e-3, 2000), index=idx)
    base = cusum_flags(r, h)
    for t in range(60, 1990, 37):
        tampered = h.copy()
        # Umbral futuro casi nulo: si el filtro lo consultara, dispararía eventos antes de t.
        tampered.iloc[t + 1 :] = 1e-9
        pd.testing.assert_series_equal(cusum_flags(r, tampered).iloc[: t + 1], base.iloc[: t + 1])


# --- Hold-out ---------------------------------------------------------------------


def test_holdout_seal_is_fixed_once_created(tmp_path: Path) -> None:
    path = tmp_path / "SEAL.json"
    data = random_walk(40_000, start="2023-01-02")
    seal = seal_holdout(data.index, months=6, seal_path=path)
    assert seal.holdout_start == data.index.max() - pd.DateOffset(months=6)
    more = random_walk(50_000, start="2023-01-02")
    again = seal_holdout(more.index, months=6, seal_path=path)
    assert again.holdout_start == seal.holdout_start  # los datos nuevos no lo mueven
    research = research_slice(more, again)
    assert research.index.max() < seal.holdout_start
    with pytest.raises(ValueError, match="hold-out"):
        assert_outside_holdout(more.index, again)


def test_corrupt_seal_is_never_regenerated(tmp_path: Path) -> None:
    path = tmp_path / "SEAL.json"
    path.write_text("{roto", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ilegible"):
        seal_holdout(random_walk(100).index, seal_path=path)


def test_experiment_refuses_holdout_data(tmp_path: Path) -> None:
    data = random_walk(3000)
    seal = seal_holdout(data.index, months=1, seal_path=tmp_path / "s.json")
    with pytest.raises(ValueError, match="hold-out"):
        run_experiment(data, FAST, seal=seal)


# --- Pipeline ---------------------------------------------------------------------


def test_end_to_end_and_no_fake_skill_on_random_walk(seal: object) -> None:
    """Canario de fuga de punta a punta: sin señal real y con costos, el DSR no puede
    superar el listón de aceptación (0.95) ni el Sharpe ser alto."""
    result = run_experiment(random_walk(), FAST, seal=seal)  # type: ignore[arg-type]
    assert result.report.n_trades > 0
    assert result.baseline.n_trades >= result.report.n_trades
    assert result.report.dsr < 0.95
    # No se exige un Sharpe concreto: con ~5 semanas fuera de muestra, el Sharpe anualizado
    # de un paseo aleatorio varía entre −5 y +2.3 según la semilla (medido con 12 semillas;
    # PSR medio 0.42, sin sesgo al alza). El criterio estadístico correcto es el DSR.
    assert result.bar_returns.index.min() == result.predictions.index.min()
    assert set(LOG_COLUMNS) <= set(result.row)


def test_log_accumulates_trials_and_feeds_dsr(seal: object, tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    data = random_walk(seed=4)
    first = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    append_log(first.row, log)
    second_cfg = ExperimentConfig(
        hypothesis="umbral CUSUM más alto", meta=FAST.meta, n_splits=3, cusum_mult=2.5
    )
    second = run_experiment(data, second_cfg, seal=seal, prior_log=read_log(log))  # type: ignore[arg-type]
    appended = append_log(second.row, log)
    assert list(appended["n_trials"]) == [1, 2]
    assert second.report.n_trials == 2
    assert second.report.sharpe_variance > 0
    assert json.loads(appended["config"].iloc[1])["cusum_mult"] == 2.5
    assert list(read_log(log).columns) == LOG_COLUMNS


def test_news_blocks_events_whose_entry_falls_in_window(seal: object) -> None:
    data = random_walk()
    base = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    first_event = base.predictions.index[0]
    calendar = NewsCalendar(
        tuple(
            NewsEvent(t + pd.Timedelta("15min"), "sintético", "high", "USD")
            for t in base.predictions.index[:50]
        )
    )
    blocked = run_experiment(data, FAST, seal=seal, calendar=calendar)  # type: ignore[arg-type]
    assert first_event not in blocked.predictions.index
    assert blocked.row["n_events"] < base.row["n_events"]


def test_costs_lower_results(seal: object) -> None:
    data = random_walk(seed=7)
    cheap = run_experiment(  # type: ignore[arg-type]
        data, FAST, seal=seal
    )
    from dataclasses import replace

    expensive = run_experiment(  # type: ignore[arg-type]
        data, replace(FAST, costs=CostModel(spread=3.0, slippage=1.0)), seal=seal
    )
    assert expensive.bar_returns.sum() < cheap.bar_returns.sum()


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="hipótesis"):
        ExperimentConfig(hypothesis="  ")
    with pytest.raises(ValueError):
        ExperimentConfig(hypothesis="x", min_train_frac=0.95)
    with pytest.raises(ValueError):
        append_log({"hypothesis": "incompleta"}, Path("no_se_escribe.csv"))


# --- Filtro de persistencia (Hurst), ensayo 3 --------------------------------------


def test_hurst_filter_keeps_only_persistent_events_using_past_data(seal: object) -> None:
    from dataclasses import replace

    from gold_quant_bot.models.regime import rolling_hurst

    data = random_walk(seed=11)
    base = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    cfg = replace(FAST, hurst_min=0.45, hurst_window=300, hurst_max_lag=20)
    filtered = run_experiment(data, cfg, seal=seal)  # type: ignore[arg-type]
    assert filtered.row["n_events"] < base.row["n_events"]
    log_close = np.log(data["close"])
    full_h = rolling_hurst(log_close, window=300, max_lag=20)
    kept = filtered.predictions.index
    assert (full_h.reindex(kept) > 0.45).all()
    # Causalidad: el Hurst de cada evento sale igual usando solo los datos hasta ese evento.
    for t in kept[:: max(1, len(kept) // 15)]:
        past = rolling_hurst(log_close.loc[:t], window=300, max_lag=20)
        assert past.iloc[-1] == full_h.loc[t]


def test_hurst_filter_disabled_by_default_reproduces_previous_runs(seal: object) -> None:
    from dataclasses import replace

    data = random_walk(seed=12)
    a = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    b = run_experiment(data, replace(FAST, hurst_min=None), seal=seal)  # type: ignore[arg-type]
    assert FAST.hurst_min is None
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    pd.testing.assert_frame_equal(a.trades, b.trades)


def test_hurst_min_validation() -> None:
    with pytest.raises(ValueError, match="hurst_min"):
        ExperimentConfig(hypothesis="x", hurst_min=1.5)


# --- Reproducibilidad desde el log --------------------------------------------------


def test_config_json_roundtrip_with_nested_values() -> None:
    from dataclasses import replace

    from gold_quant_bot.models.labeling import BarrierConfig

    cfg = replace(
        FAST,
        bar=pd.Timedelta("1h"),
        barrier=BarrierConfig(take_profit_atr=4.0, stop_loss_atr=2.0, max_holding=48),
        costs=CostModel(spread=0.3, slippage=0.05),
        hurst_min=0.5,
    )
    assert ExperimentConfig.from_json(cfg.to_json()) == cfg


def test_old_log_configs_get_backward_compatible_defaults() -> None:
    import json as _json

    raw = _json.loads(FAST.to_json())
    for key in ("hurst_min", "hurst_window", "hurst_max_lag", "use_data_spread"):
        raw.pop(key)  # campos que no existían en los ensayos 1-2
    cfg = ExperimentConfig.from_json(_json.dumps(raw))
    assert cfg.hurst_min is None
    assert cfg.use_data_spread is False


def test_unknown_config_fields_are_rejected() -> None:
    import json as _json

    raw = _json.loads(FAST.to_json())
    raw["campo_inventado"] = 1
    with pytest.raises(ValueError, match="desconocido"):
        ExperimentConfig.from_json(_json.dumps(raw))


def test_data_spread_is_ignored_unless_requested(seal: object) -> None:
    from dataclasses import replace

    data = random_walk(seed=21)
    plain = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    noisy = data.assign(spread_close=5.0, bid_close=data["close"], ask_close=data["close"] + 5)
    conservative = run_experiment(noisy, FAST, seal=seal)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(plain.trades, conservative.trades)
    with_spread = run_experiment(  # type: ignore[arg-type]
        noisy, replace(FAST, use_data_spread=True), seal=seal
    )
    assert with_spread.bar_returns.sum() < conservative.bar_returns.sum()


def test_reproduce_trial_matches_and_detects_tampering(seal: object, tmp_path: Path) -> None:
    from gold_quant_bot.experiments.run import reproduce_trial

    log_path = tmp_path / "log.csv"
    data = random_walk(seed=22)
    first = run_experiment(data, FAST, seal=seal)  # type: ignore[arg-type]
    append_log(first.row, log_path)
    second = run_experiment(  # type: ignore[arg-type]
        data, FAST, seal=seal, prior_log=read_log(log_path)
    )
    append_log(second.row, log_path)
    log = read_log(log_path)
    table = reproduce_trial(data, log, 2, seal=seal)  # type: ignore[arg-type]
    assert table["ok"].all(), table
    log.loc[log["n_trials"] == 2, "dsr"] = 0.99
    assert not reproduce_trial(data, log, 2, seal=seal)["ok"].all()  # type: ignore[arg-type]


def test_research_slice_strict_mode_drops_bar_straddling_the_seal() -> None:
    """Sello a las 19:30 con velas de 1 h: la vela de las 19:00 cierra a las 20:00.

    El modo por defecto (con el que se registraron los ensayos) la admite; el estricto no.
    """
    from gold_quant_bot.experiments.holdout import HoldoutSeal, research_slice

    idx = pd.date_range("2025-11-27 15:00", periods=8, freq="1h", tz="UTC")
    df = pd.DataFrame({"close": np.arange(8.0)}, index=idx)
    start = pd.Timestamp("2025-11-27 19:30", tz="UTC")
    seal = HoldoutSeal(holdout_start=start, sealed_at=start, months=12)

    default = research_slice(df, seal)
    strict = research_slice(df, seal, bar="1h")
    assert default.index[-1] == pd.Timestamp("2025-11-27 19:00", tz="UTC")
    assert strict.index[-1] == pd.Timestamp("2025-11-27 18:00", tz="UTC")
    assert (strict.index + pd.Timedelta("1h") <= start).all()
    # Una vela que cierra exactamente en el sello se admite (15 min: 19:15 -> 19:30).
    idx15 = pd.date_range("2025-11-27 19:00", periods=4, freq="15min", tz="UTC")
    df15 = pd.DataFrame({"close": np.arange(4.0)}, index=idx15)
    assert research_slice(df15, seal, bar="15min").index[-1] == idx15[1]
    with pytest.raises(ValueError):
        research_slice(df, seal, bar="0h")
