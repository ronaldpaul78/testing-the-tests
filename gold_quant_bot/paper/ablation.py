"""Estudio de ablación de sesgos sobre el ensayo 4 auditado (diagnóstico metodológico).

No escribe en `experiments/log.csv`, no importa `append_log` y reproduce exactamente
`experiments.run.run_experiment` en la configuración totalmente segura (`R6`).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from gold_quant_bot.backtest.engine import run_backtest, signals_from_predictions
from gold_quant_bot.backtest.metrics import PerformanceReport, evaluate_performance
from gold_quant_bot.data.news_filter import NewsCalendar, NewsFilterConfig, bar_block_mask
from gold_quant_bot.experiments.holdout import HoldoutSeal, assert_outside_holdout
from gold_quant_bot.experiments.run import (
    DATA_SPREAD_COLUMNS,
    LOG_COLUMNS,
    REPRODUCED_METRICS,
    ExperimentConfig,
    primary_side,
)
from gold_quant_bot.features.pipeline import FeatureConfig, build_features
from gold_quant_bot.features.volatility import atr, log_returns
from gold_quant_bot.models.cv import WalkForward, embargo_for
from gold_quant_bot.models.events import cusum_events
from gold_quant_bot.models.labeling import triple_barrier_labels
from gold_quant_bot.models.meta_model import (
    FoldFeatures,
    regime_fold_features,
    walk_forward_meta,
)
from gold_quant_bot.models.regime import filter_regime_probs, fit_regime_hmm, rolling_hurst
from gold_quant_bot.paper.leaky import UnpurgedKFold, hmm_smooth_probs, kalman_rts_trend

LEVER_ORDER: tuple[str, ...] = ("K", "CV", "HF", "HI", "C", "S")
LeverState = Literal["safe", "leaky"]


@dataclass(frozen=True)
class AblationSpec:
    """Especificación congelada de una fila de la tabla de ablación."""

    row_id: str
    levers: dict[str, LeverState]


def build_ablation_specs() -> tuple[AblationSpec, ...]:
    """Devuelve las 12 filas congeladas: camino acumulado R0–R6 y leave-one-out L-K…L-C."""
    specs: list[AblationSpec] = []
    for k in range(len(LEVER_ORDER) + 1):
        levers: dict[str, LeverState] = {
            name: ("safe" if idx < k else "leaky") for idx, name in enumerate(LEVER_ORDER)
        }
        specs.append(AblationSpec(row_id=f"R{k}", levers=levers))

    for name in ("K", "CV", "HF", "HI", "C"):
        levers = dict.fromkeys(LEVER_ORDER, "safe")
        levers[name] = "leaky"
        specs.append(AblationSpec(row_id=f"L-{name}", levers=levers))
    return tuple(specs)


def build_ablation_features(
    ohlc: pd.DataFrame,
    config: FeatureConfig,
    *,
    kalman_leaky: bool,
) -> pd.DataFrame:
    """Construye la matriz de features; con `kalman_leaky=True` sustituye el estado por RTS."""
    features = build_features(ohlc, config)
    if not kalman_leaky:
        return features

    log_close = np.log(ohlc["close"])
    atr_series = atr(ohlc, config.atr_period)
    rts = kalman_rts_trend(
        log_close,
        process_var=config.kalman_process_var,
        obs_var=config.kalman_obs_var,
    )
    out = features.copy()
    out["kf_velocity"] = rts["kf_velocity"]
    # Misma fórmula que `features.pipeline.build_features` con nivel suavizado RTS.
    out["kf_dist_atr"] = (log_close - rts["kf_level"]) / (atr_series / ohlc["close"])
    return out


def make_ablation_fold_features(
    returns: pd.Series,
    *,
    cv_leaky: bool,
    hf_leaky: bool,
    hi_leaky: bool,
    n_states: int = 2,
    seed: int = 0,
) -> FoldFeatures:
    """Genera features de régimen según la combinación de `CV`, `HF` e `HI`."""
    if not cv_leaky and not hf_leaky and not hi_leaky:
        return regime_fold_features(returns, n_states=n_states, seed=seed)

    frame = returns.to_frame("log_ret")
    if hf_leaky:
        full_model = fit_regime_hmm(frame, n_states=n_states, seed=seed)
        full_probs = (
            hmm_smooth_probs(full_model, frame)
            if hi_leaky
            else filter_regime_probs(full_model, frame)
        )

        def build_full(_train_events: pd.DatetimeIndex, _test_start: pd.Timestamp) -> pd.DataFrame:
            return full_probs

        return build_full

    def build_fold(train_events: pd.DatetimeIndex, test_start: pd.Timestamp) -> pd.DataFrame:
        if cv_leaky:
            # `CV` con fuga + `HF` seguro: el HMM solo ve retornos estrictamente < test_start.
            train_slice = frame.loc[frame.index < test_start]
        else:
            if train_events.max() >= test_start:
                raise ValueError("Hay eventos de entrenamiento posteriores al inicio del test")
            train_slice = frame.loc[: train_events.max()]
        model = fit_regime_hmm(train_slice, n_states=n_states, seed=seed)
        return hmm_smooth_probs(model, frame) if hi_leaky else filter_regime_probs(model, frame)

    return build_fold


def _trade_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    series = pd.Series(
        trades["net_ret"].to_numpy(dtype=float), index=pd.DatetimeIndex(trades["t_exit"])
    )
    return series.groupby(level=0).sum()


def _evaluate(
    bar_returns: pd.Series, trades: pd.DataFrame, n_trials: int, sharpe_variance: float
) -> PerformanceReport:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return evaluate_performance(
            bar_returns,
            _trade_series(trades),
            n_trials=n_trials,
            sharpe_variance=sharpe_variance,
        )


def run_ablation_backtest(
    ohlc: pd.DataFrame,
    config: ExperimentConfig,
    *,
    seal: HoldoutSeal,
    prior_log: pd.DataFrame | None,
    eval_start: pd.Timestamp,
    levers: Mapping[str, LeverState],
    calendar: NewsCalendar | None = None,
    news_config: NewsFilterConfig | None = None,
) -> dict[str, Any]:
    """Ejecuta un backtest de ablación y devuelve todas las métricas de la fila."""
    assert_outside_holdout(ohlc.index, seal)
    work_ohlc = ohlc
    if levers["C"] == "safe":
        work_ohlc = work_ohlc.drop(columns=list(DATA_SPREAD_COLUMNS), errors="ignore")
    elif "spread_close" not in work_ohlc.columns:
        raise ValueError("Se requiere la columna `spread_close` para evaluar la palanca C con fuga")

    features = build_ablation_features(
        work_ohlc,
        config.features,
        kalman_leaky=(levers["K"] == "leaky"),
    )
    returns = log_returns(work_ohlc["close"])
    volatility = returns.rolling(config.vol_window, min_periods=config.vol_window).std()
    events = cusum_events(returns, config.cusum_mult * volatility)

    side = primary_side(features, events)
    events = events[side.to_numpy() != 0]
    if config.hurst_min is not None:
        hurst = rolling_hurst(
            np.log(work_ohlc["close"]), window=config.hurst_window, max_lag=config.hurst_max_lag
        )
        at_events = hurst.reindex(events).to_numpy()
        events = events[np.isfinite(at_events) & (at_events > config.hurst_min)]
    if calendar is not None:
        entry_blocked = bar_block_mask(
            events + config.bar, config.bar, calendar, news_config or NewsFilterConfig()
        )
        events = events[~entry_blocked.to_numpy()]
    side = side.reindex(events)

    atr_series = atr(work_ohlc, config.features.atr_period)
    labels = triple_barrier_labels(work_ohlc, events, atr_series, config.barrier, side=side)
    if len(labels) < 100:
        raise ValueError(f"Solo hay {len(labels)} eventos etiquetados: datos insuficientes")

    cv_leaky = levers["CV"] == "leaky"
    splitter: WalkForward | UnpurgedKFold
    if cv_leaky:
        splitter = UnpurgedKFold(n_splits=config.n_splits)
    else:
        splitter = WalkForward(
            n_splits=config.n_splits,
            min_train=int(len(labels) * config.min_train_frac),
            embargo=embargo_for(config.barrier, config.bar),
        )

    fold_features = (
        make_ablation_fold_features(
            returns,
            cv_leaky=cv_leaky,
            hf_leaky=(levers["HF"] == "leaky"),
            hi_leaky=(levers["HI"] == "leaky"),
            n_states=config.regime_states,
            seed=config.meta.seed,
        )
        if config.use_regime
        else None
    )
    predictions = walk_forward_meta(
        features,
        labels,
        splitter,  # type: ignore[arg-type]
        config.meta,
        fold_features,
    )

    first_pred = predictions.index.min()
    if first_pred <= eval_start:
        eval_start_effective = eval_start
        window_matches_reference = True
        eval_predictions = predictions.loc[predictions.index >= eval_start]
    else:
        if levers["K"] != "leaky":
            raise AssertionError(
                f"predictions.index.min() ({first_pred}) posterior a eval_start ({eval_start}) "
                "sin K con fuga"
            )
        eval_start_effective = first_pred
        window_matches_reference = False
        eval_predictions = predictions

    if eval_predictions.empty:
        raise ValueError("No hay predicciones dentro de la ventana de evaluación")

    oos_bars = work_ohlc.loc[eval_start_effective:]
    signals = signals_from_predictions(eval_predictions, side, atr_series, config.barrier)
    result = run_backtest(oos_bars, signals, config.costs, config.barrier.max_holding)
    take_all = eval_predictions.assign(take=True)
    baseline_signals = signals_from_predictions(take_all, side, atr_series, config.barrier)
    baseline = run_backtest(oos_bars, baseline_signals, config.costs, config.barrier.max_holding)

    previous = prior_log if prior_log is not None else pd.DataFrame(columns=LOG_COLUMNS)
    n_trials = len(previous) + 1
    first = _evaluate(result.bar_returns, result.trades, 1, 0.0)
    sharpes = pd.to_numeric(previous.get("sharpe_per_period"), errors="coerce").dropna().tolist()
    sharpes.append(first.sharpe_per_period)
    finite = [s for s in sharpes if np.isfinite(s)]
    variance = float(np.var(finite, ddof=1)) if len(finite) >= 2 else 0.0
    report = _evaluate(result.bar_returns, result.trades, n_trials, variance)
    baseline_report = _evaluate(baseline.bar_returns, baseline.trades, 1, 0.0)

    y_true = eval_predictions["meta_label"].to_numpy(dtype=int)
    auc_oos = (
        float(roc_auc_score(y_true, eval_predictions["prob"].to_numpy(dtype=float)))
        if np.unique(y_true).size >= 2
        else math.nan
    )

    return {
        "n_events": len(labels),
        "n_predictions_in_window": len(eval_predictions),
        "n_trades": report.n_trades,
        "eval_start_effective": eval_start_effective.isoformat(),
        "window_matches_reference": window_matches_reference,
        "sharpe_per_period": report.sharpe_per_period,
        "sharpe_annualized": report.sharpe_annualized,
        "sortino_annualized": report.sortino_annualized,
        "profit_factor": report.profit_factor,
        "total_return": report.total_return,
        "max_drawdown": report.max_drawdown,
        "win_rate": report.win_rate,
        "auc_oos": auc_oos,
        "psr_apparent": first.psr,
        "dsr_real": report.dsr,
        "baseline_sharpe_annualized": baseline_report.sharpe_annualized,
        "baseline_profit_factor": baseline_report.profit_factor,
        "baseline_max_drawdown": baseline_report.max_drawdown,
        "baseline_n_trades": baseline_report.n_trades,
    }


def assemble_row(spec: AblationSpec, metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Combina el identificador y palancas congeladas con las métricas del backtest."""
    return {
        "id": spec.row_id,
        "levers": dict(spec.levers),
        **metrics,
    }


def run_ablation_study(
    ohlc: pd.DataFrame,
    config: ExperimentConfig,
    *,
    seal: HoldoutSeal,
    log: pd.DataFrame,
    reference_trial: int = 4,
    calendar: NewsCalendar | None = None,
    news_config: NewsFilterConfig | None = None,
) -> list[dict[str, Any]]:
    """Ejecuta los 11 backtests congelados y devuelve las 12 filas (`R0`–`R6`, `L-K`…`L-C`)."""
    ref_rows = log.loc[log["n_trials"] == reference_trial]
    if len(ref_rows) != 1:
        raise ValueError(f"El log no contiene exactamente un ensayo n.º {reference_trial}")
    logged = ref_rows.iloc[0]
    eval_start = pd.Timestamp(str(logged["oos_start"])).tz_convert("UTC")
    prior_log = log.loc[log["n_trials"] < reference_trial].reset_index(drop=True)

    specs = build_ablation_specs()
    r5_metrics: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for spec in specs:
        if spec.row_id == "R6" and r5_metrics is not None:
            metrics = r5_metrics
        else:
            metrics = run_ablation_backtest(
                ohlc,
                config,
                seal=seal,
                prior_log=prior_log,
                eval_start=eval_start,
                levers=spec.levers,
                calendar=calendar,
                news_config=news_config,
            )
            if spec.row_id == "R5":
                r5_metrics = metrics
        rows.append(assemble_row(spec, metrics))
    return rows


def verify_r6_reproduction(
    r6_row: Mapping[str, Any],
    logged_row: pd.Series,
    *,
    tolerance: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Comprueba el contrato de reproducción exacta de R6 contra el ensayo registrado."""
    key_map = {
        "psr": "psr_apparent",
        "dsr": "dsr_real",
    }
    checks = [
        *REPRODUCED_METRICS,
        "sharpe_annualized",
        "sortino_annualized",
        "win_rate",
        "baseline_max_drawdown",
    ]
    mismatches: list[str] = []
    for log_key in checks:
        row_key = key_map.get(log_key, log_key)
        expected = float(logged_row[log_key])
        raw_got = r6_row.get(row_key)
        got = math.nan if raw_got is None else float(raw_got)
        both_nan = math.isnan(expected) and math.isnan(got)
        if not (both_nan or abs(expected - got) <= tolerance * max(1.0, abs(expected))):
            mismatches.append(f"{log_key}: esperado={expected!r}, obtenido={got!r}")
    return len(mismatches) == 0, mismatches
