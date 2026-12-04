"""Extractor determinista de todas las cifras del manuscrito (`paper/metrics_summary.json`).

Re-ejecuta los ensayos 1–4 verificando las 9 `REPRODUCED_METRICS` antes de aceptar
ninguna métrica derivada (AUC OOS, CAGR, Calmar, retorno total), importa `run_all`
de `experiments/ensayo5_tsmom_etf.py` sin invocar nunca `main()`, refactoriza el
diagnóstico 2013–2018 vía `run_diagnostic`, audita los datos MT5/ETF estrictamente
tras `research_slice` y consolida las salidas de ablación, referencia de ruido y
suite de mutaciones. Nunca modifica `experiments/log.csv` ni lee el hold-out.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments import diagnostico_2013_2018 as diag_mod
from experiments import ensayo5_tsmom_etf as e5
from gold_quant_bot.backtest.engine import run_backtest, signals_from_predictions
from gold_quant_bot.data.fetcher import load_ohlcv
from gold_quant_bot.data.mt5_history import (
    DATA_HOLE_BY_BAR,
    LEGACY_SERVER_OFFSET_FROM_UTC,
    SERVER_OFFSET_FROM_NEW_YORK,
    SERVER_RULE_SWITCH,
)
from gold_quant_bot.data.total_return import total_return_index
from gold_quant_bot.experiments.criteria import AcceptanceCriteria, sensitivity_drop
from gold_quant_bot.experiments.holdout import (
    DEFAULT_SEAL_PATH,
    HoldoutSeal,
    assert_outside_holdout,
    research_slice,
    seal_holdout,
)
from gold_quant_bot.experiments.run import (
    DATA_SPREAD_COLUMNS,
    DEFAULT_LOG_PATH,
    REPRODUCED_METRICS,
    ExperimentConfig,
    primary_side,
    read_log,
    run_experiment,
)
from gold_quant_bot.features.pipeline import build_features
from gold_quant_bot.features.volatility import atr
from gold_quant_bot.strategies.tsmom import (
    equal_weight_targets,
    first_decision_position,
    rebalance_flags,
    tsmom_targets,
)

SCHEMA_VERSION = "1.0"
CONTRACT_TOLERANCE = 1e-9

CFD_CLASS_ENGLISH: dict[str, str] = {
    "Metales": "Metals",
    "Índices": "Indices",
    "Energía": "Energy",
    "Divisas": "FX",
    "Otras materias primas (informativo)": "Commodities (info)",
}


def sha256_file(path: Path) -> str:
    """Calcula el SHA-256 hexadecimal de un archivo binario."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_repo_path(path: Path, repo_root: Path) -> str:
    resolved = Path(path).resolve()
    root = Path(repo_root).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.name


def _git_last_commit(path: Path, *, repo_root: Path) -> tuple[str, str | None]:
    rel = _relative_repo_path(path, repo_root)
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%H %cI", "--", rel],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    if not out:
        return "untracked", None
    parts = out.split(maxsplit=1)
    commit = parts[0]
    date_iso = parts[1] if len(parts) > 1 else None
    return commit, date_iso


def file_source_record(path: Path, *, repo_root: Path) -> dict[str, Any]:
    """Metadatos de procedencia de un archivo de entrada: ruta relativa, SHA-256 y commit."""
    commit, committed_at = _git_last_commit(path, repo_root=repo_root)
    return {
        "path": _relative_repo_path(path, repo_root),
        "sha256": sha256_file(path),
        "git_commit": commit,
        "committed_at": committed_at,
    }


def _numbers_match(expected: float, actual: float, *, tolerance: float) -> bool:
    both_nan = math.isnan(expected) and math.isnan(actual)
    if both_nan:
        return True
    if math.isnan(expected) or math.isnan(actual):
        return False
    return abs(expected - actual) <= tolerance * max(1.0, abs(expected))


def _verify_trial_log_contract(
    trial_num: int,
    logged: Mapping[str, Any],
    recomputed: Mapping[str, Any],
    keys: tuple[str, ...],
    *,
    tolerance: float,
) -> None:
    mismatches: list[str] = []
    for key in keys:
        exp_val = float(logged[key])
        got_val = float(recomputed[key])
        if not _numbers_match(exp_val, got_val, tolerance=tolerance):
            mismatches.append(f"{key}: log={exp_val!r} != recomputed={got_val!r}")
    if mismatches:
        raise RuntimeError(
            f"Contrato de reproducción incumplido en ensayo {trial_num}: {'; '.join(mismatches)}"
        )


def _trial_config_summary(cfg: ExperimentConfig) -> dict[str, Any]:
    return {
        "bar": str(cfg.bar),
        "cusum_mult": float(cfg.cusum_mult),
        "vol_window": int(cfg.vol_window),
        "take_profit_atr": float(cfg.barrier.take_profit_atr),
        "stop_loss_atr": float(cfg.barrier.stop_loss_atr),
        "max_holding": int(cfg.barrier.max_holding),
        "spread": float(cfg.costs.spread),
        "rollover_spread_mult": float(cfg.costs.rollover_spread_mult),
        "slippage": float(cfg.costs.slippage),
        "commission_rate": float(cfg.costs.commission_rate),
        "use_regime": bool(cfg.use_regime),
        "hurst_min": None if cfg.hurst_min is None else float(cfg.hurst_min),
        "meta_threshold": float(cfg.meta.threshold),
        "meta_seed": int(cfg.meta.seed),
    }


def _compute_auc_oos(predictions: pd.DataFrame) -> float | None:
    y_true = predictions["meta_label"].to_numpy(dtype=int)
    if np.unique(y_true).size < 2:
        return None
    probs = predictions["prob"].to_numpy(dtype=float)
    return float(roc_auc_score(y_true, probs))


STRICT_COMPARISON_METRICS: tuple[str, ...] = (
    "n_events",
    "n_trades",
    "sharpe_per_period",
    "sharpe_annualized",
    "profit_factor",
    "max_drawdown",
    "psr",
    "dsr",
    "baseline_sharpe_annualized",
    "baseline_n_trades",
)
_STRICT_INT_METRICS = frozenset({"n_events", "n_trades", "baseline_n_trades"})
_COST_EXEC_KEYS: tuple[str, ...] = (
    "cost_execution_mean",
    "cost_execution_median",
    "cost_execution_mean_bps",
    "cost_execution_median_bps",
    "cost_execution_total",
    "gross_ret_mean",
    "gross_ret_mean_bps",
)


def _execution_cost_metrics(
    trades: pd.DataFrame | None, *, prefix: str = ""
) -> dict[str, float | None]:
    if trades is None or trades.empty:
        return {f"{prefix}{k}": None for k in _COST_EXEC_KEYS}
    cost_exec = pd.to_numeric(trades["cost_execution"], errors="raise")
    gross = pd.to_numeric(trades["gross_ret"], errors="raise")
    c_mean = float(cost_exec.mean())
    c_med = float(cost_exec.median())
    c_total = float(cost_exec.sum())
    g_mean = float(gross.mean())
    return {
        f"{prefix}cost_execution_mean": c_mean,
        f"{prefix}cost_execution_median": c_med,
        f"{prefix}cost_execution_mean_bps": c_mean * 1e4,
        f"{prefix}cost_execution_median_bps": c_med * 1e4,
        f"{prefix}cost_execution_total": c_total,
        f"{prefix}gross_ret_mean": g_mean,
        f"{prefix}gross_ret_mean_bps": g_mean * 1e4,
    }


def _reconstruct_baseline_trades(
    ohlc: pd.DataFrame,
    cfg: ExperimentConfig,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    work_ohlc = (
        ohlc
        if cfg.use_data_spread
        else ohlc.drop(columns=list(DATA_SPREAD_COLUMNS), errors="ignore")
    )
    features = build_features(work_ohlc, cfg.features)
    atr_series = atr(work_ohlc, cfg.features.atr_period)
    side = primary_side(features, predictions.index)
    take_all = predictions.assign(take=True)
    oos_bars = work_ohlc.loc[predictions.index.min() :]
    baseline_signals = signals_from_predictions(take_all, side, atr_series, cfg.barrier)
    baseline_bt = run_backtest(oos_bars, baseline_signals, cfg.costs, cfg.barrier.max_holding)
    return baseline_bt.trades


def extract_trial5_curves(*, seal_path: Path | None = None) -> pd.DataFrame:
    """Reconstruye las curvas OOS diarias del ensayo 5 vía `ensayo5_tsmom_etf` sin llamar `main`."""
    idx_empty = pd.DatetimeIndex([], tz="UTC")
    seal = (
        seal_holdout(idx_empty)
        if seal_path is None
        else seal_holdout(idx_empty, seal_path=seal_path)
    )
    holdout_start = seal.holdout_start
    o, c, d = e5.load_data(holdout_start)
    if o.index.max() >= holdout_start:
        raise ValueError("Las curvas del ensayo 5 invaden el hold-out")
    tr = pd.DataFrame({t: total_return_index(c[t], d[t]) for t in e5.BASKET})
    targets = tsmom_targets(tr, e5.CANON)
    first = first_decision_position(targets)
    oos = first + 1
    flags = rebalance_flags(tr.index, e5.CANON)
    long_targets = tsmom_targets(tr, dataclasses.replace(e5.CANON, long_only=True))

    columns: dict[str, pd.Series] = {}
    for scenario_name, costs in e5.SCENARIOS.items():
        suffix = "base" if scenario_name == "base" else "conservador"
        strat = e5.backtest(o, c, d, targets, costs)
        signal_base = e5.backtest(o, c, d, long_targets, costs)
        gross_mean = float(strat.gross_exposure.iloc[oos:].mean())
        ew_targets = equal_weight_targets(
            tr.index, e5.BASKET, flags, scale=min(gross_mean, 1.0), start=first
        )
        passive = e5.backtest(o, c, d, ew_targets, costs)
        columns[f"strategy_{suffix}"] = strat.equity.iloc[oos:]
        columns[f"signal_baseline_{suffix}"] = signal_base.equity.iloc[oos:]
        columns[f"passive_{suffix}"] = passive.equity.iloc[oos:]

    curves = pd.DataFrame(columns, index=tr.index[oos:])
    curves.index.name = "timestamp_utc"
    return curves


def extract_trial5_section(
    res: Mapping[str, Any],
    log_df: pd.DataFrame,
    *,
    repo_root: Path,
    manifest_path: Path | None = None,
    tolerance: float = CONTRACT_TOLERANCE,
) -> dict[str, Any]:
    """Extrae el resumen completo del ensayo 5 desde `run_all()` verificando la fila 5 del log."""
    trial5_rows = log_df.loc[pd.to_numeric(log_df["n_trials"]) == e5.TRIAL]
    if len(trial5_rows) != 1:
        raise ValueError("El log no contiene exactamente una fila para el ensayo 5")
    logged = trial5_rows.iloc[0]

    base_sc = res["scenarios"]["base"]
    strat_base = base_sc["reports"]["estrategia"]
    sig_base = base_sc["reports"]["valor_senal"]
    recomputed_row = {
        "n_events": int(base_sc["n_decisions"]),
        "n_trades": int(base_sc["n_trades"]),
        "sharpe_per_period": float(strat_base.sharpe_per_period),
        "sharpe_annualized": float(strat_base.sharpe_annualized),
        "sortino_annualized": float(strat_base.sortino_annualized),
        "max_drawdown": float(strat_base.max_drawdown),
        "psr": float(strat_base.psr),
        "dsr": float(strat_base.dsr),
        "baseline_sharpe_annualized": float(sig_base.sharpe_annualized),
        "baseline_max_drawdown": float(sig_base.max_drawdown),
        "baseline_n_trades": int(base_sc["baseline_trades"]),
    }
    _verify_trial_log_contract(
        5,
        logged,
        recomputed_row,
        (
            "n_events",
            "n_trades",
            "sharpe_per_period",
            "sharpe_annualized",
            "sortino_annualized",
            "max_drawdown",
            "psr",
            "dsr",
            "baseline_sharpe_annualized",
            "baseline_max_drawdown",
            "baseline_n_trades",
        ),
        tolerance=tolerance,
    )

    scenarios_out: dict[str, Any] = {}
    for sc_name, sc in res["scenarios"].items():
        reports_dict: dict[str, Any] = {}
        for r_key in ("estrategia", "valor_senal", "pasiva"):
            rep = sc["reports"][r_key]
            rep_d = rep.to_dict()
            rep_d["cagr_pct"] = None if rep_d["cagr"] is None else float(rep_d["cagr"]) * 100.0
            rep_d["total_return_pct"] = (
                None if rep_d["total_return"] is None else float(rep_d["total_return"]) * 100.0
            )
            rep_d["max_drawdown_pct"] = (
                None if rep_d["max_drawdown"] is None else float(rep_d["max_drawdown"]) * 100.0
            )
            reports_dict[r_key] = rep_d

        sens_list = []
        for label, canon_sr, pert_sr in sc["sensitivity"]:
            cs, ps = float(canon_sr), float(pert_sr)
            drop_pct = ((cs - ps) / cs * 100.0) if cs > 0.0 else None
            sens_list.append(
                {
                    "label": str(label),
                    "canonical_sharpe": cs,
                    "perturbed_sharpe": ps,
                    "drop_pct": drop_pct,
                }
            )

        years_df: pd.DataFrame = sc["years"]
        pos_years = int((years_df["estrategia"] > 0.0).sum()) if len(years_df) else 0
        total_years = len(years_df)
        pos_years_pct = (pos_years / total_years * 100.0) if total_years else 0.0
        drops = [
            sensitivity_drop(float(cs), float(ps)) for _, cs, ps in sc["sensitivity"]
        ]
        worst_drop_pct = (
            float(max(drops) * 100.0) if drops and np.isfinite(max(drops)) else None
        )
        crit = AcceptanceCriteria()
        strat_rep = sc["reports"]["estrategia"]
        sig_rep = sc["reports"]["valor_senal"]
        pas_rep = sc["reports"]["pasiva"]
        maxdd_limit_pct = (1.0 - crit.maxdd_reduction) * float(sig_rep.max_drawdown) * 100.0
        calmar_limit = (
            crit.calmar_multiple * float(sig_rep.calmar)
            if sig_rep.cagr > 0
            else float(sig_rep.calmar)
        )
        cagr_limit_pct = (
            crit.cagr_fraction * float(sig_rep.cagr) * 100.0 if sig_rep.cagr > 0 else 0.0
        )
        criterion_specs: tuple[tuple[str, str, str, float | None, float | None], ...] = (
            (
                "dsr",
                "DSR",
                f"> {crit.dsr_min:.2f}",
                float(strat_rep.dsr),
                float(crit.dsr_min),
            ),
            (
                "sharpe_vs_signal",
                "Sharpe vs signal baseline",
                "Higher",
                float(strat_rep.sharpe_annualized),
                float(sig_rep.sharpe_annualized),
            ),
            (
                "sharpe_vs_passive",
                "Sharpe vs equal-exposure portfolio",
                "Higher",
                float(strat_rep.sharpe_annualized),
                float(pas_rep.sharpe_annualized),
            ),
            (
                "maxdd_vs_signal",
                "MaxDD vs signal baseline",
                f"<= {maxdd_limit_pct:.2f}%",
                float(strat_rep.max_drawdown) * 100.0,
                maxdd_limit_pct,
            ),
            (
                "calmar_vs_signal",
                "Calmar vs signal baseline",
                f">= {calmar_limit:.3f}",
                float(strat_rep.calmar),
                calmar_limit,
            ),
            (
                "cagr_vs_signal",
                "CAGR vs signal baseline",
                f">= {cagr_limit_pct:.2f}% (> 0)",
                float(strat_rep.cagr) * 100.0,
                cagr_limit_pct,
            ),
            (
                "positive_years",
                "Positive OOS years",
                f">= {crit.positive_years_fraction * 100.0:.0f}%",
                pos_years_pct,
                float(crit.positive_years_fraction * 100.0),
            ),
            (
                "sensitivity",
                "Sensitivity max drop",
                f"< {crit.max_sensitivity_drop * 100.0:.0f}%",
                worst_drop_pct,
                float(crit.max_sensitivity_drop * 100.0),
            ),
        )
        checks_list = []
        for idx, ck in enumerate(sc["checks"]):
            if idx < len(criterion_specs):
                cid, label_en, thresh_en, val_num, thresh_num = criterion_specs[idx]
            else:
                cid, label_en, thresh_en, val_num, thresh_num = (
                    f"criterion_{idx}",
                    str(ck.name),
                    str(ck.threshold),
                    None,
                    None,
                )
            checks_list.append(
                {
                    "id": cid,
                    "name": str(ck.name),
                    "label_en": label_en,
                    "value": str(ck.value),
                    "threshold": str(ck.threshold),
                    "threshold_en": thresh_en,
                    "value_num": val_num,
                    "threshold_num": thresh_num,
                    "passed": bool(ck.passed),
                }
            )
        years_list = [
            {
                "year": int(yr),
                "estrategia": float(row["estrategia"]),
                "valor_senal": float(row["valor_senal"]),
                "pasiva": float(row["pasiva"]),
                "estrategia_pct": float(row["estrategia"]) * 100.0,
                "valor_senal_pct": float(row["valor_senal"]) * 100.0,
                "pasiva_pct": float(row["pasiva"]) * 100.0,
            }
            for yr, row in years_df.iterrows()
        ]

        scenarios_out[str(sc_name)] = {
            "reports": reports_dict,
            "checks": checks_list,
            "sensitivity": sens_list,
            "years": years_list,
            "costs": {str(k): float(v) for k, v in sc["costs"].items()},
            "weights_mean": {str(k): float(v) for k, v in sc["weights_mean"].items()},
            "gross_mean": float(sc["gross_mean"]),
            "n_trades": int(sc["n_trades"]),
            "baseline_trades": int(sc["baseline_trades"]),
            "n_decisions": int(sc["n_decisions"]),
            "long_share": float(sc["long_share"]),
            "long_share_pct": float(sc["long_share"]) * 100.0,
        }

    e5_script = repo_root / "experiments" / "ensayo5_tsmom_etf.py"
    sources = [file_source_record(e5_script, repo_root=repo_root)]
    if manifest_path is not None and manifest_path.is_file():
        sources.append(file_source_record(manifest_path, repo_root=repo_root))

    return {
        "source": {"files": sources},
        "basket": list(e5.BASKET),
        "oos_start": pd.Timestamp(res["oos_start"]).isoformat(),
        "oos_end": pd.Timestamp(res["oos_end"]).isoformat(),
        "sessions_oos": int(res["sessions_oos"]),
        "first_decision": pd.Timestamp(res["first_decision"]).isoformat(),
        "variance": float(res["variance"]),
        "dsr_threshold": 0.95,
        "n_trials": int(e5.TRIAL),
        "scenarios": scenarios_out,
    }


def extract_trials_section(
    log_df: pd.DataFrame,
    *,
    xau_15m: pd.DataFrame,
    xau_1h: pd.DataFrame,
    seal: HoldoutSeal,
    trial5_section: Mapping[str, Any],
    repo_root: Path,
    log_path: Path = DEFAULT_LOG_PATH,
    xau_15m_path: Path | None = None,
    xau_1h_path: Path | None = None,
    tolerance: float = CONTRACT_TOLERANCE,
) -> dict[str, Any]:
    """Extrae los ensayos 1–5 re-ejecutando 1–4 sin registro y verificando el contrato de log."""
    assert_outside_holdout(xau_15m.index, seal)
    assert_outside_holdout(xau_1h.index, seal)

    items: list[dict[str, Any]] = []
    numeric_log_cols = (
        "n_events",
        "n_trials",
        "sharpe_per_period",
        "sharpe_annualized",
        "sortino_annualized",
        "profit_factor",
        "max_drawdown",
        "n_trades",
        "win_rate",
        "psr",
        "dsr",
        "baseline_sharpe_annualized",
        "baseline_max_drawdown",
        "baseline_n_trades",
    )

    for trial_num in (1, 2, 3, 4):
        matches = log_df.loc[pd.to_numeric(log_df["n_trials"]) == trial_num]
        if len(matches) != 1:
            raise ValueError(f"El log no contiene exactamente una fila para el ensayo {trial_num}")
        logged = matches.iloc[0]
        cfg = ExperimentConfig.from_json(str(logged["config"]))
        prior = log_df.loc[pd.to_numeric(log_df["n_trials"]) < trial_num].reset_index(drop=True)

        if cfg.bar == pd.Timedelta("15min"):
            ohlc = xau_15m
            tf_label = "15m"
        elif cfg.bar == pd.Timedelta("1h"):
            ohlc = xau_1h
            tf_label = "1h"
        else:
            raise ValueError(f"Temporalidad inesperada en ensayo {trial_num}: {cfg.bar}")

        res = run_experiment(ohlc, cfg, seal=seal, prior_log=prior)
        _verify_trial_log_contract(
            trial_num, logged, res.row, REPRODUCED_METRICS, tolerance=tolerance
        )

        int_cols = ("n_events", "n_trials", "n_trades", "baseline_n_trades")
        log_metrics = {
            k: (int(logged[k]) if k in int_cols else float(logged[k]))
            for k in numeric_log_cols
        }
        log_metrics["max_drawdown_pct"] = float(logged["max_drawdown"]) * 100.0
        log_metrics["win_rate_pct"] = float(logged["win_rate"]) * 100.0
        log_metrics["baseline_max_drawdown_pct"] = float(logged["baseline_max_drawdown"]) * 100.0

        baseline_trades = _reconstruct_baseline_trades(ohlc, cfg, res.predictions)
        if len(baseline_trades) != res.baseline.n_trades:
            raise RuntimeError(
                f"Número de operaciones base inesperado en ensayo {trial_num}: "
                f"{len(baseline_trades)} != {res.baseline.n_trades}"
            )
        recomputed = {
            "auc_oos": _compute_auc_oos(res.predictions),
            "cagr": float(res.report.cagr),
            "cagr_pct": float(res.report.cagr) * 100.0,
            "calmar": float(res.report.calmar),
            "total_return": float(res.report.total_return),
            "total_return_pct": float(res.report.total_return) * 100.0,
            **_execution_cost_metrics(res.trades),
            **_execution_cost_metrics(baseline_trades, prefix="baseline_"),
        }
        baseline = {
            "sharpe_annualized": float(res.baseline.sharpe_annualized),
            "max_drawdown": float(res.baseline.max_drawdown),
            "max_drawdown_pct": float(res.baseline.max_drawdown) * 100.0,
            "n_trades": int(res.baseline.n_trades),
            "cagr": float(res.baseline.cagr),
            "cagr_pct": float(res.baseline.cagr) * 100.0,
            "calmar": float(res.baseline.calmar),
            "total_return": float(res.baseline.total_return),
            "total_return_pct": float(res.baseline.total_return) * 100.0,
        }
        items.append(
            {
                "n_trials": trial_num,
                "timeframe": tf_label,
                "hypothesis": str(logged["hypothesis"]),
                "data_start": str(logged["data_start"]),
                "data_end": str(logged["data_end"]),
                "oos_start": str(logged["oos_start"]),
                "config_summary": _trial_config_summary(cfg),
                "log_metrics": log_metrics,
                "recomputed_metrics": recomputed,
                "baseline": baseline,
            }
        )

    # Ensayo 5 enlazado con la fila 5 y los reportes del escenario base de trial5.
    matches5 = log_df.loc[pd.to_numeric(log_df["n_trials"]) == 5]
    if len(matches5) != 1:
        raise ValueError("El log no contiene exactamente una fila para el ensayo 5")
    logged5 = matches5.iloc[0]
    base_reports = trial5_section["scenarios"]["base"]["reports"]
    strat5 = base_reports["estrategia"]
    sig5 = base_reports["valor_senal"]
    raw_cfg5 = json.loads(str(logged5["config"]))

    log5_metrics: dict[str, Any] = {}
    for k in numeric_log_cols:
        val = logged5[k]
        if k in ("n_events", "n_trials", "n_trades", "baseline_n_trades"):
            log5_metrics[k] = int(val)
        else:
            fval = float(val)
            log5_metrics[k] = None if not math.isfinite(fval) else fval
    log5_metrics["max_drawdown_pct"] = float(logged5["max_drawdown"]) * 100.0
    log5_metrics["win_rate_pct"] = None
    log5_metrics["baseline_max_drawdown_pct"] = float(logged5["baseline_max_drawdown"]) * 100.0

    items.append(
        {
            "n_trials": 5,
            "timeframe": "1d",
            "hypothesis": str(logged5["hypothesis"]),
            "data_start": str(logged5["data_start"]),
            "data_end": str(logged5["data_end"]),
            "oos_start": str(logged5["oos_start"]),
            "config_summary": {
                "pipeline": raw_cfg5.get("pipeline"),
                "basket": raw_cfg5.get("basket"),
                "spec": raw_cfg5.get("spec"),
                "base_costs": raw_cfg5.get("scenarios", {}).get("base"),
            },
            "log_metrics": log5_metrics,
            "recomputed_metrics": {
                "auc_oos": None,
                "cagr": strat5["cagr"],
                "cagr_pct": strat5["cagr_pct"],
                "calmar": strat5["calmar"],
                "total_return": strat5["total_return"],
                "total_return_pct": strat5["total_return_pct"],
                **_execution_cost_metrics(None),
                **_execution_cost_metrics(None, prefix="baseline_"),
            },
            "baseline": {
                "sharpe_annualized": sig5["sharpe_annualized"],
                "max_drawdown": sig5["max_drawdown"],
                "max_drawdown_pct": sig5["max_drawdown_pct"],
                "n_trades": int(logged5["baseline_n_trades"]),
                "cagr": sig5["cagr"],
                "cagr_pct": sig5["cagr_pct"],
                "calmar": sig5["calmar"],
                "total_return": sig5["total_return"],
                "total_return_pct": sig5["total_return_pct"],
            },
        }
    )

    sources = [file_source_record(log_path, repo_root=repo_root)]
    for opt_path in (xau_15m_path, xau_1h_path):
        if opt_path is not None and opt_path.is_file():
            sources.append(file_source_record(opt_path, repo_root=repo_root))
    return {"source": {"files": sources}, "items": items}


def extract_diagnostic_section(
    ohlc_1h: pd.DataFrame,
    *,
    seal: HoldoutSeal,
    xau_1h_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Ejecuta `diagnostico_2013_2018.run_diagnostic` tras validar `research_slice`."""
    sliced = research_slice(ohlc_1h, seal)
    assert_outside_holdout(sliced.index, seal)
    diag = diag_mod.run_diagnostic(sliced)
    return {
        "source": {
            "files": [
                file_source_record(
                    repo_root / "experiments" / "diagnostico_2013_2018.py", repo_root=repo_root
                ),
                file_source_record(xau_1h_path, repo_root=repo_root),
            ]
        },
        **diag,
        "hit_rate_kalman_pct": float(diag["hit_rate_kalman"]) * 100.0,
        "hit_rate_always_long_pct": float(diag["hit_rate_always_long"]) * 100.0,
    }


def extract_data_audit_section(
    datasets: Mapping[str, tuple[pd.DataFrame, Path]],
    etf_audit: Mapping[str, Any],
    *,
    seal: HoldoutSeal,
    repo_root: Path,
) -> dict[str, Any]:
    """Calcula estadísticas de cada serie XAU tras `research_slice` más resumen de épocas MT5."""
    xau_out: dict[str, Any] = {}
    sources: list[dict[str, Any]] = []

    for tf, (df_full, path) in datasets.items():
        sliced = research_slice(df_full, seal)
        assert_outside_holdout(sliced.index, seal)
        if sliced.empty:
            raise ValueError(f"Sin datos tras `research_slice` para XAU {tf}")
        valid = sliced.dropna(subset=["close"])
        threshold = DATA_HOLE_BY_BAR[tf]
        gaps = valid.index.to_series().diff().dropna()
        long_gaps = gaps[gaps > threshold]
        holes = [
            {
                "start": (ts - gap).isoformat(),
                "end": ts.isoformat(),
                "duration_days": round(gap.total_seconds() / 86400.0, 2),
                "duration_hours": round(gap.total_seconds() / 3600.0, 2),
            }
            for ts, gap in long_gaps.items()
        ]
        max_ts = gaps.idxmax()
        max_gap = gaps.loc[max_ts]
        xau_out[tf] = {
            "n_bars_total": len(sliced),
            "n_hole_markers": int(sliced["close"].isna().sum()),
            "n_bars_valid": len(valid),
            "start": valid.index.min().isoformat(),
            "start_date": valid.index.min().date().isoformat(),
            "end": valid.index.max().isoformat(),
            "end_date": valid.index.max().date().isoformat(),
            "hole_threshold_days": float(threshold.total_seconds() / 86400.0),
            "hole_threshold_hours": float(threshold.total_seconds() / 3600.0),
            "n_holes": len(holes),
            "holes": holes,
            "longest_hole": {
                "start": (max_ts - max_gap).isoformat(),
                "start_date": (max_ts - max_gap).date().isoformat(),
                "end": max_ts.isoformat(),
                "end_date": max_ts.date().isoformat(),
                "duration_days": float(max_gap.total_seconds() / 86400.0),
                "duration_hours": float(max_gap.total_seconds() / 3600.0),
            },
        }
        sources.append(file_source_record(path, repo_root=repo_root))

    sources.append(
        file_source_record(
            repo_root / "gold_quant_bot" / "data" / "mt5_history.py", repo_root=repo_root
        )
    )
    legacy_hours = float(LEGACY_SERVER_OFFSET_FROM_UTC.total_seconds() / 3600.0)
    modern_hours = float(SERVER_OFFSET_FROM_NEW_YORK.total_seconds() / 3600.0)
    return {
        "source": {"files": sources},
        "xau": xau_out,
        "mt5_epochs": {
            "server_rule_switch": SERVER_RULE_SWITCH.isoformat(),
            "server_rule_switch_date": SERVER_RULE_SWITCH.date().isoformat(),
            "legacy_utc_offset_hours": legacy_hours,
            "modern_ny_offset_hours": modern_hours,
            "hole_thresholds_hours": {
                tf: float(td.total_seconds() / 3600.0) for tf, td in DATA_HOLE_BY_BAR.items()
            },
        },
        "etf_summary": {
            "n_etfs": len(etf_audit["rows"]),
            "min_sessions_2014": int(min(r["sesiones_2014"] for r in etf_audit["rows"])),
            "max_sessions_2014": int(max(r["sesiones_2014"] for r in etf_audit["rows"])),
            "min_sessions_per_year": int(min(r["min_sesiones_anio"] for r in etf_audit["rows"])),
            "nasdaq_days": int(min(r["nasdaq_dias"] for r in etf_audit["rows"])),
            "nasdaq_match_pct_min": float(
                min(r["nasdaq_coinciden_pct"] for r in etf_audit["rows"])
            ),
            "nasdaq_match_pct_max": float(
                max(r["nasdaq_coinciden_pct"] for r in etf_audit["rows"])
            ),
            "window_start_2014": "2014-01-01",
            "window_end_etf": str(max(r["fin"] for r in etf_audit["rows"])),
        },
    }


def extract_cfd_carry_section(
    csv_path: Path,
    *,
    repo_root: Path,
    snapshot_date: str | None = None,
    snapshot_commit: str | None = None,
) -> dict[str, Any]:
    """Agrupa `auditoria_multiactivo_mt5.csv` por clase con fecha de foto Git."""
    df = pd.read_csv(csv_path)
    git_commit, git_date_iso = _git_last_commit(csv_path, repo_root=repo_root)
    eff_commit = snapshot_commit or git_commit
    if snapshot_date is not None:
        eff_date = snapshot_date
    elif git_date_iso is not None:
        eff_date = git_date_iso[:10]
    else:
        eff_date = "unknown"

    classes_order = list(dict.fromkeys(str(c) for c in df["clase"]))
    by_class: list[dict[str, Any]] = []
    for cls_name in classes_order:
        sub = df.loc[df["clase"] == cls_name]
        sl = pd.to_numeric(sub["swap_largo_anual"], errors="coerce") * 100.0
        ss = pd.to_numeric(sub["swap_corto_anual"], errors="coerce") * 100.0
        sp = pd.to_numeric(sub["spread_bps"], errors="coerce")
        by_class.append(
            {
                "class_raw": cls_name,
                "class_en": CFD_CLASS_ENGLISH.get(cls_name, cls_name),
                "n_symbols": len(sub),
                "operable_count": int(sub["operable"].astype(bool).sum()),
                "spread_bps_median": float(sp.median()),
                "spread_bps_min": float(sp.min()),
                "spread_bps_max": float(sp.max()),
                "swap_long_pct_median": float(sl.median()),
                "swap_long_pct_min": float(sl.min()),
                "swap_long_pct_max": float(sl.max()),
                "swap_short_pct_median": float(ss.median()),
                "swap_short_pct_min": float(ss.min()),
                "swap_short_pct_max": float(ss.max()),
            }
        )

    all_sl = pd.to_numeric(df["swap_largo_anual"], errors="coerce") * 100.0
    all_ss = pd.to_numeric(df["swap_corto_anual"], errors="coerce") * 100.0
    all_sp = pd.to_numeric(df["spread_bps"], errors="coerce")
    totals = {
        "n_symbols": len(df),
        "operable_count": int(df["operable"].astype(bool).sum()),
        "spread_bps_median": float(all_sp.median()),
        "spread_bps_min": float(all_sp.min()),
        "spread_bps_max": float(all_sp.max()),
        "swap_long_pct_median": float(all_sl.median()),
        "swap_long_pct_min": float(all_sl.min()),
        "swap_long_pct_max": float(all_sl.max()),
        "swap_short_pct_median": float(all_ss.median()),
        "swap_short_pct_min": float(all_ss.min()),
        "swap_short_pct_max": float(all_ss.max()),
    }

    return {
        "source": {"files": [file_source_record(csv_path, repo_root=repo_root)]},
        "snapshot_date": eff_date,
        "snapshot_committed_at": git_date_iso,
        "snapshot_commit": eff_commit,
        "snapshot_note": "Single-date snapshot from MT5 symbol_info commit.",
        "n_symbols": len(df),
        "by_class": by_class,
        "totals": totals,
    }


def extract_etf_audit_section(
    csv_path: Path,
    corr_path: Path,
    gran_path: Path,
    manifest_path: Path,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Carga los resultados de auditoría de ETFs desde sus CSV y manifiesto SHA-256."""
    etf_df = pd.read_csv(csv_path)
    corr_df = pd.read_csv(corr_path, index_col=0)
    gran_df = pd.read_csv(gran_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    rows = [
        {
            "etf": str(r["etf"]),
            "inicio": str(r["inicio"]),
            "fin": str(r["fin"]),
            "sesiones_2014": int(r["sesiones_2014"]),
            "min_sesiones_anio": int(r["min_sesiones_anio"]),
            "huecos_gt_4d": str(r["huecos_>4d"]),
            "filas_nan": int(r["filas_nan"]),
            "velas_incoherentes": int(r["velas_incoherentes"]),
            "dividendos_2014": int(r["dividendos_2014"]),
            "div_por_anio": float(r["div_por_anio"]),
            "dif_ret_tr_vs_adj_mediana_bps": float(r["dif_ret_tr_vs_adj_mediana_bps"]),
            "dif_ret_tr_vs_adj_max_bps": float(r["dif_ret_tr_vs_adj_max_bps"]),
            "truncamiento_exacto": bool(r["truncamiento_exacto"]),
            "nasdaq_dias": int(r["nasdaq_dias"]),
            "nasdaq_coinciden_pct": float(r["nasdaq_coinciden_pct"]),
            "nasdaq_max_dif": float(r["nasdaq_max_dif"]),
            "split_en_cruce": bool(r["split_en_cruce"]),
        }
        for _, r in etf_df.iterrows()
    ]
    corr_dict = {
        str(idx): {str(col): float(val) for col, val in row.items()}
        for idx, row in corr_df.iterrows()
    }
    gran_list = [
        {
            "n_assets": int(r["N"]),
            "etf": str(r["etf"]),
            "precio": float(r["precio"]),
            "max_por_activo": int(r["max_por_activo"]),
            "acciones_max": float(r["acciones_max"]),
            "error_redondeo_pct_max": float(r["error_redondeo_pct_max"]),
        }
        for _, r in gran_df.iterrows()
    ]
    manifest_sha256 = {str(k): str(v["sha256"]) for k, v in manifest.items()}

    return {
        "source": {
            "files": [
                file_source_record(csv_path, repo_root=repo_root),
                file_source_record(corr_path, repo_root=repo_root),
                file_source_record(gran_path, repo_root=repo_root),
                file_source_record(manifest_path, repo_root=repo_root),
            ]
        },
        "rows": rows,
        "correlations": corr_dict,
        "granularity": gran_list,
        "manifest_sha256": manifest_sha256,
    }


def extract_ablation_sections(
    ablation_path: Path,
    noise_path: Path,
    *,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Lee `ablation_results.json` y `ablation_noise_floor.json` verificando SHA-256 mutuo."""
    abl_sha = sha256_file(ablation_path)
    abl_json = json.loads(Path(ablation_path).read_text(encoding="utf-8"))
    noise_json = json.loads(Path(noise_path).read_text(encoding="utf-8"))

    expected_sha = str(noise_json["meta"].get("ablation_results_sha256", ""))
    if expected_sha != abl_sha:
        raise ValueError(
            f"SHA-256 de ablation_results.json ({abl_sha}) != registrado en ruido ({expected_sha})"
        )

    by_id = {str(r["id"]): r for r in abl_json["rows"]}
    r6 = by_id["R6"]
    r6_sharpe = float(r6["sharpe_annualized"])
    r6_auc = float(r6["auc_oos"])

    enriched_rows: list[dict[str, Any]] = []
    for row in abl_json["rows"]:
        enriched = dict(row)
        enriched["max_drawdown_pct"] = float(row["max_drawdown"]) * 100.0
        enriched["win_rate_pct"] = float(row["win_rate"]) * 100.0
        enriched["delta_sharpe_vs_r6"] = float(row["sharpe_annualized"]) - r6_sharpe
        enriched["delta_auc_vs_r6"] = float(row["auc_oos"]) - r6_auc
        enriched_rows.append(enriched)

    ablation_section = {
        "source": {"files": [file_source_record(ablation_path, repo_root=repo_root)]},
        "meta": abl_json["meta"],
        "rows": enriched_rows,
        "path_ids": ["R0", "R1", "R2", "R3", "R4", "R5", "R6"],
        "loo_ids": ["R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C"],
    }

    r6_runs = [r for r in noise_json["runs"] if r["id"] == "R6"]
    max_r6_run = max(r6_runs, key=lambda r: float(r["dsr_real"]))
    noise_section = {
        "source": {"files": [file_source_record(noise_path, repo_root=repo_root)]},
        "meta": noise_json["meta"],
        "summary": noise_json["summary"],
        "r6_distribution": noise_json["r6_distribution"],
        "r6_dsr_max": float(max_r6_run["dsr_real"]),
        "r6_dsr_max_seed": int(max_r6_run["seed"]),
        "n_seeds": len(noise_json["meta"]["seeds"]),
    }
    return ablation_section, noise_section


def extract_mutations_section(
    mutation_path: Path,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Extrae resumen y totales de `paper/data/mutation_results.json`."""
    mut_json = json.loads(Path(mutation_path).read_text(encoding="utf-8"))
    survived_ids = [m["id"] for m in mut_json["mutants"] if m["status"] == "survived"]
    summary = json.loads(json.dumps(mut_json["summary"]))
    totals = summary["totals"]
    totals["non_equivalent_total"] = int(totals["total"]) - int(totals["equivalent"])
    return {
        "source": {"files": [file_source_record(mutation_path, repo_root=repo_root)]},
        "meta": mut_json["meta"],
        "summary": summary,
        "survived_ids": survived_ids,
    }


def extract_holdout_boundary_section(
    raw_datasets: Mapping[str, pd.DataFrame],
    *,
    seal: HoldoutSeal,
    trial5_oos_end: str,
    log_df: pd.DataFrame,
    xau_paths: Mapping[str, Path] | None = None,
    log_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Declara el comportamiento exacto en la frontera del hold-out y el impacto en el ensayo 4."""
    xau_bar_specs: tuple[tuple[str, pd.Timedelta], ...] = (
        ("15m", pd.Timedelta("15min")),
        ("1h", pd.Timedelta("1h")),
        ("1d", pd.Timedelta("1D")),
    )
    xau_boundary: dict[str, Any] = {}
    for tf, bar_td in xau_bar_specs:
        raw = raw_datasets[tf]
        default_df = research_slice(raw, seal)
        assert_outside_holdout(default_df.index, seal)
        strict_df = research_slice(raw, seal, bar=bar_td)
        if default_df.empty or strict_df.empty:
            raise ValueError(f"Sin datos válidos en frontera del hold-out para XAU {tf}")

        def_last_open = default_df.index.max()
        def_last_close = def_last_open + bar_td
        straddling_mask = (default_df.index + bar_td) > seal.holdout_start
        straddling_open = [ts.isoformat() for ts in default_df.index[straddling_mask]]
        mins_after = max(
            0.0, float((def_last_close - seal.holdout_start).total_seconds() / 60.0)
        )

        strict_last_open = strict_df.index.max()
        strict_last_close = strict_last_open + bar_td
        xau_boundary[tf] = {
            "bar_duration": str(bar_td),
            "default_slice": {
                "n_bars_total": len(default_df),
                "last_bar_open": def_last_open.isoformat(),
                "last_bar_close": def_last_close.isoformat(),
                "minutes_after_seal": mins_after,
                "straddling_bars_count": len(straddling_open),
                "straddling_bars_open": straddling_open,
            },
            "strict_slice": {
                "n_bars_total": len(strict_df),
                "last_bar_open": strict_last_open.isoformat(),
                "last_bar_close": strict_last_close.isoformat(),
            },
        }

    ny_tz = ZoneInfo("America/New_York")
    t5_end = pd.Timestamp(trial5_oos_end)
    t5_end = t5_end.tz_localize("UTC") if t5_end.tzinfo is None else t5_end.tz_convert("UTC")
    last_date_ny = t5_end.tz_convert(ny_tz).date()
    close_ny = pd.Timestamp(
        year=last_date_ny.year,
        month=last_date_ny.month,
        day=last_date_ny.day,
        hour=16,
        minute=0,
        tz=ny_tz,
    )
    close_utc = close_ny.tz_convert("UTC")
    if close_utc >= seal.holdout_start:
        raise ValueError(
            f"El cierre de ETFs del ensayo 5 ({close_utc.isoformat()}) alcanza o supera el sello"
        )
    minutes_before = float((seal.holdout_start - close_utc).total_seconds() / 60.0)

    matches4 = log_df.loc[pd.to_numeric(log_df["n_trials"]) == 4]
    if len(matches4) != 1:
        raise ValueError("El log no contiene exactamente una fila para el ensayo 4")
    logged4 = matches4.iloc[0]
    prior3 = log_df.loc[pd.to_numeric(log_df["n_trials"]) < 4].reset_index(drop=True)
    cfg4 = ExperimentConfig.from_json(str(logged4["config"]))

    def_1h = research_slice(raw_datasets["1h"], seal)
    strict_1h = research_slice(raw_datasets["1h"], seal, bar="1h")
    removed_idx = def_1h.index.difference(strict_1h.index)
    res_strict = run_experiment(strict_1h, cfg4, seal=seal, prior_log=prior3)

    metrics_cmp: dict[str, dict[str, Any]] = {}
    for key in STRICT_COMPARISON_METRICS:
        if key in _STRICT_INT_METRICS:
            log_v: int | float = int(logged4[key])
            strict_v: int | float = int(res_strict.row[key])
            delta_v: int | float = strict_v - log_v
        else:
            log_v = float(logged4[key])
            strict_v = float(res_strict.row[key])
            delta_v = strict_v - log_v
        metrics_cmp[key] = {"logged": log_v, "strict": strict_v, "delta": delta_v}

    sources: list[dict[str, Any]] = []
    if repo_root is not None:
        if log_path is not None and log_path.is_file():
            sources.append(file_source_record(log_path, repo_root=repo_root))
        if xau_paths is not None:
            for tf in ("15m", "1h", "1d"):
                p = xau_paths.get(tf)
                if p is not None and p.is_file():
                    sources.append(file_source_record(p, repo_root=repo_root))

    out: dict[str, Any] = {
        "holdout_start": seal.holdout_start.isoformat(),
        "xau": xau_boundary,
        "trial5_etf": {
            "last_session_date": last_date_ny.isoformat(),
            "last_session_bar_timestamp_utc": t5_end.isoformat(),
            "last_session_close_ny": close_ny.isoformat(),
            "last_session_close_utc": close_utc.isoformat(),
            "minutes_before_seal": minutes_before,
            "strictly_before_seal": True,
        },
        "trial4_strict_comparison": {
            "removed_bars_count": len(removed_idx),
            "removed_bars_open": [ts.isoformat() for ts in removed_idx],
            "metrics": metrics_cmp,
            "note": (
                "Diagnostic only: strict end-of-bar slicing (research_slice(..., bar='1h')) "
                "excludes boundary bars closing after the hold-out seal without registering "
                "to experiments/log.csv; does not replace registered Trial 4."
            ),
        },
    }
    if sources:
        out["source"] = {"files": sources}
    return out


def build_metrics_summary(
    *,
    repo_root: Path,
    xau_15m_path: Path,
    xau_1h_path: Path,
    xau_1d_path: Path,
    log_path: Path = DEFAULT_LOG_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
    ablation_path: Path = Path("paper/data/ablation_results.json"),
    noise_path: Path = Path("paper/data/ablation_noise_floor.json"),
    mutation_path: Path = Path("paper/data/mutation_results.json"),
    cfd_csv_path: Path = Path("experiments/auditoria_multiactivo_mt5.csv"),
    etf_csv_path: Path = Path("experiments/auditoria_etfs.csv"),
    etf_corr_path: Path = Path("experiments/auditoria_etfs_correlaciones.csv"),
    etf_gran_path: Path = Path("experiments/auditoria_etfs_granularidad.csv"),
    etf_manifest_path: Path = Path("experiments/auditoria_etfs_manifest.json"),
    trial5_runner: Callable[[], Mapping[str, Any]] | None = None,
    trial5_curves_fn: Callable[[], pd.DataFrame] | None = None,
    tolerance: float = CONTRACT_TOLERANCE,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Orquesta todas las secciones del manuscrito sin escribir en el log ni tocar el hold-out."""
    root = Path(repo_root).resolve()

    def _res(p: Path) -> Path:
        return p if p.is_absolute() else root / p

    log_resolved = _res(log_path)
    seal_resolved = _res(seal_path)
    log_sha_before = sha256_file(log_resolved)
    log_df = read_log(log_resolved)

    xau_15m_p = _res(xau_15m_path)
    xau_1h_p = _res(xau_1h_path)
    xau_1d_p = _res(xau_1d_path)
    df_15m_full = load_ohlcv(xau_15m_p)
    df_1h_full = load_ohlcv(xau_1h_p)
    df_1d_full = load_ohlcv(xau_1d_p)

    seal = seal_holdout(df_1h_full.index, seal_path=seal_resolved)
    df_15m = research_slice(df_15m_full, seal)
    df_1h = research_slice(df_1h_full, seal)
    df_1d = research_slice(df_1d_full, seal)

    t5_res = trial5_runner() if trial5_runner is not None else e5.run_all()
    curves_df = (
        trial5_curves_fn()
        if trial5_curves_fn is not None
        else extract_trial5_curves(seal_path=seal_resolved)
    )
    etf_manifest_p = _res(etf_manifest_path)
    trial5_section = extract_trial5_section(
        t5_res,
        log_df,
        repo_root=root,
        manifest_path=etf_manifest_p,
        tolerance=tolerance,
    )
    trials_section = extract_trials_section(
        log_df,
        xau_15m=df_15m,
        xau_1h=df_1h,
        seal=seal,
        trial5_section=trial5_section,
        repo_root=root,
        log_path=log_resolved,
        xau_15m_path=xau_15m_p,
        xau_1h_path=xau_1h_p,
        tolerance=tolerance,
    )
    diagnostic_section = extract_diagnostic_section(
        df_1h, seal=seal, xau_1h_path=xau_1h_p, repo_root=root
    )
    etf_audit_section = extract_etf_audit_section(
        _res(etf_csv_path),
        _res(etf_corr_path),
        _res(etf_gran_path),
        etf_manifest_p,
        repo_root=root,
    )
    data_audit_section = extract_data_audit_section(
        {"15m": (df_15m, xau_15m_p), "1h": (df_1h, xau_1h_p), "1d": (df_1d, xau_1d_p)},
        etf_audit_section,
        seal=seal,
        repo_root=root,
    )
    cfd_carry_section = extract_cfd_carry_section(_res(cfd_csv_path), repo_root=root)
    ablation_section, noise_section = extract_ablation_sections(
        _res(ablation_path), _res(noise_path), repo_root=root
    )
    mutations_section = extract_mutations_section(_res(mutation_path), repo_root=root)
    holdout_boundary_section = extract_holdout_boundary_section(
        {"15m": df_15m_full, "1h": df_1h_full, "1d": df_1d_full},
        seal=seal,
        trial5_oos_end=str(trial5_section["oos_end"]),
        log_df=log_df,
        xau_paths={"15m": xau_15m_p, "1h": xau_1h_p, "1d": xau_1d_p},
        log_path=log_resolved,
        repo_root=root,
    )

    log_sha_after = sha256_file(log_resolved)
    if log_sha_before != log_sha_after:
        raise RuntimeError("El SHA-256 de experiments/log.csv cambió durante la extracción")

    payload: dict[str, Any] = {
        "meta": {
            "schema_version": SCHEMA_VERSION,
            "seal_holdout_start": seal.holdout_start.isoformat(),
            "seal_holdout_date": seal.holdout_start.date().isoformat(),
            "seal_sealed_at": seal.sealed_at.isoformat(),
            "log_sha256_before": log_sha_before,
            "log_sha256_after": log_sha_after,
            "contract_tolerance": tolerance,
        },
        "trials": trials_section,
        "trial5": trial5_section,
        "diagnostic": diagnostic_section,
        "data_audit": data_audit_section,
        "cfd_carry": cfd_carry_section,
        "etf_audit": etf_audit_section,
        "ablation": ablation_section,
        "noise_floor": noise_section,
        "mutations": mutations_section,
        "holdout_boundary": holdout_boundary_section,
    }
    return payload, curves_df
