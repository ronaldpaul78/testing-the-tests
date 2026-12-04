"""Referencia de ruido por semillas para la ablación de sesgos (Bloque 1c).

Caracterización metodológica del ensayo 4 ya registrado y de las 12 filas congeladas
del estudio de ablación (`s = 0..19`). No es un ensayo nuevo ni selecciona semillas.
"""

from __future__ import annotations

import dataclasses
import math
import multiprocessing
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from gold_quant_bot.data.news_filter import NewsCalendar, NewsFilterConfig
from gold_quant_bot.experiments.holdout import HoldoutSeal
from gold_quant_bot.experiments.run import ExperimentConfig
from gold_quant_bot.paper.ablation import build_ablation_specs, run_ablation_study

DEFAULT_SEEDS: tuple[int, ...] = tuple(range(20))
ANALYZED_METRICS: tuple[str, str] = ("sharpe_annualized", "auc_oos")
QUANTILE_METHOD = "linear"
MIN_DISTINGUISHABLE_SIGNS = 18
BONFERRONI_TESTS = 20
DECISION_RULE_TEXT = (
    "Paired difference Delta_X(s) = metric_X(s) - metric_R6(s) over seeds s=0..19; "
    "ties (Delta == 0) removed and counted; exact two-sided binomial sign test "
    "(p = 0.5 on non-ties); distinguishable iff max(n_pos, n_neg) >= 18 "
    "(p_sign <= 4.02e-4 < Bonferroni alpha = 0.05/20 = 0.0025). "
    "R5 shares R6 backtest (Delta = 0, not contrasted)."
)

_WORKER_CONTEXT: dict[str, Any] = {}


def _init_worker(
    ohlc: pd.DataFrame,
    config: ExperimentConfig,
    seal: HoldoutSeal,
    log: pd.DataFrame,
    reference_trial: int,
    calendar: NewsCalendar | None,
    news_config: NewsFilterConfig | None,
) -> None:
    """Inicializa el contexto de solo lectura una vez por proceso hijo."""
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "ohlc": ohlc,
            "config": config,
            "seal": seal,
            "log": log,
            "reference_trial": reference_trial,
            "calendar": calendar,
            "news_config": news_config,
        }
    )


def with_seed(config: ExperimentConfig, seed: int) -> ExperimentConfig:
    """Devuelve una copia de `config` cambiando únicamente `meta.seed`."""
    return dataclasses.replace(config, meta=dataclasses.replace(config.meta, seed=int(seed)))


def _run_seed_worker(seed: int) -> tuple[int, list[dict[str, Any]]]:
    """Ejecuta las 12 filas de ablación para una semilla dentro de un worker spawn."""
    ctx = _WORKER_CONTEXT
    seeded_cfg = with_seed(ctx["config"], seed)
    rows = run_ablation_study(
        ctx["ohlc"],
        seeded_cfg,
        seal=ctx["seal"],
        log=ctx["log"],
        reference_trial=ctx["reference_trial"],
        calendar=ctx["calendar"],
        news_config=ctx["news_config"],
    )
    return int(seed), rows


def exact_binomial_two_sided_pvalue(n_pos: int, n_neg: int) -> float:
    """P-valor bilateral exacto del test de signos (binomial p=0.5) sin redondeos externos."""
    if n_pos < 0 or n_neg < 0:
        raise ValueError("n_pos y n_neg no pueden ser negativos")
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, j) for j in range(k + 1))
    return float(min(1.0, (2 * tail) / (1 << n)))


def summarize_series(values: Sequence[float]) -> dict[str, float | None]:
    """Calcula media, desviación (ddof=1), mínimo, cuantiles lineales 5/50/95 % y máximo."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("La serie contiene NaN, Inf o está vacía")
    return {
        "mean": float(np.mean(arr)),
        "std": None if arr.size < 2 else float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "q05": float(np.quantile(arr, 0.05, method=QUANTILE_METHOD)),
        "q50": float(np.quantile(arr, 0.50, method=QUANTILE_METHOD)),
        "q95": float(np.quantile(arr, 0.95, method=QUANTILE_METHOD)),
        "max": float(np.max(arr)),
    }


def compute_sign_test(
    deltas: Sequence[float],
    *,
    min_count: int = MIN_DISTINGUISHABLE_SIGNS,
) -> dict[str, int | float | bool]:
    """Cuenta positivos, negativos y empates exactos (Δ == 0) y aplica el test de signos."""
    arr = np.asarray(list(deltas), dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Las diferencias emparejadas contienen NaN, Inf o están vacías")
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_ties = int(np.sum(arr == 0.0))
    p_sign = exact_binomial_two_sided_pvalue(n_pos, n_neg)
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_ties": n_ties,
        "p_sign": p_sign,
        "distinguishable": max(n_pos, n_neg) >= min_count,
    }


def compute_percentile_rank(values: Sequence[float], target: float) -> tuple[float, int]:
    """Rango percentil por rango medio `(n_menores + 0.5·n_iguales)/N·100` y rango 1..N."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all() or not math.isfinite(target):
        raise ValueError("Valores no finitos al calcular rango percentil")
    n_less = int(np.sum(arr < target))
    n_equal = int(np.sum(arr == target))
    pct = (n_less + 0.5 * n_equal) / float(arr.size) * 100.0
    return float(pct), n_less + 1


def run_noise_floor_study(
    ohlc: pd.DataFrame,
    config: ExperimentConfig,
    *,
    seal: HoldoutSeal,
    log: pd.DataFrame,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    reference_trial: int = 4,
    jobs: int = 1,
    calendar: NewsCalendar | None = None,
    news_config: NewsFilterConfig | None = None,
) -> list[dict[str, Any]]:
    """Ejecuta `run_ablation_study` para cada semilla manteniendo orden determinista."""
    if jobs < 1:
        raise ValueError("jobs debe ser >= 1")
    seed_list = [int(s) for s in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("La lista de semillas debe ser no vacía y sin duplicados")

    specs = build_ablation_specs()
    row_order = {spec.row_id: idx for idx, spec in enumerate(specs)}
    by_seed: dict[int, list[dict[str, Any]]] = {}

    if jobs == 1 or len(seed_list) == 1:
        for seed in seed_list:
            seeded_cfg = with_seed(config, seed)
            by_seed[seed] = run_ablation_study(
                ohlc,
                seeded_cfg,
                seal=seal,
                log=log,
                reference_trial=reference_trial,
                calendar=calendar,
                news_config=news_config,
            )
    else:
        max_workers = min(jobs, len(seed_list))
        mp_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_context,
            initializer=_init_worker,
            initargs=(ohlc, config, seal, log, reference_trial, calendar, news_config),
        ) as executor:
            for seed, rows in executor.map(_run_seed_worker, seed_list):
                by_seed[seed] = rows

    runs: list[dict[str, Any]] = []
    for seed in sorted(seed_list):
        ordered_rows = sorted(by_seed[seed], key=lambda r: row_order[str(r["id"])])
        for row in ordered_rows:
            runs.append({"seed": seed, **row})
    return runs


def summarize_noise_floor(
    runs: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    registered_sharpe: float | None = None,
    registered_auc: float | None = None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Resume distribuciones, Δ emparejada respecto a R6, test de signos y distribución R6."""
    seed_list = sorted(int(s) for s in seeds)
    spec_ids = [spec.row_id for spec in build_ablation_specs()]
    by_key: dict[tuple[int, str], Mapping[str, Any]] = {
        (int(r["seed"]), str(r["id"])): r for r in runs
    }
    expected_keys = {(s, rid) for s in seed_list for rid in spec_ids}
    if set(by_key) != expected_keys:
        raise ValueError("Faltan o sobran filas en `runs` respecto a (seeds, specs)")

    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for row_id in spec_ids:
        summary[row_id] = {}
        for metric in ANALYZED_METRICS:
            vals = []
            for s in seed_list:
                raw = by_key[(s, row_id)][metric]
                if raw is None:
                    raise ValueError(f"Métrica {metric!r} nula en semilla {s}, fila {row_id}")
                vals.append(float(raw))
            metric_stats = summarize_series(vals)
            if row_id == "R6":
                summary[row_id][metric] = {
                    "metric": metric_stats,
                    "delta": None,
                    "n_pos": None,
                    "n_neg": None,
                    "n_ties": None,
                    "p_sign": None,
                    "distinguishable": None,
                }
                continue

            deltas = [
                float(by_key[(s, row_id)][metric]) - float(by_key[(s, "R6")][metric])
                for s in seed_list
            ]
            delta_stats = summarize_series(deltas)
            if row_id == "R5":
                if not all(d == 0.0 for d in deltas):
                    raise ValueError(
                        "R5 debe compartir exactamente el backtest con R6 (Delta == 0)"
                    )
                summary[row_id][metric] = {
                    "metric": metric_stats,
                    "delta": delta_stats,
                    "n_pos": 0,
                    "n_neg": 0,
                    "n_ties": len(deltas),
                    "p_sign": None,
                    "distinguishable": None,
                }
                continue

            sign_res = compute_sign_test(deltas, min_count=MIN_DISTINGUISHABLE_SIGNS)
            summary[row_id][metric] = {
                "metric": metric_stats,
                "delta": delta_stats,
                **sign_res,
            }

    anchor_seed = 0 if 0 in seed_list else seed_list[0]
    reg_targets = {
        "sharpe_annualized": registered_sharpe,
        "auc_oos": registered_auc,
    }
    r6_distribution: dict[str, dict[str, Any]] = {}
    for metric in ANALYZED_METRICS:
        r6_vals = [float(by_key[(s, "R6")][metric]) for s in seed_list]
        seed0_val = float(by_key[(anchor_seed, "R6")][metric])
        reg_val = seed0_val if reg_targets[metric] is None else float(reg_targets[metric])  # type: ignore[arg-type]
        pct, rank_asc = compute_percentile_rank(r6_vals, reg_val)
        r6_distribution[metric] = {
            **summarize_series(r6_vals),
            "n_seeds": len(r6_vals),
            "seed0_value": seed0_val,
            "registered_value": reg_val,
            "percentile_rank": pct,
            "rank_ascending": rank_asc,
        }
    return summary, r6_distribution
