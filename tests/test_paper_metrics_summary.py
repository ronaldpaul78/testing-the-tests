"""Pruebas de Parte B/C del Bloque 2: extractor de métricas, tablas LaTeX y macros."""

from __future__ import annotations

import ast
import dataclasses
import getpass
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from experiments import diagnostico_2013_2018 as diag_mod
from experiments import ensayo5_tsmom_etf as e5
from gold_quant_bot.backtest.metrics import evaluate_performance
from gold_quant_bot.data.fetcher import load_ohlcv
from gold_quant_bot.experiments import run as run_mod
from gold_quant_bot.experiments.criteria import Check
from gold_quant_bot.experiments.holdout import research_slice, seal_holdout
from gold_quant_bot.experiments.run import append_log, read_log, run_experiment
from gold_quant_bot.paper.labels import safeguard_label
from gold_quant_bot.paper.latex_tables import (
    MACRO_NAME_REGEX,
    TABLE_FILENAMES,
    MacroSpec,
    _format_macro_value,
    build_macro_specs,
    escape_latex,
    estimate_table_width,
    fmt_int,
    fmt_num,
    render_all_tables,
    render_macros,
)
from gold_quant_bot.paper.metrics_summary import (
    STRICT_COMPARISON_METRICS,
    extract_data_audit_section,
    extract_diagnostic_section,
)
from paper.scripts import build_metrics_summary as cli_metrics
from paper.scripts import build_tables as cli_tables
from tests.test_experiments import FAST, random_walk

REPO_ROOT = Path(__file__).resolve().parents[1]

FAST_15M = dataclasses.replace(
    FAST,
    bar=pd.Timedelta("15min"),
    vol_window=60,
    cusum_mult=1.2,
    meta=dataclasses.replace(FAST.meta, threshold=0.45, n_estimators=20, min_child_samples=15),
)
FAST_1H = dataclasses.replace(
    FAST,
    bar=pd.Timedelta("1h"),
    vol_window=60,
    cusum_mult=1.2,
    meta=dataclasses.replace(FAST.meta, threshold=0.45, n_estimators=20, min_child_samples=15),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_freq_walk(n: int, freq: str, start: str, seed: int) -> pd.DataFrame:
    df = random_walk(n=n, seed=seed, start=start)
    df.index = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return df


def _mock_trial5_bundle() -> tuple[dict[str, Any], pd.DataFrame]:
    idx = pd.date_range("2017-01-03 14:30:00", periods=100, freq="B", tz="UTC")
    rng = np.random.default_rng(31)
    r_strat = pd.Series(rng.normal(0.0005, 0.008, len(idx)), index=idx)
    r_sig = pd.Series(rng.normal(0.001, 0.007, len(idx)), index=idx)
    r_pas = pd.Series(rng.normal(0.0012, 0.007, len(idx)), index=idx)
    rep_s = evaluate_performance(r_strat, n_trials=5, sharpe_variance=0.001)
    rep_sig = evaluate_performance(r_sig)
    rep_pas = evaluate_performance(r_pas)

    r_cons = pd.Series(r_strat.to_numpy() - 0.0002, index=idx)
    rep_sc = evaluate_performance(r_cons, n_trials=5, sharpe_variance=0.001)

    years_df = pd.DataFrame(
        {"estrategia": [0.05], "valor_senal": [0.08], "pasiva": [0.09]},
        index=[2017],
    )
    checks = [
        Check("DSR", f"{rep_s.dsr:.3f}", "> 0.95", False),
        Check("Sharpe vs valor de la señal", "0.1 vs 0.2", "mayor", False),
        Check("Sharpe vs pasiva igual exposición", "0.1 vs 0.2", "mayor", False),
        Check("MaxDD", "10% vs 8%", "<= 6%", False),
        Check("Calmar", "0.1 vs 0.2", ">= 0.25", False),
        Check("CAGR", "1% vs 2%", ">= 1% y > 0", False),
        Check("Años positivos", "1/1 = 100.0%", ">= 60%", True),
        Check("Sensibilidad +-20%", "max 10%", "< 25%", True),
    ]
    sc_base = {
        "checks": checks,
        "reports": {"estrategia": rep_s, "valor_senal": rep_sig, "pasiva": rep_pas},
        "sensitivity": [("L = 202", float(rep_s.sharpe_annualized), 0.1)],
        "years": years_df,
        "gross_mean": 0.9,
        "n_trades": 40,
        "baseline_trades": 40,
        "costs": {"trading": 0.01, "borrow": 0.02, "distributions": 0.0, "cash_interest": 0.0},
        "weights_mean": dict.fromkeys(e5.BASKET, 0.15),
        "long_share": 0.6,
        "n_decisions": 12,
    }
    sc_cons = {
        **sc_base,
        "reports": {"estrategia": rep_sc, "valor_senal": rep_sig, "pasiva": rep_pas},
    }
    res = {
        "oos_start": idx[0],
        "oos_end": idx[-1],
        "sessions_oos": len(idx),
        "variance": 0.001,
        "first_decision": idx[0] - pd.Timedelta(days=1),
        "scenarios": {"base": sc_base, "conservador": sc_cons},
    }
    eq = np.exp(r_strat.cumsum())
    eq_sig = np.exp(r_sig.cumsum())
    eq_pas = np.exp(r_pas.cumsum())
    curves = pd.DataFrame(
        {
            "strategy_base": eq,
            "strategy_conservador": np.exp(r_cons.cumsum()),
            "signal_baseline_base": eq_sig,
            "signal_baseline_conservador": eq_sig,
            "passive_base": eq_pas,
            "passive_conservador": eq_pas,
        },
        index=idx,
    )
    curves.index.name = "timestamp_utc"
    return res, curves


def _prepare_synthetic_env(tmp_path: Path) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    xau_15m = _make_freq_walk(4000, "15min", "2017-04-25", seed=11)
    xau_1h = _make_freq_walk(4200, "1h", "2017-01-01", seed=13)
    xau_1d = _make_freq_walk(220, "1D", "2017-01-01", seed=17)

    p15 = tmp_path / "XAU_USD_15m.parquet"
    p1h = tmp_path / "XAU_USD_1h.parquet"
    p1d = tmp_path / "XAU_USD_1d.parquet"
    xau_15m.to_parquet(p15)
    xau_1h.to_parquet(p1h)
    xau_1d.to_parquet(p1d)

    # Sello sintético fijo dentro de las tres series: todas tienen datos posteriores al sello,
    # y la barra de 1h de las 00:00:00 cierra a las 01:00:00 (+30 min tras el sello).
    seal_path = tmp_path / "SEAL.json"
    holdout_ts = pd.Timestamp("2017-06-01 00:30:00", tz="UTC")
    seal_path.write_text(
        json.dumps(
            {
                "holdout_start": holdout_ts.isoformat(),
                "sealed_at": "2026-11-29T00:00:00+00:00",
                "months": 1,
            }
        ),
        encoding="utf-8",
    )
    seal = seal_holdout(xau_1h.index, seal_path=seal_path)
    sliced_15m = research_slice(xau_15m, seal)
    sliced_1h = research_slice(xau_1h, seal)

    log_path = tmp_path / "log.csv"
    for trial_num in (1, 2, 3):
        cfg = dataclasses.replace(
            FAST_15M,
            hypothesis=f"synthetic trial {trial_num}",
            cusum_mult=1.2 + 0.05 * (trial_num - 1),
        )
        prior = read_log(log_path) if log_path.exists() else None
        res = run_experiment(sliced_15m, cfg, seal=seal, prior_log=prior)
        append_log(res.row, log_path)

    cfg4 = dataclasses.replace(FAST_1H, hypothesis="synthetic trial 4")
    res4 = run_experiment(sliced_1h, cfg4, seal=seal, prior_log=read_log(log_path))
    append_log(res4.row, log_path)

    t5_res, t5_curves = _mock_trial5_bundle()
    strat_b = t5_res["scenarios"]["base"]["reports"]["estrategia"]
    sig_b = t5_res["scenarios"]["base"]["reports"]["valor_senal"]
    row5 = {
        "run_at": "2026-11-29T10:00:00+00:00",
        "git_commit": "e" * 40,
        "git_dirty": False,
        "hypothesis": "synthetic trial 5",
        "data_start": t5_res["oos_start"].isoformat(),
        "data_end": t5_res["oos_end"].isoformat(),
        "oos_start": t5_res["oos_start"].isoformat(),
        "n_events": t5_res["scenarios"]["base"]["n_decisions"],
        "n_trials": 5,
        "sharpe_per_period": strat_b.sharpe_per_period,
        "sharpe_annualized": strat_b.sharpe_annualized,
        "sortino_annualized": strat_b.sortino_annualized,
        "profit_factor": math.nan,
        "max_drawdown": strat_b.max_drawdown,
        "n_trades": t5_res["scenarios"]["base"]["n_trades"],
        "win_rate": math.nan,
        "psr": strat_b.psr,
        "dsr": strat_b.dsr,
        "baseline_sharpe_annualized": sig_b.sharpe_annualized,
        "baseline_max_drawdown": sig_b.max_drawdown,
        "baseline_n_trades": t5_res["scenarios"]["base"]["baseline_trades"],
        "config": json.dumps({"pipeline": "tsmom_portfolio_v1", "basket": e5.BASKET}),
    }
    append_log(row5, log_path)

    # Artefactos auxiliares sintéticos mínimos con SHA-256 consistente.
    row_ids = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C")
    abl_rows = [
        {
            "id": rid,
            "levers": dict.fromkeys(("K", "CV", "HF", "HI", "C", "S"), "safe"),
            "n_trades": 50 + idx,
            "sharpe_annualized": 0.5 - 0.02 * idx,
            "profit_factor": 1.2,
            "max_drawdown": 0.08,
            "win_rate": 0.45,
            "auc_oos": 0.55 - 0.002 * idx,
            "psr_apparent": 0.7,
            "dsr_real": 0.4,
        }
        for idx, rid in enumerate(row_ids)
    ]
    abl_path = tmp_path / "ablation_results.json"
    abl_path.write_text(
        json.dumps({"meta": {"reference_trial": 4}, "rows": abl_rows}, sort_keys=True),
        encoding="utf-8",
    )

    noise_summary: dict[str, Any] = {}
    for rid in row_ids:
        noise_summary[rid] = {
            m: {
                "metric": {"mean": 0.3, "std": 0.1},
                "n_pos": None if rid in ("R5", "R6") else 19,
                "n_neg": None if rid in ("R5", "R6") else 1,
                "p_sign": None if rid in ("R5", "R6") else 4.0e-5,
                "distinguishable": None if rid in ("R5", "R6") else True,
            }
            for m in ("sharpe_annualized", "auc_oos")
        }
    noise_path = tmp_path / "ablation_noise_floor.json"
    noise_path.write_text(
        json.dumps(
            {
                "meta": {
                    "ablation_results_sha256": _sha256(abl_path),
                    "seeds": [0, 1],
                },
                "runs": [
                    {"seed": 0, "id": "R6", "dsr_real": 0.35},
                    {"seed": 1, "id": "R6", "dsr_real": 0.55},
                ],
                "summary": noise_summary,
                "r6_distribution": {
                    "sharpe_annualized": {
                        "mean": 0.35,
                        "std": 0.15,
                        "min": 0.10,
                        "q50": 0.35,
                        "max": 0.60,
                        "registered_value": 0.12,
                        "rank_ascending": 1,
                        "percentile_rank": 25.0,
                        "n_seeds": 2,
                    }
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    mut_path = tmp_path / "mutation_results.json"
    mut_path.write_text(
        json.dumps(
            {
                "meta": {"n_mutants": 2},
                "mutants": [{"id": "m1", "status": "killed"}, {"id": "m2", "status": "killed"}],
                "summary": {
                    "totals": {"total": 2, "killed": 2, "survived": 0, "equivalent": 0},
                    "by_module": {
                        "mod.py": {"total": 2, "killed": 2, "survived": 0, "equivalent": 0}
                    },
                    "by_origin": {
                        "paper": {"total": 2, "killed": 2, "survived": 0, "equivalent": 0}
                    },
                    "by_safeguard": {
                        "purged_cv": {
                            "total": 2,
                            "non_equivalent_total": 2,
                            "killed": 2,
                            "survived": 0,
                            "equivalent": 0,
                            "modules": ["gold_quant_bot/models/cv.py"],
                            "threats": ["train overlaps test"],
                        }
                    },
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    cfd_path = tmp_path / "cfd.csv"
    cfd_path.write_text(
        "clase,simbolo,spread_bps,swap_largo_anual,swap_corto_anual,operable\n"
        "Metales,XAUUSD,1.0,-0.05,0.03,True\n",
        encoding="utf-8",
    )
    etf_path = tmp_path / "etf.csv"
    etf_path.write_text(
        "etf,inicio,fin,sesiones_2014,min_sesiones_anio,huecos_>4d,filas_nan,"
        "velas_incoherentes,dividendos_2014,div_por_anio,dif_ret_tr_vs_adj_mediana_bps,"
        "dif_ret_tr_vs_adj_max_bps,truncamiento_exacto,nasdaq_dias,nasdaq_coinciden_pct,"
        "nasdaq_max_dif,split_en_cruce\n"
        "GLD,2014-01-02,2017-05-31,800,250,ninguno,0,0,0,0.0,0.0,0.0,True,100,99.95,0.01,False\n",
        encoding="utf-8",
    )
    corr_path = tmp_path / "corr.csv"
    corr_path.write_text(",GLD\nGLD,1.0\n", encoding="utf-8")
    gran_path = tmp_path / "gran.csv"
    gran_path.write_text(
        "N,etf,precio,max_por_activo,acciones_max,error_redondeo_pct_max\n"
        "6,GLD,120.0,1667,13.89,3.6\n",
        encoding="utf-8",
    )
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps({"yahoo_GLD": {"sha256": "abc"}}), encoding="utf-8")

    return {
        "xau_15m": p15,
        "xau_1h": p1h,
        "xau_1d": p1d,
        "log": log_path,
        "seal": seal_path,
        "ablation": abl_path,
        "noise": noise_path,
        "mutation": mut_path,
        "cfd": cfd_path,
        "etf": etf_path,
        "corr": corr_path,
        "gran": gran_path,
        "manifest": man_path,
        "t5_res": t5_res,
        "t5_curves": t5_curves,
    }


def _run_cli_on_env(env: dict[str, Any], out_json: Path, out_csv: Path) -> int:
    return cli_metrics.run_cli(
        xau_15m=env["xau_15m"],
        xau_1h=env["xau_1h"],
        xau_1d=env["xau_1d"],
        log_path=env["log"],
        seal_path=env["seal"],
        out_path=out_json,
        curves_out=out_csv,
        ablation_path=env["ablation"],
        noise_path=env["noise"],
        mutation_path=env["mutation"],
        cfd_csv_path=env["cfd"],
        etf_csv_path=env["etf"],
        etf_corr_path=env["corr"],
        etf_gran_path=env["gran"],
        etf_manifest_path=env["manifest"],
        repo_root=REPO_ROOT,
        trial5_runner=lambda: env["t5_res"],
        trial5_curves_fn=lambda: env["t5_curves"],
    )


# --- 1. Hold-out estricto ---------------------------------------------------------


def test_holdout_strictly_excludes_post_seal_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Datos >= sello no afectan a ninguna cifra ni al recorte de velas/fechas."""
    env = _prepare_synthetic_env(tmp_path)
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "a" * 40)
    out1 = tmp_path / "summary1.json"
    csv1 = tmp_path / "curves1.csv"
    assert _run_cli_on_env(env, out1, csv1) == 0

    j1 = json.loads(out1.read_text(encoding="utf-8"))
    seal = seal_holdout(pd.DatetimeIndex([], tz="UTC"), seal_path=env["seal"])
    for tf, p in (("15m", env["xau_15m"]), ("1h", env["xau_1h"]), ("1d", env["xau_1d"])):
        full = pd.read_parquet(p)
        assert full.index.max() >= seal.holdout_start
        expected_slice = research_slice(full, seal)
        got_audit = j1["data_audit"]["xau"][tf]
        assert got_audit["n_bars_valid"] == len(expected_slice.dropna(subset=["close"]))
        assert pd.Timestamp(got_audit["end"]) == expected_slice.index.max()

    # Corromper todos los precios posteriores al sello -> salida idéntica salvo fuentes/fechas.
    for p in (env["xau_15m"], env["xau_1h"], env["xau_1d"]):
        df = pd.read_parquet(p)
        df.loc[df.index >= seal.holdout_start, ["open", "high", "low", "close"]] *= 9.0
        df.to_parquet(p)

    out2 = tmp_path / "summary2.json"
    csv2 = tmp_path / "curves2.csv"
    assert _run_cli_on_env(env, out2, csv2) == 0
    j2 = json.loads(out2.read_text(encoding="utf-8"))
    assert j1["trials"]["items"] == j2["trials"]["items"]
    assert j1["diagnostic"]["vr"] == j2["diagnostic"]["vr"]
    assert j1["data_audit"]["xau"] == j2["data_audit"]["xau"]
    assert j1["holdout_boundary"]["xau"] == j2["holdout_boundary"]["xau"]


def _ohlc_from_index(idx: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(idx)
    base = 1800.0 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {"open": base, "high": base + 1.0, "low": base - 1.0, "close": base + 0.5},
        index=idx,
    )


def test_data_audit_slices_post_seal_bars_directly(tmp_path: Path) -> None:
    """Si `extract_data_audit_section` recibe datos con velas pos-sello, usa solo pre-sello."""
    seal_path = tmp_path / "SEAL.json"
    holdout_ts = pd.Timestamp("2020-01-06 00:00:00", tz="UTC")
    seal_path.write_text(
        json.dumps(
            {
                "holdout_start": holdout_ts.isoformat(),
                "sealed_at": "2026-11-29T00:00:00+00:00",
                "months": 1,
            }
        ),
        encoding="utf-8",
    )
    seal = seal_holdout(pd.DatetimeIndex([], tz="UTC"), seal_path=seal_path)

    idx_1h = pd.DatetimeIndex(
        [
            *pd.date_range("2020-01-01 00:00", periods=10, freq="1h", tz="UTC"),
            # Hueco pre-sello de 100 horas (09:00 -> 05-ene 13:00 > 84h).
            *pd.date_range("2020-01-05 13:00", periods=5, freq="1h", tz="UTC"),
            # Bloque pos-sello con un hueco mayor de 200 horas que NO debe contarse.
            *pd.date_range("2020-01-14 01:00", periods=5, freq="1h", tz="UTC"),
        ]
    )
    idx_15m = pd.DatetimeIndex(
        [
            *pd.date_range("2020-01-05 23:00", periods=4, freq="15min", tz="UTC"),
            *pd.date_range("2020-01-06 00:00", periods=4, freq="15min", tz="UTC"),
        ]
    )
    idx_1d = pd.DatetimeIndex(
        [
            *pd.date_range("2020-01-03 00:00", periods=3, freq="1D", tz="UTC"),
            *pd.date_range("2020-01-12 00:00", periods=3, freq="1D", tz="UTC"),
        ]
    )
    p15 = tmp_path / "15m.parquet"
    p1h = tmp_path / "1h.parquet"
    p1d = tmp_path / "1d.parquet"
    _ohlc_from_index(idx_15m).to_parquet(p15)
    _ohlc_from_index(idx_1h).to_parquet(p1h)
    _ohlc_from_index(idx_1d).to_parquet(p1d)

    etf_summary_stub = {
        "rows": [
            {
                "sesiones_2014": 100,
                "min_sesiones_anio": 100,
                "nasdaq_dias": 50,
                "nasdaq_coinciden_pct": 100.0,
                "fin": "2020-01-05",
            }
        ]
    }
    audit = extract_data_audit_section(
        {"15m": (load_ohlcv(p15), p15), "1h": (load_ohlcv(p1h), p1h), "1d": (load_ohlcv(p1d), p1d)},
        etf_summary_stub,
        seal=seal,
        repo_root=REPO_ROOT,
    )
    xau_1h = audit["xau"]["1h"]
    assert xau_1h["n_bars_total"] == 15
    assert xau_1h["n_bars_valid"] == 15
    assert xau_1h["end"] == "2020-01-05T17:00:00+00:00"
    assert xau_1h["n_holes"] == 1
    assert xau_1h["longest_hole"]["duration_hours"] == 100.0
    assert xau_1h["longest_hole"]["end_date"] == "2020-01-05"
    assert audit["xau"]["15m"]["n_bars_total"] == 4
    assert audit["xau"]["15m"]["end"] == "2020-01-05T23:45:00+00:00"
    assert audit["xau"]["1d"]["n_bars_total"] == 3
    assert audit["xau"]["1d"]["end"] == "2020-01-05T00:00:00+00:00"


def test_diagnostic_slices_post_seal_bars_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`extract_diagnostic_section` corta las barras >= sello antes de llamar `run_diagnostic`."""
    seal_path = tmp_path / "SEAL.json"
    holdout_ts = pd.Timestamp("2020-01-02 00:00:00", tz="UTC")
    seal_path.write_text(
        json.dumps(
            {
                "holdout_start": holdout_ts.isoformat(),
                "sealed_at": "2026-11-29T00:00:00+00:00",
                "months": 1,
            }
        ),
        encoding="utf-8",
    )
    seal = seal_holdout(pd.DatetimeIndex([], tz="UTC"), seal_path=seal_path)

    ohlc_1h = _ohlc_from_index(pd.date_range("2020-01-01 00:00", periods=48, freq="1h", tz="UTC"))
    p1h = tmp_path / "1h.parquet"
    ohlc_1h.to_parquet(p1h)

    seen_indices: list[pd.DatetimeIndex] = []

    def _spy_run_diagnostic(df: pd.DataFrame) -> dict[str, Any]:
        seen_indices.append(pd.DatetimeIndex(df.index))
        return {"hit_rate_kalman": 0.4, "hit_rate_always_long": 0.3, "n_bars": len(df)}

    monkeypatch.setattr(diag_mod, "run_diagnostic", _spy_run_diagnostic)
    res = extract_diagnostic_section(ohlc_1h, seal=seal, xau_1h_path=p1h, repo_root=REPO_ROOT)
    assert len(seen_indices) == 1
    assert len(seen_indices[0]) == 24
    assert seen_indices[0].max() < seal.holdout_start
    assert res["n_bars"] == 24


def test_ablation_noise_sha_mismatch_aborts_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un `ablation_results_sha256` incompatible aborta sin escribir JSON ni curvas."""
    env = _prepare_synthetic_env(tmp_path)
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "e" * 40)

    noise_obj = json.loads(env["noise"].read_text(encoding="utf-8"))
    noise_obj["meta"]["ablation_results_sha256"] = "0" * 64
    env["noise"].write_text(json.dumps(noise_obj, sort_keys=True), encoding="utf-8")

    out_json = tmp_path / "should_not_exist.json"
    out_csv = tmp_path / "should_not_exist.csv"
    with pytest.raises(ValueError, match="SHA-256"):
        _run_cli_on_env(env, out_json, out_csv)
    assert not out_json.exists() and not out_csv.exists()


def test_execution_cost_and_holdout_boundary_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valida métricas `cost_execution_*`, `gross_ret_mean` y sección `holdout_boundary`."""
    env = _prepare_synthetic_env(tmp_path)
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "f" * 40)
    out_json = tmp_path / "summary.json"
    out_csv = tmp_path / "curves.csv"
    assert _run_cli_on_env(env, out_json, out_csv) == 0

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    log_df = read_log(env["log"])
    seal = seal_holdout(pd.DatetimeIndex([], tz="UTC"), seal_path=env["seal"])
    s15 = research_slice(load_ohlcv(env["xau_15m"]), seal)
    s1h = research_slice(load_ohlcv(env["xau_1h"]), seal)

    for idx in range(1, 5):
        item = payload["trials"]["items"][idx - 1]
        rm = item["recomputed_metrics"]
        assert "mean_cost_per_trade" not in rm
        assert "mean_explicit_commission_swap_per_trade" not in rm
        assert "mean_cost_per_trade_note" not in rm

        logged = log_df.loc[pd.to_numeric(log_df["n_trials"]) == idx].iloc[0]
        cfg = run_mod.ExperimentConfig.from_json(str(logged["config"]))
        prior = log_df.loc[pd.to_numeric(log_df["n_trials"]) < idx].reset_index(drop=True)
        res = run_experiment(s15 if idx <= 3 else s1h, cfg, seal=seal, prior_log=prior)

        exp_cost = res.trades["cost_execution"]
        exp_gross = res.trades["gross_ret"]
        assert rm["cost_execution_mean"] == pytest.approx(float(exp_cost.mean()), rel=1e-12)
        assert rm["cost_execution_median"] == pytest.approx(float(exp_cost.median()), rel=1e-12)
        assert rm["cost_execution_mean_bps"] == pytest.approx(
            float(exp_cost.mean()) * 1e4, rel=1e-12
        )
        assert rm["cost_execution_median_bps"] == pytest.approx(
            float(exp_cost.median()) * 1e4, rel=1e-12
        )
        assert rm["cost_execution_total"] == pytest.approx(float(exp_cost.sum()), rel=1e-12)
        assert rm["gross_ret_mean"] == pytest.approx(float(exp_gross.mean()), rel=1e-12)
        assert rm["cost_execution_mean"] == pytest.approx(
            rm["cost_execution_total"] / len(res.trades), rel=1e-12
        )
        assert rm["cost_execution_mean"] != pytest.approx(rm["gross_ret_mean"], abs=1e-6)
        assert rm["baseline_cost_execution_mean_bps"] == pytest.approx(
            rm["baseline_cost_execution_mean"] * 1e4, rel=1e-12
        )
        assert rm["baseline_cost_execution_total"] == pytest.approx(
            rm["baseline_cost_execution_mean"] * item["log_metrics"]["baseline_n_trades"],
            rel=1e-9,
        )

    rm5 = payload["trials"]["items"][4]["recomputed_metrics"]
    assert rm5["cost_execution_mean_bps"] is None
    assert rm5["gross_ret_mean"] is None
    assert rm5["baseline_cost_execution_mean_bps"] is None

    hb = payload["holdout_boundary"]
    assert hb["xau"]["15m"]["default_slice"]["minutes_after_seal"] == 0.0
    assert hb["xau"]["15m"]["default_slice"]["straddling_bars_count"] == 0
    assert hb["xau"]["1h"]["default_slice"]["minutes_after_seal"] == 30.0
    assert hb["xau"]["1h"]["default_slice"]["straddling_bars_count"] == 1
    assert (
        hb["xau"]["1h"]["strict_slice"]["n_bars_total"]
        == hb["xau"]["1h"]["default_slice"]["n_bars_total"] - 1
    )
    assert hb["trial5_etf"]["strictly_before_seal"] is True
    ny_close = pd.Timestamp(hb["trial5_etf"]["last_session_close_ny"])
    assert ny_close.tzinfo is not None and ny_close.hour == 16 and ny_close.minute == 0
    assert ny_close.tz_convert(ZoneInfo("America/New_York")).hour == 16
    cmp_t4 = hb["trial4_strict_comparison"]
    assert cmp_t4["removed_bars_count"] == 1
    assert set(cmp_t4["metrics"]) == set(STRICT_COMPARISON_METRICS)
    assert len(cmp_t4["metrics"]) == 10
    assert "diagnostic only" in cmp_t4["note"].lower()
    assert "does not replace" in cmp_t4["note"].lower()
    for m_vals in cmp_t4["metrics"].values():
        assert (m_vals["strict"] - m_vals["logged"]) == pytest.approx(m_vals["delta"], abs=1e-12)


# --- 2. Contrato de reproducción (ensayos 1-4 y fila 5) ---------------------------


def test_reproduction_contract_aborts_on_tampered_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alterar una métrica reproducida en ensayos 1-4 o fila 5 aborta sin escribir salida."""
    env = _prepare_synthetic_env(tmp_path)
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "b" * 40)
    orig_log = env["log"].read_text(encoding="utf-8")

    # Caso A: alterar `psr` del ensayo 2 en el log.
    df_a = pd.read_csv(env["log"])
    df_a.loc[df_a["n_trials"] == 2, "psr"] = 0.9999
    df_a.to_csv(env["log"], index=False)
    out_a = tmp_path / "abort_a.json"
    csv_a = tmp_path / "abort_a.csv"
    with pytest.raises(RuntimeError, match="ensayo 2"):
        _run_cli_on_env(env, out_a, csv_a)
    assert not out_a.exists() and not csv_a.exists()

    # Caso B: restaurar y alterar `sharpe_annualized` de la fila 5.
    env["log"].write_text(orig_log, encoding="utf-8")
    df_b = pd.read_csv(env["log"])
    df_b.loc[df_b["n_trials"] == 5, "sharpe_annualized"] = 5.555
    df_b.to_csv(env["log"], index=False)
    out_b = tmp_path / "abort_b.json"
    csv_b = tmp_path / "abort_b.csv"
    with pytest.raises(RuntimeError, match="ensayo 5"):
        _run_cli_on_env(env, out_b, csv_b)
    assert not out_b.exists() and not csv_b.exists()


# --- 3. Log intacto, AST sin append_log y nunca llamar a ensayo5.main -------------


def test_log_untouched_ast_clean_and_ensayo5_main_forbidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SHA-256 intacto, AST limpio en Bloque 2 y `ensayo5_tsmom_etf.main` nunca llamado."""
    files = [
        REPO_ROOT / "gold_quant_bot" / "paper" / "mutation_suite.py",
        REPO_ROOT / "gold_quant_bot" / "paper" / "metrics_summary.py",
        REPO_ROOT / "gold_quant_bot" / "paper" / "latex_tables.py",
        REPO_ROOT / "paper" / "scripts" / "run_mutation_suite.py",
        REPO_ROOT / "paper" / "scripts" / "build_metrics_summary.py",
        REPO_ROOT / "paper" / "scripts" / "build_tables.py",
    ]
    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "append_log"
                    assert "leaky" not in alias.name.split(".")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {a.name for a in node.names}
                assert "append_log" not in names
                assert "leaky" not in mod.split(".") and "leaky" not in names

    env = _prepare_synthetic_env(tmp_path)
    sha_before = _sha256(env["log"])
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "c" * 40)

    def forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("No debe invocarse `append_log` ni `ensayo5_tsmom_etf.main`")

    monkeypatch.setattr(run_mod, "append_log", forbid)
    monkeypatch.setattr(e5, "main", forbid)

    out_path = tmp_path / "summary.json"
    curves_path = tmp_path / "curves.csv"
    assert _run_cli_on_env(env, out_path, curves_path) == 0
    assert _sha256(env["log"]) == sha_before


# --- 4. Refactorización diagnóstico (§4.3) byte a byte ----------------------------


@pytest.mark.skipif(
    not Path("data_store/XAU_USD_1h.parquet").exists(),
    reason="Requiere data_store/XAU_USD_1h.parquet",
)
def test_diagnostico_2013_2018_matches_baseline_stdout_byte_for_byte(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`diagnostico_2013_2018.main()` reproduce la referencia guardada byte a byte."""
    ref_path = REPO_ROOT / "tests" / "fixtures" / "diagnostico_2013_2018_stdout.txt"
    expected = ref_path.read_text(encoding="utf-8")
    capsys.readouterr()
    assert diag_mod.main([]) == 0
    got = capsys.readouterr().out.replace("\r\n", "\n")
    assert got == expected


# --- 5. Tablas LaTeX: formato, llaves, booktabs, escapes y referencia -------------


def _make_small_summary() -> dict[str, Any]:
    r_ids = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C")
    abl_rows = [
        {
            "id": rid,
            "levers": dict.fromkeys(("K", "CV", "HF", "HI", "C", "S"), "safe"),
            "n_trades": 100 + idx,
            "sharpe_annualized": -0.25 if idx == 1 else 0.5 - 0.01 * idx,
            "delta_sharpe_vs_r6": -0.15 if idx == 1 else 0.02 * idx,
            "profit_factor": 1.25 if idx != 2 else None,
            "max_drawdown_pct": 12.34,
            "auc_oos": 0.51 + 0.001 * idx,
            "delta_auc_vs_r6": 0.001 * idx,
            "psr_apparent": 0.75,
            "dsr_real": 0.35,
        }
        for idx, rid in enumerate(r_ids)
    ]
    noise_sum = {
        rid: {
            "sharpe_annualized": {
                "metric": {"mean": -0.123 if rid == "R1" else 0.35, "std": 0.12},
                "n_pos": None if rid in ("R5", "R6") else 19,
                "n_neg": None if rid in ("R5", "R6") else 1,
                "p_sign": None if rid in ("R5", "R6") else 4.005e-5,
                "distinguishable": None if rid in ("R5", "R6") else True,
            },
            "auc_oos": {
                "metric": {"mean": 0.512, "std": 0.0021},
                "n_pos": None if rid in ("R5", "R6") else 10,
                "n_neg": None if rid in ("R5", "R6") else 10,
                "p_sign": None if rid in ("R5", "R6") else 1.0,
                "distinguishable": None if rid in ("R5", "R6") else False,
            },
        }
        for rid in r_ids
    }
    checks_base = [
        {
            "id": "dsr",
            "label_en": "DSR_check & #1",
            "threshold_en": "> 0.95",
            "value_num": 0.033,
            "threshold_num": 0.95,
            "passed": False,
        },
        {
            "id": "maxdd_vs_signal",
            "label_en": "MaxDD vs signal",
            "threshold_en": "<= 11.51%",
            "value_num": 17.79,
            "threshold_num": 11.51,
            "passed": False,
        },
    ]
    checks_cons = [
        {
            "id": "dsr",
            "label_en": "DSR_check & #1",
            "threshold_en": "> 0.95",
            "value_num": 0.012,
            "threshold_num": 0.95,
            "passed": False,
        },
        {
            "id": "maxdd_vs_signal",
            "label_en": "MaxDD vs signal",
            "threshold_en": "<= 12.34%",
            "value_num": 21.10,
            "threshold_num": 12.34,
            "passed": False,
        },
    ]
    rep = {
        "sharpe_annualized": -0.004,
        "sortino_annualized": -0.005,
        "cagr_pct": -0.02,
        "total_return_pct": -0.26,
        "max_drawdown_pct": 21.10,
        "calmar": -0.001,
        "psr": 0.495,
        "dsr": 0.012,
    }
    return {
        "meta": {"seal_holdout_date": "2025-11-27"},
        "mutations": {
            "summary": {
                "totals": {
                    "total": 10,
                    "non_equivalent_total": 9,
                    "killed": 9,
                    "survived": 0,
                    "equivalent": 1,
                },
                "by_safeguard": {
                    "purged_cv": {
                        "total": 10,
                        "non_equivalent_total": 9,
                        "killed": 9,
                        "survived": 0,
                        "equivalent": 1,
                        "modules": ["gold_quant_bot/models/cv.py"],
                        "threats": ["train_overlap & #leak", "no embargo"],
                    }
                },
            }
        },
        "data_audit": {
            "xau": {
                tf: {
                    "start_date": "2022-09-05",
                    "end_date": "2025-11-27",
                    "n_bars_valid": 1000,
                    "n_holes": 1,
                    "hole_threshold_hours": 144.0 if tf == "1d" else 84.0,
                    "longest_hole": {"duration_days": 30.0},
                }
                for tf in ("15m", "1h", "1d")
            },
            "mt5_epochs": {
                "server_rule_switch_date": "2021-04-10",
                "legacy_utc_offset_hours": 2.0,
                "modern_ny_offset_hours": 7.0,
            },
            "etf_summary": {
                "n_etfs": 8,
                "window_start_2014": "2014-01-01",
                "window_end_etf": "2025-11-26",
                "min_sessions_2014": 2995,
                "nasdaq_days": 2263,
                "nasdaq_match_pct_min": 99.96,
                "nasdaq_match_pct_max": 100.00,
            },
        },
        "cfd_carry": {
            "snapshot_date": "2026-11-29",
            "n_symbols": 28,
            "by_class": [
                {
                    "class_en": "Metals & Energy",
                    "n_symbols": 2,
                    "spread_bps_median": 3.6,
                    "spread_bps_min": 1.0,
                    "spread_bps_max": 6.2,
                    "swap_long_pct_median": -5.22,
                    "swap_long_pct_min": -5.92,
                    "swap_long_pct_max": -4.52,
                    "swap_short_pct_median": 2.70,
                    "swap_short_pct_min": 1.72,
                    "swap_short_pct_max": 3.67,
                }
            ],
            "totals": {
                "n_symbols": 28,
                "spread_bps_median": 4.5,
                "spread_bps_min": 0.8,
                "spread_bps_max": 40.6,
                "swap_long_pct_median": -5.50,
                "swap_long_pct_min": -39.50,
                "swap_long_pct_max": 10.90,
                "swap_short_pct_median": 0.65,
                "swap_short_pct_min": -15.90,
                "swap_short_pct_max": 34.50,
            },
        },
        "trials": {
            "items": [
                {
                    "n_trials": idx,
                    "timeframe": "15m" if idx <= 3 else ("1h" if idx == 4 else "1d"),
                    "log_metrics": {
                        "n_events": 100 * idx,
                        "n_trades": 50 * idx,
                        "sharpe_annualized": -0.425 if idx == 1 else 0.116 * idx,
                        "sortino_annualized": -0.615 if idx == 1 else 0.172,
                        "profit_factor": None if idx == 5 else 1.068,
                        "max_drawdown_pct": 14.40,
                        "psr": 0.626,
                        "dsr": 0.291,
                    },
                    "recomputed_metrics": {
                        "auc_oos": None if idx == 5 else 0.511,
                        "cagr_pct": -1.25 if idx == 1 else 0.77,
                        "calmar": -0.11 if idx == 1 else 0.043,
                        "cost_execution_mean_bps": None if idx == 5 else 4.25,
                        "gross_ret_mean_bps": None if idx == 5 else 3.25,
                    },
                    "baseline": {"sharpe_annualized": -0.5, "max_drawdown_pct": 25.0},
                }
                for idx in range(1, 6)
            ]
        },
        "trial5": {
            "dsr_threshold": 0.95,
            "sessions_oos": 2742,
            "scenarios": {
                "base": {
                    "reports": {"estrategia": rep, "valor_senal": rep, "pasiva": rep},
                    "checks": checks_base,
                    "sensitivity": [
                        {
                            "label": "L = 202",
                            "canonical_sharpe": 0.121,
                            "perturbed_sharpe": 0.059,
                            "drop_pct": 51.2,
                        }
                    ],
                },
                "conservador": {
                    "reports": {"estrategia": rep, "valor_senal": rep, "pasiva": rep},
                    "checks": checks_cons,
                    "sensitivity": [
                        {
                            "label": "L = 202",
                            "canonical_sharpe": -0.004,
                            "perturbed_sharpe": -0.074,
                            "drop_pct": None,
                        }
                    ],
                },
            },
        },
        "diagnostic": {
            "ci_level": 95,
            "vr": [{"k": 2, "vr": 1.008, "z": 0.64}],
            "feature_aucs": [
                {"feature": "hurst_500", "auc": 0.482, "ci_low": 0.464, "ci_high": 0.497}
            ],
        },
        "ablation": {
            "rows": abl_rows,
            "path_ids": ["R0", "R1", "R6"],
            "loo_ids": ["R6", "L-K"],
        },
        "noise_floor": {
            "summary": noise_sum,
            "n_seeds": 20,
            "r6_dsr_max": 0.648,
            "r6_distribution": {
                "sharpe_annualized": {
                    "mean": 0.353,
                    "std": 0.186,
                    "min": 0.078,
                    "q50": 0.361,
                    "max": 0.689,
                    "registered_value": 0.116,
                    "rank_ascending": 3,
                    "n_seeds": 20,
                    "percentile_rank": 12.5,
                }
            },
        },
        "holdout_boundary": {
            "holdout_start": "2025-11-27T19:30:00+00:00",
            "xau": {
                "1h": {
                    "default_slice": {"minutes_after_seal": 30.0, "straddling_bars_count": 1},
                }
            },
            "trial4_strict_comparison": {
                "removed_bars_count": 1,
                "metrics": {
                    "sharpe_annualized": {
                        "logged": 0.1161149,
                        "strict": 0.1161157,
                        "delta": 8.7e-7,
                    },
                    "dsr": {"logged": 0.290596, "strict": 0.290599, "delta": 3.0e-6},
                },
            },
        },
    }


def _check_balanced_braces(text: str) -> None:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Llave de cierre extra"
    assert depth == 0, "Llaves desbalanceadas"


def _flatten_json_scalars(obj: Any) -> tuple[list[float], list[str]]:
    nums: list[float] = []
    strs: list[str] = []

    def _walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if math.isfinite(float(x)):
                nums.append(float(x))
        elif isinstance(x, str):
            strs.append(x)
        elif isinstance(x, list):
            for item in x:
                _walk(item)
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)

    _walk(obj)
    return nums, strs


def _token_rounding_tolerance(tok: str) -> float:
    mant, _, exp_str = tok.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    exp = int(exp_str) if exp_str else 0
    if dec == 0 and exp == 0:
        return 1e-9
    return 0.501 * (10.0 ** (exp - dec)) + 1e-12


def _extract_tex_numbers(tex: str) -> list[tuple[str, float, float]]:
    lines = []
    for raw_line in tex.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("%"):
            continue
        # Quita comandos tabulares/booktabs (incluido \cmidrule) antes de extraer cifras.
        stripped = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", stripped)
        stripped = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", stripped)
        stripped = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", stripped)
        lines.append(stripped)
    body = "\n".join(lines)
    body = re.sub(
        r"\$?\s*([+-]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([+-]?\d+)\}\s*\$?",
        lambda m: f"{m.group(1)}e{m.group(2)}",
        body,
    )
    body = body.replace("--", " ").replace("$-$", "-")
    body = body.replace("\\%", "").replace("\\_", "_").replace("\\&", "&")
    # Protege identificadores conocidos (15m, 1h, 1d, R0..R6, 1/N) para extraer solo cifras.
    body = re.sub(r"\b(?:15m|1h|1d|R[0-6]|1/N)\b", "", body)
    body = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", body)
    tokens = re.findall(
        r"(?<![A-Za-z_])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z])",
        body,
    )
    return [(tok, float(tok), _token_rounding_tolerance(tok)) for tok in tokens]


def _assert_traceable(tex_map: dict[str, str], macros_tex: str, summary: dict[str, Any]) -> None:
    nums, strs = _flatten_json_scalars(summary)
    embedded_nums: list[float] = []
    for s in strs:
        for tok in re.findall(r"([+-]?\d+(?:\.\d+)?)", s):
            embedded_nums.append(float(tok))
    pool = nums + embedded_nums

    for fname, content in {**tex_map, "macros.tex": macros_tex}.items():
        for tok, val, tol in _extract_tex_numbers(content):
            if val == 0.0 and any(p == 0.0 for p in pool):
                continue
            ok = any(abs(val - ref) <= tol for ref in pool)
            assert ok, f"Número {tok} ({val!r}) en {fname} no rastreado en metrics_summary.json"


def test_latex_tables_exact_golden_syntax_escapes_and_booktabs() -> None:
    """Cada .tex cumple booktabs, escapes, sin NaN/None/inf, llaves equilibradas y referencia."""
    summary = _make_small_summary()
    tables = render_all_tables(summary)
    assert tuple(tables.keys()) == TABLE_FILENAMES

    expected_golden: dict[str, str] = {
        "t01_safeguards_mutations.tex": (
            "% source: mutations.summary.by_safeguard."
            "{threats[0], killed, non_equivalent_total, equivalent}\n"
            "% source_totals: mutations.summary.totals."
            "{killed, non_equivalent_total, equivalent}\n"
            "\\begin{tabular}{llrr}\n"
            "\\toprule\n"
            "Safeguard & Representative threat & Detected & Equiv. \\\\\n"
            "\\midrule\n"
            "Purged validation & Train\\_overlap \\& \\#leak & 9/9 & 1 \\\\\n"
            "\\midrule\n"
            "Total & All catalogued leakage/cost threats & 9/9 & 1 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t02_data_sources.tex": (
            "% source_xau: data_audit.xau.{15m,1h,1d}."
            "{start_date,end_date,n_bars_valid,n_holes,longest_hole.duration_days}\n"
            "% source_etf: data_audit.etf_summary."
            "{n_etfs,window_start_2014,window_end_etf,min_sessions_2014}\n"
            "\\begin{tabular}{llrrr}\n"
            "\\toprule\n"
            "Series & Research window & Bars & Gaps & Longest gap (days) \\\\\n"
            "\\midrule\n"
            "XAU/USD (15m) & 2022-09-05 -- 2025-11-27 & 1000 & 1 & 30.0 \\\\\n"
            "XAU/USD (1h) & 2022-09-05 -- 2025-11-27 & 1000 & 1 & 30.0 \\\\\n"
            "XAU/USD (1d) & 2022-09-05 -- 2025-11-27 & 1000 & 1 & 30.0 \\\\\n"
            "US ETFs (8) & 2014-01-01 -- 2025-11-26 & 2995 & -- & -- \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t03a_cfd_spreads.tex": (
            "% source: cfd_carry.by_class.{class_en,n_symbols,spread_bps_*}\n"
            "% source_totals: cfd_carry.totals.{n_symbols,spread_bps_*}\n"
            "\\begin{tabular}{lrr}\n"
            "\\toprule\n"
            "Asset class & N & Spread (bps), median [min, max] \\\\\n"
            "\\midrule\n"
            "Metals \\& Energy & 2 & 3.6 [1.0, 6.2] \\\\\n"
            "\\midrule\n"
            "All & 28 & 4.5 [0.8, 40.6] \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t03b_cfd_swaps.tex": (
            "% source: cfd_carry.by_class.{class_en,swap_long_pct_*,swap_short_pct_*}\n"
            "% source_totals: cfd_carry.totals.{swap_long_pct_*,swap_short_pct_*}\n"
            "\\begin{tabular}{lrr}\n"
            "\\toprule\n"
            " & \\multicolumn{2}{c}{Swap (\\%/yr), median [min, max]} \\\\\n"
            "\\cmidrule(lr){2-3}\n"
            "Asset class & Long & Short \\\\\n"
            "\\midrule\n"
            "Metals \\& Energy & $-$5.22\\% [$-$5.92\\%, $-$4.52\\%] & "
            "2.70\\% [1.72\\%, 3.67\\%] \\\\\n"
            "\\midrule\n"
            "All & $-$5.50\\% [$-$39.50\\%, 10.90\\%] & "
            "0.65\\% [$-$15.90\\%, 34.50\\%] \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t04a_trials_registry.tex": (
            "% source_log: trials.items[*].log_metrics."
            "{n_events,n_trades,sharpe_annualized,sortino_annualized,"
            "profit_factor,max_drawdown_pct,psr,dsr}\n"
            "\\begin{tabular}{rlrrrrrrrr}\n"
            "\\toprule\n"
            "Trial & TF & Events & Trades & Sharpe & Sortino & PF & MaxDD & PSR & DSR \\\\\n"
            "\\midrule\n"
            "1 & 15m & 100 & 50 & $-$0.425 & $-$0.615 & 1.068 & 14.40\\% & 0.626 & 0.291 \\\\\n"
            "2 & 15m & 200 & 100 & 0.232 & 0.172 & 1.068 & 14.40\\% & 0.626 & 0.291 \\\\\n"
            "3 & 15m & 300 & 150 & 0.348 & 0.172 & 1.068 & 14.40\\% & 0.626 & 0.291 \\\\\n"
            "4 & 1h & 400 & 200 & 0.464 & 0.172 & 1.068 & 14.40\\% & 0.626 & 0.291 \\\\\n"
            "5 & 1d & 500 & 250 & 0.580 & 0.172 & -- & 14.40\\% & 0.626 & 0.291 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t04b_trials_recomputed.tex": (
            "% source_recomputed: trials.items[*].recomputed_metrics."
            "{auc_oos,cagr_pct,calmar,cost_execution_mean_bps,gross_ret_mean_bps}\n"
            "% source_baseline: trials.items[*].baseline.{sharpe_annualized,max_drawdown_pct}\n"
            "\\begin{tabular}{rrrrrrrr}\n"
            "\\toprule\n"
            "Trial & AUC & CAGR & Calmar & Exec. cost (bps) & Gross/trade (bps) & "
            "Base Sharpe & Base MaxDD \\\\\n"
            "\\midrule\n"
            "1 & 0.511 & $-$1.25\\% & $-$0.110 & 4.25 & 3.25 & $-$0.500 & 25.00\\% \\\\\n"
            "2 & 0.511 & 0.77\\% & 0.043 & 4.25 & 3.25 & $-$0.500 & 25.00\\% \\\\\n"
            "3 & 0.511 & 0.77\\% & 0.043 & 4.25 & 3.25 & $-$0.500 & 25.00\\% \\\\\n"
            "4 & 0.511 & 0.77\\% & 0.043 & 4.25 & 3.25 & $-$0.500 & 25.00\\% \\\\\n"
            "5 & -- & 0.77\\% & 0.043 & -- & -- & $-$0.500 & 25.00\\% \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t05a_trial5_returns.tex": (
            "% source_reports: trial5.scenarios.{base,conservador}.reports.*\n"
            "\\begin{tabular}{llrrrr}\n"
            "\\toprule\n"
            "Scenario & Portfolio & Sharpe & Sortino & CAGR & Total return \\\\\n"
            "\\midrule\n"
            "Base & TSMOM Strategy & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            " & Always-Long Baseline & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            " & Passive Equal-Exposure & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            "Conservative & TSMOM Strategy & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            " & Always-Long Baseline & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            " & Passive Equal-Exposure & $-$0.004 & $-$0.005 & $-$0.02\\% & $-$0.26\\% \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t05b_trial5_risk.tex": (
            "% source_reports: trial5.scenarios.{base,conservador}.reports.*\n"
            "\\begin{tabular}{llrrrr}\n"
            "\\toprule\n"
            "Scenario & Portfolio & MaxDD & Calmar & PSR & DSR \\\\\n"
            "\\midrule\n"
            "Base & TSMOM Strategy & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            " & Always-Long Baseline & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            " & Passive Equal-Exposure & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            "Conservative & TSMOM Strategy & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            " & Always-Long Baseline & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            " & Passive Equal-Exposure & 21.10\\% & $-$0.001 & 0.495 & 0.012 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t05c_trial5_criteria_base.tex": (
            "% source_checks: trial5.scenarios.base.checks[*].{threshold_num,value_num,passed}\n"
            "\\begin{tabular}{llrl}\n"
            "\\toprule\n"
            "Criterion & Threshold & Value & Result \\\\\n"
            "\\midrule\n"
            "DSR\\_check \\& \\#1 & > 0.95 & 0.033 & Fail \\\\\n"
            "MaxDD vs signal & $\\le$ 11.51\\% & 17.79\\% & Fail \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t05d_trial5_criteria_conservative.tex": (
            "% source_checks: trial5.scenarios.conservador.checks[*]."
            "{threshold_num,value_num,passed}\n"
            "\\begin{tabular}{llrl}\n"
            "\\toprule\n"
            "Criterion & Threshold & Value & Result \\\\\n"
            "\\midrule\n"
            "DSR\\_check \\& \\#1 & > 0.95 & 0.012 & Fail \\\\\n"
            "MaxDD vs signal & $\\le$ 12.34\\% & 21.10\\% & Fail \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t06_trial5_sensitivity.tex": (
            "% source: trial5.scenarios.{base,conservador}.sensitivity[*]."
            "{canonical,perturbed},base.drop_pct\n"
            "\\begin{tabular}{lrrrrr}\n"
            "\\toprule\n"
            "Perturbation & Base Canon. & Base Pert. & Base Drop & "
            "Cons. Canon. & Cons. Pert. \\\\\n"
            "\\midrule\n"
            "L = 202 & 0.121 & 0.059 & 51.2\\% & $-$0.004 & $-$0.074 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t07_diagnostic.tex": (
            "% source_vr: diagnostic.vr[*].{k,vr,z}\n"
            "% source_auc: diagnostic.feature_aucs[*].{feature,auc,ci_low,ci_high}\n"
            "\\begin{tabular}{lrrl}\n"
            "\\toprule\n"
            "Item & Estimate & Stat / Low & Info / High \\\\\n"
            "\\midrule\n"
            "\\multicolumn{4}{l}{\\textbf{Panel A: Lo--MacKinlay Variance Ratio Test}} \\\\\n"
            "\\midrule\n"
            "Horizon (h) & VR(k) & z-stat & Notes \\\\\n"
            "\\midrule\n"
            "2 & 1.008 & 0.64 & Random walk consistent \\\\\n"
            "\\midrule\n"
            "\\multicolumn{4}{l}{\\textbf{Panel B: Single-Feature AUC with "
            "95\\% Bootstrap CI}} \\\\\n"
            "\\midrule\n"
            "Feature & AUC & CI Low & CI High \\\\\n"
            "\\midrule\n"
            "Hurst exponent (500 bars) & 0.482 & 0.464 & 0.497 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t08_ablation_path.tex": (
            "% source: ablation.rows[R0..R6]."
            "{n_trades,sharpe,pf,max_drawdown_pct,auc_oos,psr,dsr}\n"
            "\\begin{tabular}{llrrrrrrr}\n"
            "\\toprule\n"
            "Row & Leaky Levers & Trades & Sharpe & PF & MaxDD & AUC & PSR & DSR \\\\\n"
            "\\midrule\n"
            "R0 & All safe & 100 & 0.500 & 1.250 & 12.34\\% & 0.510 & 0.750 & 0.350 \\\\\n"
            "R1 & All safe & 101 & $-$0.250 & 1.250 & 12.34\\% & 0.511 & 0.750 & 0.350 \\\\\n"
            "R6 & All safe & 106 & 0.440 & 1.250 & 12.34\\% & 0.516 & 0.750 & 0.350 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
        "t09_ablation_loo.tex": (
            "% source: ablation.rows[R6,L-K..L-C]."
            "{sharpe,delta_sharpe_vs_r6,auc,delta_auc_vs_r6}\n"
            "\\begin{tabular}{llrrrrrrr}\n"
            "\\toprule\n"
            "Row & Relaxed Lever & Trades & Sharpe & $\\Delta$ Sharpe & AUC & "
            "$\\Delta$ AUC & PSR & DSR \\\\\n"
            "\\midrule\n"
            "R6 & All safe & 106 & 0.440 & 0.120 & 0.516 & 0.006 & 0.750 & 0.350 \\\\\n"
            "L-K & All safe & 107 & 0.430 & 0.140 & 0.517 & 0.007 & 0.750 & 0.350 \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
        ),
    }
    for fname, expected_tex in expected_golden.items():
        assert tables[fname] == expected_tex, fname

    assert tables["t10_noise_floor.tex"].startswith(
        "% source_summary: noise_floor.summary[*].{sharpe_annualized,auc_oos}."
        "{metric,n_pos,n_neg,distinguishable}\n"
        "% source_r6: noise_floor.r6_distribution.sharpe_annualized."
        "{registered_value,rank_ascending,n_seeds}\n"
        "\\begin{tabular}{lclclcl}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{Sharpe} & \\multicolumn{3}{c}{AUC} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Row & Mean $\\pm$ SD & Signs & Dist. & Mean $\\pm$ SD & Signs & Dist. \\\\\n"
    )
    assert (
        "R6 audited (trial 4) & Reg: 0.116 & Rank 3/20 & -- & -- & -- & -- \\\\\n"
    ) in tables["t10_noise_floor.tex"]

    # Verifica determinismo e invariantes estructurales en las 15 tablas.
    assert tables == render_all_tables(summary)
    for fname, tex in tables.items():
        _check_balanced_braces(tex)
        assert "\\begin{table}" not in tex
        assert "\\caption" not in tex
        assert "\\label" not in tex
        assert "\\hline" not in tex and "\\cline" not in tex
        assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
        col_match = re.search(r"\\begin\{tabular\}\{([^}]+)\}", tex)
        assert col_match is not None and "|" not in col_match.group(1)
        assert not re.search(r"\b(nan|none|inf)\b", tex, re.IGNORECASE), fname
        for raw_line in tex.splitlines():
            if raw_line.strip().startswith("%"):
                continue
            assert not re.search(r"(?<!\\)[%#]", raw_line), f"Sin escapar en {fname}: {raw_line}"
            outside_math = re.sub(r"\$[^$]*\$", "", raw_line)
            assert not re.search(r"(?<!\\)_", outside_math), f"`_` sin escapar: {raw_line}"
            for idx_amp in [m.start() for m in re.finditer(r"&", raw_line)]:
                is_escaped = idx_amp > 0 and raw_line[idx_amp - 1] == "\\"
                is_col_sep = idx_amp > 0 and raw_line[idx_amp - 1] == " "
                assert is_escaped or is_col_sep, f"`&` sin escapar en {fname}: {raw_line}"
        assert "--" in tables["t04a_trials_registry.tex"]  # PF None -> --
        assert "--" in tables["t04b_trials_recomputed.tex"]  # None/NaN -> --


def test_macros_regex_uniqueness_and_scalar_values() -> None:
    """Todas las macros cumplen `^\\\\[A-Za-z]+$`, son únicas y tienen valor numérico o fecha."""
    summary = _make_small_summary()
    specs = build_macro_specs()
    tex = render_macros(summary)
    _check_balanced_braces(tex)
    matches = re.findall(r"^\\newcommand\{([^}]+)\}\{(.+)\}$", tex, re.MULTILINE)
    assert len(matches) == len(specs)

    names = [m[0] for m in matches]
    assert len(set(names)) == len(names)
    for name, val in matches:
        assert MACRO_NAME_REGEX.fullmatch(name), f"Nombre inválido: {name}"
        assert not val.startswith("-"), f"Ninguna macro puede empezar por '-': {name}={val}"
        is_num = bool(re.fullmatch(r"(?:\$-\$)?\d+(?:\.\d+)?", val))
        is_sci = bool(re.fullmatch(r"\$-?\d+(?:\.\d+)? \\times 10\^\{-?\d+\}\$", val))
        is_date = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", val))
        assert is_num or is_sci or is_date, f"Valor inválido en {name}: {val}"

    assert "\\newcommand{\\TrialOneSharpe}{$-$0.425}" in tex
    assert "\\newcommand{\\GapThresholdHoursIntraday}{84}" in tex
    assert "\\newcommand{\\GapThresholdHoursDaily}{144}" in tex
    assert "\\newcommand{\\TrialFourStrictSharpe}{0.1161157}" in tex
    assert "\\newcommand{\\TrialFourStrictDsr}{0.290599}" in tex
    assert "\\newcommand{\\TrialFourSharpeDelta}{$8.70 \\times 10^{-7}$}" in tex
    assert _format_macro_value(-5, MacroSpec("\\X", (), None, "int")) == "$-$5"
    assert _format_macro_value(-8.7e-7, MacroSpec("\\Y", (), 2, "sci")) == (
        "$-8.70 \\times 10^{-7}$"
    )

    for required in (
        "\\TrialOneSharpe",
        "\\TrialFourAuc",
        "\\TrialFiveDsr",
        "\\TrialFourNoiseMean",
        "\\TrialFourNoisePercentile",
        "\\TrialFourNoiseDsrMax",
        "\\AblationRZeroSharpe",
        "\\AblationLKalmanSharpe",
        "\\AblationRSixSharpe",
        "\\MutationsKilled",
        "\\CarrySnapshotDate",
        "\\DsrThreshold",
        "\\HoldoutBoundaryMinutesOneHour",
        "\\GapThresholdHoursIntraday",
        "\\GapThresholdHoursDaily",
        "\\TrialFourStrictSharpe",
        "\\TrialFourStrictDsr",
        "\\TrialFourSharpeDelta",
    ):
        assert required in names


def test_traceability_synthetic_and_cli_verify_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cada cifra de .tex/macros existe en `metrics_summary.json`; determinismo y `--verificar`."""
    synth_summary = _make_small_summary()
    tables = render_all_tables(synth_summary)
    macros = render_macros(synth_summary)
    _assert_traceable(tables, macros, synth_summary)

    # Determinismo de build_metrics_summary.py y build_tables.py con --verificar.
    env = _prepare_synthetic_env(tmp_path / "cli")
    monkeypatch.setattr(cli_metrics, "_git_commit_if_clean", lambda _r, require_clean: "d" * 40)
    out_json = tmp_path / "metrics_summary.json"
    out_csv = tmp_path / "trial5_curves.csv"
    out_json2 = tmp_path / "metrics_summary_2.json"
    out_csv2 = tmp_path / "trial5_curves_2.csv"
    assert _run_cli_on_env(env, out_json, out_csv) == 0
    assert _run_cli_on_env(env, out_json2, out_csv2) == 0

    j_first = json.loads(out_json.read_text(encoding="utf-8"))
    j_second = json.loads(out_json2.read_text(encoding="utf-8"))
    same_runs, same_diffs = cli_metrics.compare_metrics_summary_json(
        j_first, j_second, tolerance=0.0
    )
    assert same_runs, same_diffs
    assert out_csv.read_text(encoding="utf-8") == out_csv2.read_text(encoding="utf-8")

    raw_json = out_json.read_text(encoding="utf-8")
    assert "c:\\" not in raw_json.lower() and "c:/" not in raw_json.lower()
    assert "users" not in raw_json.lower()
    user = getpass.getuser().strip()
    if len(user) >= 3:
        assert user.lower() not in raw_json.lower()
    json.dumps(json.loads(raw_json), allow_nan=False)

    # Verificar JSON + CSV (REPRODUCIDO -> NO COINCIDE al alterar).
    capsys.readouterr()
    exit_ok = cli_metrics.run_cli(
        xau_15m=env["xau_15m"],
        xau_1h=env["xau_1h"],
        xau_1d=env["xau_1d"],
        log_path=env["log"],
        seal_path=env["seal"],
        out_path=out_json,
        curves_out=out_csv,
        ablation_path=env["ablation"],
        noise_path=env["noise"],
        mutation_path=env["mutation"],
        cfd_csv_path=env["cfd"],
        etf_csv_path=env["etf"],
        etf_corr_path=env["corr"],
        etf_gran_path=env["gran"],
        etf_manifest_path=env["manifest"],
        verify=True,
        repo_root=REPO_ROOT,
        trial5_runner=lambda: env["t5_res"],
        trial5_curves_fn=lambda: env["t5_curves"],
    )
    assert exit_ok == 0
    assert "REPRODUCIDO" in capsys.readouterr().out

    # Tablas desde JSON sintético + --verificar (limpia todos los archivos legado).
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    legacy_paths = [tables_dir / fname for fname in cli_tables.LEGACY_TABLE_FILES]
    for legacy_path in legacy_paths:
        legacy_path.write_text("% legacy\n", encoding="utf-8")
    assert cli_tables.run_cli(summary_path=out_json, out_dir=tables_dir, repo_root=REPO_ROOT) == 0
    for legacy_path in legacy_paths:
        assert not legacy_path.exists()
    capsys.readouterr()
    assert (
        cli_tables.run_cli(
            summary_path=out_json, out_dir=tables_dir, verify=True, repo_root=REPO_ROOT
        )
        == 0
    )
    assert "REPRODUCIDO" in capsys.readouterr().out

    # Si reaparece algún archivo legado -> NO COINCIDE.
    for legacy_path in legacy_paths:
        legacy_path.write_text("% stale\n", encoding="utf-8")
        assert (
            cli_tables.run_cli(
                summary_path=out_json, out_dir=tables_dir, verify=True, repo_root=REPO_ROOT
            )
            == 1
        )
        assert "NO COINCIDE" in capsys.readouterr().out
        legacy_path.unlink()

    # Alterar una tabla -> NO COINCIDE.
    t01_path = tables_dir / "t01_safeguards_mutations.tex"
    t01_path.write_text(t01_path.read_text(encoding="utf-8") + "% extra\n", encoding="utf-8")
    assert (
        cli_tables.run_cli(
            summary_path=out_json, out_dir=tables_dir, verify=True, repo_root=REPO_ROOT
        )
        == 1
    )
    assert "NO COINCIDE" in capsys.readouterr().out

    # Alterar JSON resumen -> NO COINCIDE.
    tampered_obj = json.loads(raw_json)
    tampered_obj["cfd_carry"]["n_symbols"] = 999
    tampered_str = json.dumps(tampered_obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_json.write_text(tampered_str, encoding="utf-8")
    exit_bad = cli_metrics.run_cli(
        xau_15m=env["xau_15m"],
        xau_1h=env["xau_1h"],
        xau_1d=env["xau_1d"],
        log_path=env["log"],
        seal_path=env["seal"],
        out_path=out_json,
        curves_out=out_csv,
        ablation_path=env["ablation"],
        noise_path=env["noise"],
        mutation_path=env["mutation"],
        cfd_csv_path=env["cfd"],
        etf_csv_path=env["etf"],
        etf_corr_path=env["corr"],
        etf_gran_path=env["gran"],
        etf_manifest_path=env["manifest"],
        verify=True,
        repo_root=REPO_ROOT,
        trial5_runner=lambda: env["t5_res"],
        trial5_curves_fn=lambda: env["t5_curves"],
    )
    assert exit_bad == 1
    assert "NO COINCIDE" in capsys.readouterr().out
    assert out_json.read_text(encoding="utf-8") == tampered_str


@pytest.mark.skipif(
    not Path("paper/metrics_summary.json").exists()
    or not Path("paper/tables/macros.tex").exists()
    or not all((Path("paper/tables") / f).exists() for f in TABLE_FILENAMES),
    reason="Requiere salida regenerada en paper/metrics_summary.json y paper/tables/",
)
def test_real_tables_and_macros_fully_traceable_to_metrics_summary() -> None:
    """En artefactos reales, todas las tablas/macros cumplen sintaxis y trazabilidad."""
    for legacy in cli_tables.LEGACY_TABLE_FILES:
        assert not (Path("paper/tables") / legacy).exists(), legacy
    real_summary = json.loads(Path("paper/metrics_summary.json").read_text(encoding="utf-8"))
    real_tables = {
        fname: (Path("paper/tables") / fname).read_text(encoding="utf-8")
        for fname in TABLE_FILENAMES
    }
    real_macros = Path("paper/tables/macros.tex").read_text(encoding="utf-8")
    _check_balanced_braces(real_macros)
    matches = re.findall(r"^\\newcommand\{([^}]+)\}\{(.+)\}$", real_macros, re.MULTILINE)
    assert len(matches) == len(build_macro_specs())
    assert all(not val.startswith("-") for _name, val in matches)
    for fname, tex in real_tables.items():
        _check_balanced_braces(tex)
        assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
        assert "\\hline" not in tex and "\\cline" not in tex
        assert not re.search(r"\b(nan|none|inf)\b", tex, re.IGNORECASE), fname
    _assert_traceable(real_tables, real_macros, real_summary)


@pytest.mark.skipif(
    not Path("paper/metrics_summary.json").exists()
    or not Path("paper/mutations/catalogue.json").exists(),
    reason="Requiere paper/metrics_summary.json y paper/mutations/catalogue.json",
)
def test_compact_vertical_tables_widths_threats_split_and_clean_columns() -> None:
    """Valida Bloque 4: ancho <= 100 en 5 tablas, amenazas T01, macros T02, T04a/b y T10."""
    real_summary = json.loads(Path("paper/metrics_summary.json").read_text(encoding="utf-8"))
    catalogue = json.loads(Path("paper/mutations/catalogue.json").read_text(encoding="utf-8"))
    tables = render_all_tables(real_summary)
    macros = render_macros(real_summary)
    _assert_traceable(tables, macros, real_summary)

    # Regla de ancho <= 100 aplicada a las 5 tablas rediseñadas.
    redesigned = (
        "t01_safeguards_mutations.tex",
        "t02_data_sources.tex",
        "t04a_trials_registry.tex",
        "t04b_trials_recomputed.tex",
        "t10_noise_floor.tex",
    )
    for fname in redesigned:
        width = estimate_table_width(tables[fname])
        assert width <= 100, f"{fname} supera ancho 100: {width}"

    # Sin rastros de archivos/columnas eliminadas.
    assert "t04_trials.tex" not in TABLE_FILENAMES
    for fname, tex in tables.items():
        assert "Modules" not in tex, fname
        assert "Alignment" not in tex, fname

    # T01: 4 columnas, amenaza del primer mutante en catalogue.json, conteos exactos.
    t01 = tables["t01_safeguards_mutations.tex"]
    assert "\\begin{tabular}{llrr}" in t01
    assert "Safeguard & Representative threat & Detected & Equiv. \\\\" in t01
    first_mutant_threat: dict[str, str] = {}
    for mut in catalogue["mutants"]:
        sg = mut["safeguard"]
        if sg not in first_mutant_threat:
            first_mutant_threat[sg] = mut["threat"]
    t01_rows: dict[str, list[str]] = {}
    for line in t01.splitlines():
        st = line.strip()
        if not st or st.startswith("%") or st.startswith("\\"):
            continue
        if st.startswith("Safeguard &"):
            continue
        cells = [c.strip() for c in st.removesuffix("\\\\").strip().split(" & ")]
        t01_rows[cells[0]] = cells
    by_sg = real_summary["mutations"]["summary"]["by_safeguard"]
    assert set(t01_rows) == {escape_latex(safeguard_label(sg)) for sg in by_sg} | {"Total"}
    for sg, entry in by_sg.items():
        lbl = escape_latex(safeguard_label(sg))
        cells = t01_rows[lbl]
        assert len(cells) == 4
        expected_threat = first_mutant_threat[sg][:1].upper() + first_mutant_threat[sg][1:]
        assert cells[1] == escape_latex(expected_threat)
        assert ";" not in cells[1] and "etc." not in cells[1]
        assert cells[2] == f"{entry['killed']}/{entry['non_equivalent_total']}"
        assert cells[3] == str(entry["equivalent"])
    totals = real_summary["mutations"]["summary"]["totals"]
    assert t01_rows["Total"] == [
        "Total",
        "All catalogued leakage/cost threats",
        f"{totals['killed']}/{totals['non_equivalent_total']}",
        str(totals["equivalent"]),
    ]

    # T02: 5 columnas sin Alignment/Nasdaq/sufijo " d", + macros nuevas de umbral de hueco.
    t02 = tables["t02_data_sources.tex"]
    assert "\\begin{tabular}{llrrr}" in t02
    assert "Series & Research window & Bars & Gaps & Longest gap (days) \\\\" in t02
    assert "Nasdaq" not in t02
    assert not re.search(r"\d d\b", t02)
    h_intra = round(float(real_summary["data_audit"]["xau"]["1h"]["hole_threshold_hours"]))
    h_daily = round(float(real_summary["data_audit"]["xau"]["1d"]["hole_threshold_hours"]))
    assert f"\\newcommand{{\\GapThresholdHoursIntraday}}{{{h_intra}}}" in macros
    assert f"\\newcommand{{\\GapThresholdHoursDaily}}{{{h_daily}}}" in macros

    # T04a y T04b: columnas completas repartidas + Gross/trade (bps) (-- en ensayo 5).
    t04a = tables["t04a_trials_registry.tex"]
    t04b = tables["t04b_trials_recomputed.tex"]
    assert "\\begin{tabular}{rlrrrrrrrr}" in t04a
    assert "Trial & TF & Events & Trades & Sharpe & Sortino & PF & MaxDD & PSR & DSR \\\\" in t04a
    assert "\\begin{tabular}{rrrrrrrr}" in t04b
    assert (
        "Trial & AUC & CAGR & Calmar & Exec. cost (bps) & Gross/trade (bps) & "
        "Base Sharpe & Base MaxDD \\\\"
    ) in t04b
    trial5_row = next(ln for ln in t04b.splitlines() if ln.startswith("5 & "))
    trial5_cells = [c.strip() for c in trial5_row.removesuffix("\\\\").strip().split(" & ")]
    assert trial5_cells[1] == "--"
    assert trial5_cells[4] == "--"
    assert trial5_cells[5] == "--"

    # T10: opción A (cabecera agrupada 2 filas), sin p-valores, `--` en R5/R6, n_pos/n_neg.
    t10 = tables["t10_noise_floor.tex"]
    assert "\\begin{tabular}{lclclcl}" in t10
    assert " & \\multicolumn{3}{c}{Sharpe} & \\multicolumn{3}{c}{AUC} \\\\" in t10
    assert "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}" in t10
    assert "Row & Mean $\\pm$ SD & Signs & Dist. & Mean $\\pm$ SD & Signs & Dist. \\\\" in t10
    assert "SR $p$" not in t10 and "AUC $p$" not in t10
    nf_sum = real_summary["noise_floor"]["summary"]
    asymmetric_checked = 0
    for rid, sr_auc in nf_sum.items():
        row_line = next(ln for ln in t10.splitlines() if ln.startswith(f"{rid} & "))
        cells = [c.strip() for c in row_line.removesuffix("\\\\").strip().split(" & ")]
        assert len(cells) == 7
        sr = sr_auc["sharpe_annualized"]
        auc = sr_auc["auc_oos"]
        if rid in ("R5", "R6"):
            assert cells[2] == "--"
            assert cells[5] == "--"
        else:
            assert cells[2] == f"{sr['n_pos']}/{sr['n_neg']}"
            assert cells[5] == f"{auc['n_pos']}/{auc['n_neg']}"
            if sr["n_pos"] != sr["n_neg"]:
                asymmetric_checked += 1
    assert asymmetric_checked >= 1
    r6_sr = real_summary["noise_floor"]["r6_distribution"]["sharpe_annualized"]
    expected_r6_row = (
        f"R6 audited (trial 4) & Reg: {r6_sr['registered_value']:.3f} & "
        f"Rank {r6_sr['rank_ascending']}/{r6_sr['n_seeds']} & -- & -- & -- & -- \\\\"
    )
    assert expected_r6_row in t10


def _parse_data_rows(tex: str, *, skip_headers: tuple[str, ...]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in tex.splitlines():
        st = line.strip()
        if (
            not st
            or st.startswith("%")
            or st.startswith("\\")
            or st.startswith("& \\multicolumn")
            or any(st.startswith(h) for h in skip_headers)
        ):
            continue
        rows.append([c.strip() for c in re.split(r"(?<!\\)&", st.removesuffix("\\\\"))])
    return rows


@pytest.mark.skipif(
    not Path("paper/metrics_summary.json").exists(),
    reason="Requiere paper/metrics_summary.json",
)
def test_split_carry_trial5_and_sensitivity_widths_and_lossless() -> None:
    """Valida Bloque 12b: anchos <= 90, splits sin pérdida, umbrales por escenario y T06."""
    real_summary = json.loads(Path("paper/metrics_summary.json").read_text(encoding="utf-8"))
    tables = render_all_tables(real_summary)
    macros = render_macros(real_summary)
    _assert_traceable(tables, macros, real_summary)

    # Catálogo y archivos obsoletos eliminados.
    assert len(TABLE_FILENAMES) == 15
    for obsolete in ("t03_cfd_carry.tex", "t05a_trial5_metrics.tex", "t05b_trial5_criteria.tex"):
        assert obsolete not in TABLE_FILENAMES

    # Regla de ancho <= 90 en las 6 tablas nuevas y T06 recortada.
    target_files = (
        "t03a_cfd_spreads.tex",
        "t03b_cfd_swaps.tex",
        "t05a_trial5_returns.tex",
        "t05b_trial5_risk.tex",
        "t05c_trial5_criteria_base.tex",
        "t05d_trial5_criteria_conservative.tex",
        "t06_trial5_sensitivity.tex",
    )
    for fname in target_files:
        width = estimate_table_width(tables[fname])
        assert width <= 90, f"{fname} supera ancho 90: {width}"

    # T03a U T03b: todas las cifras de carry sin snapshot_date y sin permutar Long/Short.
    carry = real_summary["cfd_carry"]
    t03a = tables["t03a_cfd_spreads.tex"]
    t03b = tables["t03b_cfd_swaps.tex"]
    for tex in (t03a, t03b):
        assert "snapshot" not in tex.lower()
        assert carry["snapshot_date"] not in tex
    assert "\\begin{tabular}{lrr}" in t03a
    assert "Asset class & N & Spread (bps), median [min, max] \\\\" in t03a
    assert "\\begin{tabular}{lrr}" in t03b
    assert " & \\multicolumn{2}{c}{Swap (\\%/yr), median [min, max]} \\\\" in t03b
    assert "\\cmidrule(lr){2-3}" in t03b
    assert "Asset class & Long & Short \\\\" in t03b

    rows_3a = _parse_data_rows(t03a, skip_headers=("Asset class &",))
    rows_3b = _parse_data_rows(t03b, skip_headers=("Asset class &",))
    expected_cfd = [*carry["by_class"], {"class_en": "All", **carry["totals"]}]
    assert len(rows_3a) == len(expected_cfd)
    assert len(rows_3b) == len(expected_cfd)
    pct = "\\%"
    for item, c3a, c3b in zip(expected_cfd, rows_3a, rows_3b, strict=True):
        cls_exp = escape_latex(item["class_en"])
        assert c3a[0] == cls_exp and c3b[0] == cls_exp
        assert c3a[1] == fmt_int(item["n_symbols"])
        assert c3a[2] == (
            f"{fmt_num(item['spread_bps_median'], 1)} "
            f"[{fmt_num(item['spread_bps_min'], 1)}, {fmt_num(item['spread_bps_max'], 1)}]"
        )
        assert c3b[1] == (
            f"{fmt_num(item['swap_long_pct_median'], 2, suffix=pct)} "
            f"[{fmt_num(item['swap_long_pct_min'], 2, suffix=pct)}, "
            f"{fmt_num(item['swap_long_pct_max'], 2, suffix=pct)}]"
        )
        assert c3b[2] == (
            f"{fmt_num(item['swap_short_pct_median'], 2, suffix=pct)} "
            f"[{fmt_num(item['swap_short_pct_min'], 2, suffix=pct)}, "
            f"{fmt_num(item['swap_short_pct_max'], 2, suffix=pct)}]"
        )

    # T05a (rendimiento) U T05b (riesgo): cobertura completa de 8 métricas x 2 x 3 carteras.
    t05a = tables["t05a_trial5_returns.tex"]
    t05b = tables["t05b_trial5_risk.tex"]
    assert "Scenario & Portfolio & Sharpe & Sortino & CAGR & Total return \\\\" in t05a
    assert "Scenario & Portfolio & MaxDD & Calmar & PSR & DSR \\\\" in t05b
    rows_5a = _parse_data_rows(t05a, skip_headers=("Scenario &",))
    rows_5b = _parse_data_rows(t05b, skip_headers=("Scenario &",))
    expected_pairs = [
        (sc_key, r_key, sc_lbl if r_key == "estrategia" else "", r_lbl)
        for sc_key, sc_lbl in (("base", "Base"), ("conservador", "Conservative"))
        for r_key, r_lbl in (
            ("estrategia", "TSMOM Strategy"),
            ("valor_senal", "Always-Long Baseline"),
            ("pasiva", "Passive Equal-Exposure"),
        )
    ]
    assert len(rows_5a) == 6 and len(rows_5b) == 6
    scenarios = real_summary["trial5"]["scenarios"]
    for (sc_key, r_key, sc_lbl, r_lbl), c5a, c5b in zip(
        expected_pairs, rows_5a, rows_5b, strict=True
    ):
        rep = scenarios[sc_key]["reports"][r_key]
        assert c5a[0] == sc_lbl and c5a[1] == r_lbl
        assert c5b[0] == sc_lbl and c5b[1] == r_lbl
        assert c5a[2:] == [
            fmt_num(rep["sharpe_annualized"], 3),
            fmt_num(rep["sortino_annualized"], 3),
            fmt_num(rep["cagr_pct"], 2, suffix="\\%"),
            fmt_num(rep["total_return_pct"], 2, suffix="\\%"),
        ]
        assert c5b[2:] == [
            fmt_num(rep["max_drawdown_pct"], 2, suffix="\\%"),
            fmt_num(rep["calmar"], 3),
            fmt_num(rep["psr"], 3),
            fmt_num(rep["dsr"], 3),
        ]

    # T05c U T05d: criterios, resultados y umbrales específicos de cada escenario.
    t05c = tables["t05c_trial5_criteria_base.tex"]
    t05d = tables["t05d_trial5_criteria_conservative.tex"]
    assert "\\begin{tabular}{llrl}" in t05c and "\\begin{tabular}{llrl}" in t05d
    assert "Criterion & Threshold & Value & Result \\\\" in t05c
    assert "Criterion & Threshold & Value & Result \\\\" in t05d
    pct_ids = ("maxdd_vs_signal", "cagr_vs_signal", "positive_years", "sensitivity")
    for sc_key, tex in (("base", t05c), ("conservador", t05d)):
        checks = scenarios[sc_key]["checks"]
        rows_crit = _parse_data_rows(tex, skip_headers=("Criterion &",))
        assert len(rows_crit) == len(checks)
        for ck, cells in zip(checks, rows_crit, strict=True):
            cid = str(ck["id"])
            is_pct = cid in pct_ids
            dec = 2 if cid in ("maxdd_vs_signal", "cagr_vs_signal") else (1 if is_pct else 3)
            suf = "\\%" if is_pct else ""
            assert cells[0] == escape_latex(ck["label_en"])
            assert cells[2] == fmt_num(ck["value_num"], dec, suffix=suf)
            assert cells[3] == ("Pass" if ck["passed"] else "Fail")
            if cid == "calmar_vs_signal":
                assert cells[1] == f"$\\ge$ {fmt_num(ck['threshold_num'], 3)}"
            elif cid == "cagr_vs_signal":
                cagr_txt = fmt_num(ck["threshold_num"], 2, suffix=pct)
                assert cells[1] == f"$\\ge$ {cagr_txt} (> 0)"
            elif cid == "maxdd_vs_signal":
                assert cells[1] == f"$\\le$ {fmt_num(ck['threshold_num'], 2, suffix=pct)}"
    # Valores diferenciados explícitos en ambos escenarios reales.
    assert "Calmar vs signal baseline & $\\ge$ 0.411 & 0.043 & Fail \\\\" in t05c
    assert "CAGR vs signal baseline & $\\ge$ 2.52\\% (> 0) & 0.77\\% & Fail \\\\" in t05c
    assert "Calmar vs signal baseline & $\\ge$ 0.406 & $-$0.001 & Fail \\\\" in t05d
    assert "CAGR vs signal baseline & $\\ge$ 2.49\\% (> 0) & $-$0.02\\% & Fail \\\\" in t05d

    # T06: sin Cons. Drop y preservando las 6 columnas restantes.
    t06 = tables["t06_trial5_sensitivity.tex"]
    assert "\\begin{tabular}{lrrrrr}" in t06
    assert "Cons. Drop" not in t06
    assert (
        "Perturbation & Base Canon. & Base Pert. & Base Drop & "
        "Cons. Canon. & Cons. Pert. \\\\"
    ) in t06
    rows_6 = _parse_data_rows(t06, skip_headers=("Perturbation &",))
    base_sens = scenarios["base"]["sensitivity"]
    cons_sens = scenarios["conservador"]["sensitivity"]
    assert len(rows_6) == len(base_sens)
    for b_row, c_row, cells in zip(base_sens, cons_sens, rows_6, strict=True):
        assert cells[1:] == [
            fmt_num(b_row["canonical_sharpe"], 3),
            fmt_num(b_row["perturbed_sharpe"], 3),
            fmt_num(b_row["drop_pct"], 1, suffix="\\%"),
            fmt_num(c_row["canonical_sharpe"], 3),
            fmt_num(c_row["perturbed_sharpe"], 3),
        ]


