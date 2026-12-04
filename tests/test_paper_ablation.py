"""Pruebas del estudio de ablación de sesgos (Bloque 1 del artículo).

Reutiliza `random_walk` y `FAST` de `tests/test_experiments.py` añadiendo una
columna `spread_close` sintética con semilla fija para probar la palanca de costos.
"""

from __future__ import annotations

import ast
import dataclasses
import getpass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.data.fetcher import load_ohlcv
from gold_quant_bot.experiments import run as run_mod
from gold_quant_bot.experiments.holdout import (
    DEFAULT_SEAL_PATH,
    HoldoutSeal,
    research_slice,
    seal_holdout,
)
from gold_quant_bot.experiments.run import (
    DEFAULT_LOG_PATH,
    REPRODUCED_METRICS,
    ExperimentConfig,
    append_log,
    read_log,
    run_experiment,
)
from gold_quant_bot.features.kalman import kalman_trend
from gold_quant_bot.features.pipeline import build_features
from gold_quant_bot.features.volatility import atr, log_returns
from gold_quant_bot.models.cv import WalkForward, embargo_for, label_intervals
from gold_quant_bot.models.labeling import triple_barrier_labels
from gold_quant_bot.models.regime import RegimeModel, filter_regime_probs, fit_regime_hmm
from gold_quant_bot.paper import ablation as ablation_mod
from gold_quant_bot.paper.ablation import (
    LEVER_ORDER,
    build_ablation_features,
    build_ablation_specs,
    make_ablation_fold_features,
    run_ablation_backtest,
    run_ablation_study,
    verify_r6_reproduction,
)
from gold_quant_bot.paper.leaky import UnpurgedKFold, hmm_smooth_probs, kalman_rts_trend
from paper.scripts import run_ablation as cli_mod
from tests.test_experiments import FAST, random_walk

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def synth_seal(tmp_path: Path) -> HoldoutSeal:
    """Sello sintético equivalente al patrón de `tests/test_experiments.py`."""
    future = pd.date_range("2030-01-01", periods=2, freq="D", tz="UTC")
    return seal_holdout(
        future.append(future + pd.DateOffset(years=2)), seal_path=tmp_path / "s.json"
    )


def _with_synthetic_spread(ohlc: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
    """Añade columnas `spread_close`, `bid_close`, `ask_close` sintéticas con semilla fija."""
    rng = np.random.default_rng(seed)
    spread = np.round(rng.uniform(0.0, 0.08, size=len(ohlc)), 4)
    half = spread / 2.0
    return ohlc.assign(
        spread_close=spread,
        bid_close=ohlc["close"] - half,
        ask_close=ohlc["close"] + half,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_log(data: pd.DataFrame, seal_obj: HoldoutSeal, log_path: Path) -> pd.DataFrame:
    """Genera un log sintético de 4 ensayos para probar el CLI sin tocar el log real."""
    for idx in range(1, 5):
        cfg = dataclasses.replace(
            FAST,
            hypothesis=f"ensayo sintético {idx}",
            cusum_mult=1.5 + 0.1 * (4 - idx),
        )
        prior = read_log(log_path) if log_path.exists() else None
        res = run_experiment(data, cfg, seal=seal_obj, prior_log=prior)
        append_log(res.row, log_path)
    return read_log(log_path)


# --- 1. RTS -----------------------------------------------------------------------


def test_rts_forward_matches_filter_terminal_equals_and_fails_truncation() -> None:
    """La pasada RTS hacia delante iguala a `kalman_trend`, el final coincide y falla truncación."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    log_p = pd.Series(np.log(1900.0) + np.cumsum(rng.normal(0.0, 0.002, 300)), index=idx)
    log_p.iloc[[0, 1, 120, 121]] = np.nan

    causal = kalman_trend(log_p, process_var=1e-7, obs_var=1e-5)
    rts = kalman_rts_trend(log_p, process_var=1e-7, obs_var=1e-5)

    # Mismas columnas e innovaciones exactas del filtro hacia delante.
    assert list(rts.columns) == list(causal.columns)
    for col in ("kf_innov", "kf_innov_std", "kf_zscore"):
        pd.testing.assert_series_equal(rts[col], causal[col], check_exact=True)

    # En la última observación, suavizado = filtrado.
    assert rts["kf_level"].iloc[-1] == pytest.approx(causal["kf_level"].iloc[-1], abs=1e-12)
    assert rts["kf_velocity"].iloc[-1] == pytest.approx(causal["kf_velocity"].iloc[-1], abs=1e-12)

    # Control negativo: `kalman_trend` pasa truncación exacta; `kalman_rts_trend` debe fallar.
    cut = 150
    pd.testing.assert_frame_equal(
        kalman_trend(log_p.iloc[:cut], process_var=1e-7, obs_var=1e-5),
        causal.iloc[:cut],
        check_exact=True,
    )
    partial_rts = kalman_rts_trend(log_p.iloc[:cut], process_var=1e-7, obs_var=1e-5)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(partial_rts, rts.iloc[:cut])


# --- 2. predict_proba reconstruido ------------------------------------------------


def test_hmm_smooth_matches_last_step_and_fails_truncation() -> None:
    """`hmm_smooth_probs` iguala la última fila de `filter_regime_probs` y falla truncación."""
    rng = np.random.default_rng(7)
    ret = np.concatenate([rng.normal(0.0, 0.0005, 180), rng.normal(0.0, 0.003, 180)])
    idx = pd.date_range("2024-01-01", periods=ret.size, freq="1h", tz="UTC")
    frame = pd.DataFrame({"log_ret": ret}, index=idx)

    model = fit_regime_hmm(frame.iloc[:240], n_states=2, seed=0)
    fwd = filter_regime_probs(model, frame)
    bwd = hmm_smooth_probs(model, frame)

    assert list(bwd.columns) == list(fwd.columns)
    np.testing.assert_allclose(
        bwd[["regime_p0", "regime_p1"]].iloc[-1].to_numpy(),
        fwd[["regime_p0", "regime_p1"]].iloc[-1].to_numpy(),
        atol=1e-9,
    )

    # Filas NaN se omiten en `predict_proba` y conservan NaN al reindexar.
    with_nans = frame.copy()
    with_nans.iloc[[0, 50]] = np.nan
    bwd_nan = hmm_smooth_probs(model, with_nans)
    assert bwd_nan.iloc[0].isna().all()
    assert bwd_nan.iloc[50].isna().all()

    # Control negativo: `filter_regime_probs` pasa truncación; `hmm_smooth_probs` falla.
    cuts = (180, 181, 182)
    for cut in cuts:
        pd.testing.assert_frame_equal(
            filter_regime_probs(model, frame.iloc[:cut]),
            fwd.iloc[:cut],
            check_exact=True,
        )
    max_diff = max(
        float(
            (
                hmm_smooth_probs(model, frame.iloc[:cut])["regime_p0"]
                - bwd["regime_p0"].iloc[:cut]
            )
            .abs()
            .max()
        )
        for cut in cuts
    )
    assert max_diff > 1e-4


# --- 3. HF con toda la muestra ----------------------------------------------------


def test_full_sample_hmm_fit_changes_past_probs_negative_control() -> None:
    """Ajustar el HMM con toda la muestra altera probabilidades del pasado al añadir futuro."""
    rng = np.random.default_rng(19)
    early = rng.normal(0.0, 0.001, 250)
    late = rng.normal(0.0, 0.008, 250)
    idx_short = pd.date_range("2024-01-01", periods=250, freq="1h", tz="UTC")
    idx_long = pd.date_range("2024-01-01", periods=500, freq="1h", tz="UTC")
    s_short = pd.Series(early, index=idx_short, name="log_ret")
    s_long = pd.Series(np.concatenate([early, late]), index=idx_long, name="log_ret")

    build_short = make_ablation_fold_features(
        s_short, cv_leaky=False, hf_leaky=True, hi_leaky=False, n_states=2, seed=0
    )
    build_long = make_ablation_fold_features(
        s_long, cv_leaky=False, hf_leaky=True, hi_leaky=False, n_states=2, seed=0
    )
    probs_short = build_short(idx_short[:100], idx_short[120])
    probs_long = build_long(idx_short[:100], idx_short[120]).iloc[:250]

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(probs_short, probs_long)


# --- 4. KFold con fuga vs WalkForward ---------------------------------------------


def test_unpurged_kfold_contains_future_and_overlapping_train_intervals() -> None:
    """`UnpurgedKFold` mezcla futuro y solapes en entrenamiento; `WalkForward` ninguno."""
    data = random_walk(n=1500, seed=5)
    ret = log_returns(data["close"])
    vol = ret.rolling(40, min_periods=40).std()
    events = data.index[45::2]
    atr_like = vol.fillna(0.001) * data["close"]  # ATR sintético para construir intervalos
    labels = triple_barrier_labels(data, events, atr_like, FAST.barrier)
    intervals = label_intervals(labels)
    t0 = intervals.index.to_numpy()
    t1 = pd.DatetimeIndex(intervals.to_numpy()).to_numpy()

    leaky_splits = list(UnpurgedKFold(n_splits=5).split(intervals))
    has_future = False
    has_overlap = False
    for train_idx, test_idx in leaky_splits:
        test_start = t0[test_idx[0]]
        test_end = t1[test_idx].max()
        if (t0[train_idx] > test_end).any():
            has_future = True
        if ((t0[train_idx] <= test_end) & (t1[train_idx] >= test_start)).any():
            has_overlap = True
    assert has_future and has_overlap

    embargo = embargo_for(FAST.barrier, FAST.bar)
    wf = WalkForward(n_splits=FAST.n_splits, min_train=int(len(labels) * 0.4), embargo=embargo)
    for train_idx, test_idx in wf.split(intervals):
        cutoff = pd.Timestamp(t0[test_idx[0]]) - embargo
        assert (pd.DatetimeIndex(t1[train_idx]) < cutoff).all()


# --- 5. Equivalencia R6 == run_experiment -----------------------------------------


def test_all_safe_variant_matches_run_experiment_exactly(synth_seal: HoldoutSeal) -> None:
    """La variante R6 reproduce `run_experiment` en todas las métricas a tolerancia 1e-12."""
    data = _with_synthetic_spread(random_walk(n=4500, seed=9))
    prior = pd.DataFrame({"sharpe_per_period": [-0.01, 0.002, -0.02]})
    ref = run_experiment(data, FAST, seal=synth_seal, prior_log=prior)

    all_safe = dict.fromkeys(LEVER_ORDER, "safe")
    eval_start = pd.Timestamp(ref.row["oos_start"]).tz_convert("UTC")
    got = run_ablation_backtest(
        data,
        FAST,
        seal=synth_seal,
        prior_log=prior,
        eval_start=eval_start,
        levers=all_safe,  # type: ignore[arg-type]
    )

    logged_series = pd.Series(ref.row)
    ok, mismatches = verify_r6_reproduction(got, logged_series, tolerance=1e-12)
    assert ok, mismatches
    for metric in (
        *REPRODUCED_METRICS,
        "sharpe_annualized",
        "sortino_annualized",
        "win_rate",
        "baseline_max_drawdown",
    ):
        row_key = {"psr": "psr_apparent", "dsr": "dsr_real"}.get(metric, metric)
        assert got[row_key] == pytest.approx(ref.row[metric], rel=1e-12, abs=1e-12)


# --- 6. Diseño de matriz y 11 backtests -------------------------------------------


def test_ablation_matrix_order_and_exactly_11_backtests(
    synth_seal: HoldoutSeal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifica R0..R6, L-x y que `run_ablation_study` ejecuta exactamente 11 backtests."""
    specs = build_ablation_specs()
    ids = [s.row_id for s in specs]
    assert ids == ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C"]

    by_id = {s.row_id: s.levers for s in specs}
    assert all(v == "leaky" for v in by_id["R0"].values())
    assert all(v == "safe" for v in by_id["R6"].values())
    for k in range(1, len(LEVER_ORDER) + 1):
        prev, cur = by_id[f"R{k - 1}"], by_id[f"R{k}"]
        diffs = [name for name in LEVER_ORDER if prev[name] != cur[name]]
        assert diffs == [LEVER_ORDER[k - 1]]
        assert prev[diffs[0]] == "leaky" and cur[diffs[0]] == "safe"
    for target in ("K", "CV", "HF", "HI", "C"):
        diffs = [name for name in LEVER_ORDER if by_id[f"L-{target}"][name] != by_id["R6"][name]]
        assert diffs == [target]

    data = _with_synthetic_spread(random_walk(n=4500, seed=10))
    log_path = tmp_path / "log.csv"
    log_df = _synthetic_log(data, synth_seal, log_path)

    call_count = 0
    real_fn = ablation_mod.run_ablation_backtest

    def counted_backtest(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(ablation_mod, "run_ablation_backtest", counted_backtest)
    rows = run_ablation_study(
        data, FAST, seal=synth_seal, log=log_df, reference_trial=4
    )
    assert call_count == 11
    assert len(rows) == 12
    r4 = next(r for r in rows if r["id"] == "R4")
    r5 = next(r for r in rows if r["id"] == "R5")
    r6 = next(r for r in rows if r["id"] == "R6")
    lc = next(r for r in rows if r["id"] == "L-C")
    assert r5["levers"]["S"] == "leaky" and r6["levers"]["S"] == "safe"
    for metric in ("sharpe_annualized", "psr_apparent", "dsr_real", "profit_factor", "n_trades"):
        assert r5[metric] == r6[metric]
        assert r4[metric] == pytest.approx(lc[metric], rel=1e-12, abs=1e-12)


# --- 7. Canario de fuga sobre paseo aleatorio -------------------------------------


def test_random_walk_leakage_canary(synth_seal: HoldoutSeal, tmp_path: Path) -> None:
    """Canario: sobre paseo aleatorio puro, R6 da AUC en [0.40, 0.60] y R0 supera a R6."""
    data = _with_synthetic_spread(random_walk(seed=0), seed=0)
    log_df = _synthetic_log(data, synth_seal, tmp_path / "log.csv")
    rows = {
        r["id"]: r
        for r in run_ablation_study(data, FAST, seal=synth_seal, log=log_df, reference_trial=4)
    }
    r0, r6 = rows["R0"], rows["R6"]
    assert 0.40 <= r6["auc_oos"] <= 0.60
    assert r0["sharpe_annualized"] > r6["sharpe_annualized"]


# --- 8. Hold-out ------------------------------------------------------------------


def test_ablation_rejects_data_inside_holdout(tmp_path: Path) -> None:
    """Con sello sintético, cualquier dato >= holdout_start dispara ValueError."""
    data = _with_synthetic_spread(random_walk(n=3000, seed=13))
    local_seal = seal_holdout(data.index, months=1, seal_path=tmp_path / "SEAL.json")
    eval_start = data.index[1500]
    with pytest.raises(ValueError, match="hold-out"):
        run_ablation_backtest(
            data,
            FAST,
            seal=local_seal,
            prior_log=None,
            eval_start=eval_start,
            levers=dict.fromkeys(LEVER_ORDER, "safe"),  # type: ignore[arg-type]
        )


# --- 9, 11. Log intacto, sin rutas locales, esquema y --verificar -----------------


def test_cli_keeps_log_intact_no_local_paths_schema_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI sobre rutas temporales: log intacto, sin rutas, esquema y `--verificar`."""
    data = _with_synthetic_spread(random_walk(n=4500, seed=15), seed=15)
    xau_path = tmp_path / "synth_xau.parquet"
    data.to_parquet(xau_path)
    future = pd.date_range("2030-01-01", periods=2, freq="D", tz="UTC")
    seal_path = tmp_path / "SEAL.json"
    local_seal = seal_holdout(
        future.append(future + pd.DateOffset(years=2)), seal_path=seal_path
    )
    log_path = tmp_path / "log.csv"
    _synthetic_log(data, local_seal, log_path)
    out_path = tmp_path / "ablation_results.json"
    log_sha_before = _sha256(log_path)

    # `append_log` no debe invocarse nunca en la ablación ni en su CLI.
    def forbid_append(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("append_log no debe llamarse desde la ablación")

    monkeypatch.setattr(run_mod, "append_log", forbid_append)
    # Control de árbol limpio debe fallar cuando `require_clean=True` y git devuelve cambios.
    dirty_proc = type("P", (), {"stdout": " M paper/foo.py\n"})()
    head_proc = type("P", (), {"stdout": "0" * 40 + "\n"})()

    def fake_dirty_run(cmd: list[str], **_kw: Any) -> Any:
        return dirty_proc if "status" in cmd else head_proc

    monkeypatch.setattr(cli_mod.subprocess, "run", fake_dirty_run)
    with pytest.raises(RuntimeError, match="limpio"):
        cli_mod._git_commit_if_clean(REPO_ROOT, require_clean=True)

    # Para la prueba CLI en rutas temporales se permite estado de trabajo simulado limpio.
    monkeypatch.setattr(cli_mod, "_git_commit_if_clean", lambda _r, require_clean: "a" * 40)

    exit_gen = cli_mod.main(
        [
            "--xau",
            str(xau_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
        ]
    )
    assert exit_gen == 0
    assert _sha256(log_path) == log_sha_before

    raw_text = out_path.read_text(encoding="utf-8")
    assert "C:\\" not in raw_text and "c:/" not in raw_text.lower()
    assert "Users" not in raw_text and "users" not in raw_text.lower()
    user = getpass.getuser().strip()
    if len(user) >= 3:
        assert user.lower() not in raw_text.lower()

    parsed = json.loads(raw_text)
    json.dumps(parsed, allow_nan=False)  # sin NaN ni Inf
    expected_meta_keys = {
        "schema_version",
        "generated_at",
        "git_commit",
        "data_file",
        "data_sha256",
        "n_bars",
        "data_start",
        "data_end",
        "seal_holdout_start",
        "seal_sealed_at",
        "log_sha256_before",
        "log_sha256_after",
        "reference_trial",
        "reference_metrics",
        "versions",
        "blas",
        "wall_time_s",
        "lever_order",
    }
    assert set(parsed) == {"meta", "rows"}
    assert set(parsed["meta"]) == expected_meta_keys
    assert parsed["meta"]["log_sha256_before"] == parsed["meta"]["log_sha256_after"]
    assert parsed["meta"]["lever_order"] == list(LEVER_ORDER)
    assert [r["id"] for r in parsed["rows"]] == [
        "R0",
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
        "L-K",
        "L-CV",
        "L-HF",
        "L-HI",
        "L-C",
    ]
    expected_row_keys = {
        "id",
        "levers",
        "n_events",
        "n_predictions_in_window",
        "n_trades",
        "eval_start_effective",
        "window_matches_reference",
        "sharpe_per_period",
        "sharpe_annualized",
        "sortino_annualized",
        "profit_factor",
        "total_return",
        "max_drawdown",
        "win_rate",
        "auc_oos",
        "psr_apparent",
        "dsr_real",
        "baseline_sharpe_annualized",
        "baseline_profit_factor",
        "baseline_max_drawdown",
        "baseline_n_trades",
    }
    for row in parsed["rows"]:
        assert set(row) == expected_row_keys
        assert math.isfinite(row["total_return"])

    capsys.readouterr()
    exit_ok = cli_mod.main(
        [
            "--xau",
            str(xau_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
            "--verificar",
        ]
    )
    assert exit_ok == 0
    assert "REPRODUCIDO" in capsys.readouterr().out

    # Alterar un valor del JSON -> NO COINCIDE (código 1) y no sobrescribe el archivo.
    parsed["rows"][0]["sharpe_annualized"] = float(parsed["rows"][0]["sharpe_annualized"]) + 0.1
    tampered_text = json.dumps(parsed, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_path.write_text(tampered_text, encoding="utf-8")
    exit_bad = cli_mod.main(
        [
            "--xau",
            str(xau_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
            "--verificar",
        ]
    )
    assert exit_bad == 1
    assert "NO COINCIDE" in capsys.readouterr().out
    assert out_path.read_text(encoding="utf-8") == tampered_text


# --- 10. Aislamiento estático de `leaky` y ausencia de `append_log` ---------------


def test_leaky_import_isolation_and_no_append_log_in_paper() -> None:
    """Escaneo AST: solo `gold_quant_bot/paper/` importa `leaky` y nadie usa `append_log`."""
    roots = [
        REPO_ROOT / "gold_quant_bot",
        REPO_ROOT / "experiments",
        REPO_ROOT / "paper" / "scripts",
    ]
    allowed_leaky_dir = (REPO_ROOT / "gold_quant_bot" / "paper").resolve()

    for base in roots:
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            in_paper_pkg = py_file.resolve().is_relative_to(allowed_leaky_dir)
            in_paper_script = py_file.resolve().is_relative_to(
                (REPO_ROOT / "paper" / "scripts").resolve()
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "leaky" in alias.name.split(".") and not in_paper_pkg:
                            pytest.fail(f"Import prohibido de {alias.name} en {py_file}")
                        if (in_paper_pkg or in_paper_script) and alias.name == "append_log":
                            pytest.fail(f"Import prohibido de append_log en {py_file}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    imported = {alias.name for alias in node.names}
                    bad_leaky = "leaky" in mod.split(".") or "leaky" in imported
                    if bad_leaky and not in_paper_pkg:
                        pytest.fail(f"Import prohibido desde {mod} en {py_file}")
                    if (in_paper_pkg or in_paper_script) and "append_log" in imported:
                        pytest.fail(f"Import prohibido de append_log en {py_file}")


# --- 12. Integración real (solo R6 contra ensayo 4 del log) ----------------------


@pytest.mark.skipif(
    not Path("data_store/XAU_USD_1h.parquet").exists() or not DEFAULT_LOG_PATH.exists(),
    reason="Requiere data_store/XAU_USD_1h.parquet y experiments/log.csv",
)
def test_real_data_r6_reproduces_trial4() -> None:
    """En datos reales 1h, R6 reproduce la fila 4 de `experiments/log.csv` a tolerancia 1e-9."""
    log_df = read_log(DEFAULT_LOG_PATH)
    ref = log_df.loc[log_df["n_trials"] == 4].iloc[0]
    cfg = ExperimentConfig.from_json(str(ref["config"]))
    prior = log_df.loc[log_df["n_trials"] < 4].reset_index(drop=True)
    eval_start = pd.Timestamp(str(ref["oos_start"])).tz_convert("UTC")

    full = load_ohlcv(Path("data_store/XAU_USD_1h.parquet"))
    real_seal = seal_holdout(full.index, seal_path=DEFAULT_SEAL_PATH)
    ohlc = research_slice(full, real_seal)

    r6 = run_ablation_backtest(
        ohlc,
        cfg,
        seal=real_seal,
        prior_log=prior,
        eval_start=eval_start,
        levers=dict.fromkeys(LEVER_ORDER, "safe"),  # type: ignore[arg-type]
    )
    ok, mismatches = verify_r6_reproduction(r6, ref, tolerance=1e-9)
    assert ok, mismatches


# --- 13. Pruebas de exactitud y ruta oficial (revisión Bloque 1) -----------------


def _batch_kalman_posterior(
    y: np.ndarray, process_var: float, obs_var: float
) -> tuple[np.ndarray, np.ndarray]:
    """Resuelve las ecuaciones normales del modelo lineal-gaussiano completo."""
    n = y.size
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = process_var * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]])
    q_inv = np.linalg.inv(Q)
    p0_inv = np.diag([1.0 / obs_var, 1.0])

    dim = 2 * n
    lam = np.zeros((dim, dim), dtype=float)
    eta = np.zeros(dim, dtype=float)

    # Prior en t=0: x0 ~ N([y0, 0], diag(obs_var, 1)).
    lam[0:2, 0:2] += p0_inv
    eta[0:2] += p0_inv @ np.array([y[0], 0.0])

    ft_qinv = F.T @ q_inv
    ft_qinv_f = ft_qinv @ F
    for t in range(1, n):
        i0, i1 = 2 * (t - 1), 2 * t
        lam[i0 : i0 + 2, i0 : i0 + 2] += ft_qinv_f
        lam[i0 : i0 + 2, i1 : i1 + 2] -= ft_qinv
        lam[i1 : i1 + 2, i0 : i0 + 2] -= ft_qinv.T
        lam[i1 : i1 + 2, i1 : i1 + 2] += q_inv
        if np.isfinite(y[t]):
            lam[i1, i1] += 1.0 / obs_var
            eta[i1] += y[t] / obs_var

    post_mean = np.linalg.solve(lam, eta)
    return post_mean[0::2], post_mean[1::2]


@pytest.mark.parametrize("with_mid_nan", [False, True])
@pytest.mark.parametrize(("process_var", "obs_var"), [(1e-4, 1e-2), (1e-8, 1e-6)])
def test_rts_exact_against_batch_normal_equations(
    process_var: float, obs_var: float, with_mid_nan: bool
) -> None:
    """`kalman_rts_trend` coincide con la solución por lotes (< 1e-8) con y sin NaNs."""
    rng = np.random.default_rng(101)
    n = 240
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    log_p = pd.Series(np.log(1900.0) + np.cumsum(rng.normal(0.0, 0.002, n)), index=idx)
    if with_mid_nan:
        log_p.iloc[[80, 81, 150]] = np.nan

    rts = kalman_rts_trend(log_p, process_var=process_var, obs_var=obs_var)
    batch_lvl, batch_vel = _batch_kalman_posterior(log_p.to_numpy(), process_var, obs_var)
    assert np.max(np.abs(rts["kf_level"].to_numpy() - batch_lvl)) < 1e-8
    assert np.max(np.abs(rts["kf_velocity"].to_numpy() - batch_vel)) < 1e-8


def test_build_ablation_features_kf_dist_atr_and_safe_equivalence() -> None:
    """Con `kalman_leaky=True`, `kf_dist_atr` y `kf_velocity` usan exactamente RTS."""
    data = random_walk(n=400, seed=31)
    safe = build_ablation_features(data, FAST.features, kalman_leaky=False)
    ref = build_features(data, FAST.features)
    pd.testing.assert_frame_equal(safe, ref, check_exact=True)

    leaky = build_ablation_features(data, FAST.features, kalman_leaky=True)
    assert list(leaky.columns) == list(ref.columns)
    log_close = np.log(data["close"])
    rts = kalman_rts_trend(
        log_close,
        process_var=FAST.features.kalman_process_var,
        obs_var=FAST.features.kalman_obs_var,
    )
    atr_pct = atr(data, FAST.features.atr_period) / data["close"]
    expected_dist = ((log_close - rts["kf_level"]) / atr_pct).rename("kf_dist_atr")

    pd.testing.assert_series_equal(leaky["kf_dist_atr"], expected_dist, check_exact=True)
    pd.testing.assert_series_equal(leaky["kf_velocity"], rts["kf_velocity"], check_exact=True)
    pd.testing.assert_frame_equal(
        leaky.drop(columns=["kf_velocity", "kf_dist_atr"]),
        ref.drop(columns=["kf_velocity", "kf_dist_atr"]),
        check_exact=True,
    )


def test_cv_leaky_with_hf_safe_ignores_future_returns_before_test_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Con `CV` con fuga y `HF` seguro, ni el `RegimeModel` ni < test_start ven >= test_start."""
    rng = np.random.default_rng(77)
    idx = pd.date_range("2024-01-01", periods=500, freq="1h", tz="UTC")
    ret = pd.Series(rng.normal(0.0, 0.002, 500), index=idx, name="log_ret")
    test_start = idx[250]
    train_events = idx[100:220:5].append(idx[300:480:5])

    tampered = ret.copy()
    tampered.loc[test_start:] = tampered.loc[test_start:] * 10.0

    captured: list[RegimeModel] = []
    real_fit = ablation_mod.fit_regime_hmm

    def spy_fit(*args: Any, **kwargs: Any) -> RegimeModel:
        model = real_fit(*args, **kwargs)
        captured.append(model)
        return model

    monkeypatch.setattr(ablation_mod, "fit_regime_hmm", spy_fit)
    probs_orig = make_ablation_fold_features(
        ret, cv_leaky=True, hf_leaky=False, hi_leaky=False, n_states=2, seed=0
    )(train_events, test_start)
    probs_tamp = make_ablation_fold_features(
        tampered, cv_leaky=True, hf_leaky=False, hi_leaky=False, n_states=2, seed=0
    )(train_events, test_start)

    assert len(captured) == 2
    m0, m1 = captured
    for attr in ("mean", "std", "startprob", "transmat", "means", "covars"):
        np.testing.assert_array_equal(getattr(m0, attr), getattr(m1, attr))
    pd.testing.assert_frame_equal(
        probs_orig.loc[probs_orig.index < test_start],
        probs_tamp.loc[probs_tamp.index < test_start],
        check_exact=True,
    )


def test_verify_r6_reproduction_rejects_perturbations_and_nan_mismatches() -> None:
    """`verify_r6_reproduction` acepta coincidencia/NaN-NaN y rechaza cambios o NaN vs número."""
    checked = [
        *REPRODUCED_METRICS,
        "sharpe_annualized",
        "sortino_annualized",
        "win_rate",
        "baseline_max_drawdown",
    ]
    assert len(checked) == 13
    key_map = {"psr": "psr_apparent", "dsr": "dsr_real"}
    base_logged = {
        "n_events": 11828,
        "n_trades": 198,
        "sharpe_per_period": 0.001517,
        "sharpe_annualized": 0.116115,
        "sortino_annualized": 0.172165,
        "profit_factor": 1.068423,
        "max_drawdown": 0.144025,
        "win_rate": 0.409091,
        "psr": 0.625927,
        "dsr": 0.290596,
        "baseline_sharpe_annualized": 0.054567,
        "baseline_max_drawdown": 0.384474,
        "baseline_n_trades": 2178,
    }
    base_r6 = {key_map.get(k, k): v for k, v in base_logged.items()}

    ok, msgs = verify_r6_reproduction(base_r6, pd.Series(base_logged), tolerance=1e-9)
    assert ok and msgs == []

    for metric in checked:
        bad_r6 = dict(base_r6)
        row_key = key_map.get(metric, metric)
        val = float(base_logged[metric])
        bad_r6[row_key] = val + 2e-9 * max(1.0, abs(val))
        bad_ok, bad_msgs = verify_r6_reproduction(bad_r6, pd.Series(base_logged), tolerance=1e-9)
        assert not bad_ok
        assert any(metric in m for m in bad_msgs), bad_msgs

    # NaN frente a número debe rechazarse en ambos sentidos; NaN frente a NaN debe aceptarse.
    nan_log = dict(base_logged, profit_factor=math.nan)
    ok_nan_vs_num, msgs_nan = verify_r6_reproduction(base_r6, pd.Series(nan_log), tolerance=1e-9)
    assert not ok_nan_vs_num and any("profit_factor" in m for m in msgs_nan)

    r6_nan = dict(base_r6, profit_factor=math.nan)
    ok_num_vs_nan, msgs_num_nan = verify_r6_reproduction(
        r6_nan, pd.Series(base_logged), tolerance=1e-9
    )
    assert not ok_num_vs_nan and any("profit_factor" in m for m in msgs_num_nan)

    ok_both_nan, _ = verify_r6_reproduction(r6_nan, pd.Series(nan_log), tolerance=1e-9)
    assert ok_both_nan


def test_lever_c_leaky_uses_data_spread_and_requires_column(synth_seal: HoldoutSeal) -> None:
    """La palanca `C` con fuga iguala a `use_data_spread=True`, difiere de `R6` y exige columna."""
    raw = random_walk(n=4500, seed=17)
    data = _with_synthetic_spread(raw, seed=17)
    prior = pd.DataFrame({"sharpe_per_period": [-0.01, 0.002, -0.02]})

    ref_audited = run_experiment(data, FAST, seal=synth_seal, prior_log=prior)
    ref_leaky_c = run_experiment(
        data, dataclasses.replace(FAST, use_data_spread=True), seal=synth_seal, prior_log=prior
    )
    eval_start = pd.Timestamp(ref_audited.row["oos_start"]).tz_convert("UTC")

    lc_levers = dict.fromkeys(LEVER_ORDER, "safe")
    lc_levers["C"] = "leaky"
    got_lc = run_ablation_backtest(
        data,
        FAST,
        seal=synth_seal,
        prior_log=prior,
        eval_start=eval_start,
        levers=lc_levers,  # type: ignore[arg-type]
    )
    ok, mismatches = verify_r6_reproduction(got_lc, pd.Series(ref_leaky_c.row), tolerance=1e-12)
    assert ok, mismatches
    assert got_lc["baseline_sharpe_annualized"] != pytest.approx(
        ref_audited.row["baseline_sharpe_annualized"], abs=1e-6
    )

    with pytest.raises(ValueError, match="spread_close"):
        run_ablation_backtest(
            raw,
            FAST,
            seal=synth_seal,
            prior_log=prior,
            eval_start=eval_start,
            levers=lc_levers,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("target_row", ["L-K", "L-HF", "L-HI"])
def test_official_route_equivalence_for_leaky_rows(
    target_row: str, synth_seal: HoldoutSeal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L-K, L-HF y L-HI por ablación igualan a `run_experiment` con inyección oficial."""
    data = _with_synthetic_spread(random_walk(n=4500, seed=29), seed=29)
    prior = pd.DataFrame({"sharpe_per_period": [-0.01, 0.002, -0.02]})
    ref_safe = run_experiment(data, FAST, seal=synth_seal, prior_log=prior)
    eval_start = pd.Timestamp(ref_safe.row["oos_start"]).tz_convert("UTC")

    levers = dict.fromkeys(LEVER_ORDER, "safe")
    levers[target_row.split("-")[1]] = "leaky"
    got = run_ablation_backtest(
        data,
        FAST,
        seal=synth_seal,
        prior_log=prior,
        eval_start=eval_start,
        levers=levers,  # type: ignore[arg-type]
    )

    if target_row == "L-K":
        monkeypatch.setattr("gold_quant_bot.features.pipeline.kalman_trend", kalman_rts_trend)
    elif target_row == "L-HF":

        def leaky_hf_factory(returns: pd.Series, n_states: int = 2, seed: int = 0) -> Any:
            frame = returns.to_frame("log_ret")
            model = fit_regime_hmm(frame, n_states=n_states, seed=seed)
            probs = filter_regime_probs(model, frame)

            def build(_tr: pd.DatetimeIndex, _ts: pd.Timestamp) -> pd.DataFrame:
                return probs

            return build

        monkeypatch.setattr("gold_quant_bot.experiments.run.regime_fold_features", leaky_hf_factory)
    elif target_row == "L-HI":
        monkeypatch.setattr(
            "gold_quant_bot.models.meta_model.filter_regime_probs", hmm_smooth_probs
        )

    official = run_experiment(data, FAST, seal=synth_seal, prior_log=prior)
    ok, mismatches = verify_r6_reproduction(got, pd.Series(official.row), tolerance=1e-12)
    assert ok, mismatches
