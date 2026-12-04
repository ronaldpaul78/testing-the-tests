"""Pruebas de la referencia de ruido por semillas (Bloque 1c del artículo).

Reutiliza `random_walk` y `FAST` de `tests/test_experiments.py` con una columna
`spread_close` sintética con semilla fija.
"""

from __future__ import annotations

import ast
import dataclasses
import getpass
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.experiments import run as run_mod
from gold_quant_bot.experiments.holdout import HoldoutSeal, seal_holdout
from gold_quant_bot.experiments.run import append_log, read_log, run_experiment
from gold_quant_bot.models import meta_model as meta_mod
from gold_quant_bot.models.regime import RegimeModel
from gold_quant_bot.paper import ablation as ablation_mod
from gold_quant_bot.paper.ablation import LEVER_ORDER, run_ablation_study
from gold_quant_bot.paper.noise_floor import (
    ANALYZED_METRICS,
    BONFERRONI_TESTS,
    QUANTILE_METHOD,
    compute_percentile_rank,
    compute_sign_test,
    exact_binomial_two_sided_pvalue,
    run_noise_floor_study,
    summarize_noise_floor,
    summarize_series,
    with_seed,
)
from paper.scripts import run_ablation as cli_block1
from paper.scripts import run_ablation_noise as cli_noise
from tests.test_experiments import FAST, random_walk

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_SYNTH = dataclasses.replace(
    FAST,
    vol_window=60,
    cusum_mult=1.2,
    meta=dataclasses.replace(FAST.meta, threshold=0.45, n_estimators=20, min_child_samples=15),
)


@pytest.fixture
def noise_seal(tmp_path: Path) -> HoldoutSeal:
    """Sello sintético futuro equivalente al de `tests/test_experiments.py`."""
    future = pd.date_range("2030-01-01", periods=2, freq="D", tz="UTC")
    return seal_holdout(
        future.append(future + pd.DateOffset(years=2)), seal_path=tmp_path / "s.json"
    )


def _with_spread(ohlc: pd.DataFrame, seed: int = 123) -> pd.DataFrame:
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


def _prepare_block1_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seed: int = 11,
) -> tuple[Path, Path, Path, Path]:
    """Genera parquet, sello, log sintético de 4 ensayos y JSON del Bloque 1 en `tmp_path`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = _with_spread(random_walk(n=2500, seed=seed), seed=seed)
    xau_path = tmp_path / "synth_xau.parquet"
    data.to_parquet(xau_path)

    future = pd.date_range("2030-01-01", periods=2, freq="D", tz="UTC")
    seal_path = tmp_path / "SEAL.json"
    local_seal = seal_holdout(
        future.append(future + pd.DateOffset(years=2)), seal_path=seal_path
    )

    log_path = tmp_path / "log.csv"
    for idx in range(1, 5):
        cfg = dataclasses.replace(
            FAST_SYNTH,
            hypothesis=f"ensayo sintético {idx}",
            cusum_mult=1.2 + 0.1 * (4 - idx),
        )
        prior = read_log(log_path) if log_path.exists() else None
        res = run_experiment(data, cfg, seal=local_seal, prior_log=prior)
        append_log(res.row, log_path)

    block1_path = tmp_path / "ablation_results.json"
    monkeypatch.setattr(cli_block1, "_git_commit_if_clean", lambda _r, require_clean: "a" * 40)
    exit_b1 = cli_block1.run_cli(
        xau_path,
        log_path=log_path,
        out_path=block1_path,
        seal_path=seal_path,
        repo_root=REPO_ROOT,
    )
    assert exit_b1 == 0
    return xau_path, seal_path, log_path, block1_path


# --- 1. Semilla 0 = Bloque 1 ------------------------------------------------------


def test_seed_zero_equals_block1_ablation(noise_seal: HoldoutSeal, tmp_path: Path) -> None:
    """Con `s = 0`, las filas de `run_noise_floor_study` igualan al Bloque 1 a 1e-12."""
    data = _with_spread(random_walk(n=4500, seed=5), seed=5)
    log_path = tmp_path / "log.csv"
    for idx in range(1, 5):
        cfg = dataclasses.replace(FAST, hypothesis=f"trial {idx}", cusum_mult=1.5 + 0.1 * (4 - idx))
        prior = read_log(log_path) if log_path.exists() else None
        res = run_experiment(data, cfg, seal=noise_seal, prior_log=prior)
        append_log(res.row, log_path)
    log_df = read_log(log_path)

    ref_rows = run_ablation_study(data, FAST, seal=noise_seal, log=log_df, reference_trial=4)
    got_runs = run_noise_floor_study(
        data, FAST, seal=noise_seal, log=log_df, seeds=(0,), reference_trial=4, jobs=1
    )
    assert len(got_runs) == len(ref_rows) == 12
    for ref, got in zip(ref_rows, got_runs, strict=True):
        assert got["seed"] == 0
        assert got["id"] == ref["id"]
        assert got["levers"] == ref["levers"]
        for key, exp_val in ref.items():
            if key in ("id", "levers", "eval_start_effective", "window_matches_reference"):
                assert got[key] == exp_val
            else:
                assert got[key] == pytest.approx(exp_val, rel=1e-12, abs=1e-12)


# --- 2. La semilla llega a HMM y LightGBM sin alterar otros campos ----------------


def test_seed_reaches_hmm_and_lightgbm_with_only_meta_seed_changed(
    noise_seal: HoldoutSeal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`s=1` cambia seeds recibidos, parámetros HMM, probabilidades LightGBM y solo `meta.seed`."""
    cfg0 = with_seed(FAST, 0)
    cfg1 = with_seed(FAST, 1)
    j0 = json.loads(cfg0.to_json())
    j1 = json.loads(cfg1.to_json())
    assert j0["meta"]["seed"] == 0 and j1["meta"]["seed"] == 1
    j0["meta"]["seed"] = j1["meta"]["seed"]
    assert j0 == j1

    data = _with_spread(random_walk(n=4500, seed=8), seed=8)
    log_path = tmp_path / "log.csv"
    for idx in range(1, 5):
        c = dataclasses.replace(FAST, hypothesis=f"trial {idx}")
        prior = read_log(log_path) if log_path.exists() else None
        append_log(run_experiment(data, c, seal=noise_seal, prior_log=prior).row, log_path)
    log_df = read_log(log_path)

    hmm_seeds: list[tuple[int, RegimeModel]] = []
    lgbm_seeds: list[tuple[int, np.ndarray]] = []
    real_fit_hmm_meta = meta_mod.fit_regime_hmm
    real_fit_hmm_abl = ablation_mod.fit_regime_hmm
    real_fit_lgbm = meta_mod.fit_meta_model

    def spy_hmm_meta(*args: Any, seed: int = 0, **kwargs: Any) -> RegimeModel:
        model = real_fit_hmm_meta(*args, seed=seed, **kwargs)
        hmm_seeds.append((seed, model))
        return model

    def spy_hmm_abl(*args: Any, seed: int = 0, **kwargs: Any) -> RegimeModel:
        model = real_fit_hmm_abl(*args, seed=seed, **kwargs)
        hmm_seeds.append((seed, model))
        return model

    def spy_lgbm(X: pd.DataFrame, y: pd.Series, config: Any) -> Any:
        trained = real_fit_lgbm(X, y, config)
        lgbm_seeds.append((config.seed, trained.predict_proba(X)))
        return trained

    monkeypatch.setattr(meta_mod, "fit_regime_hmm", spy_hmm_meta)
    monkeypatch.setattr(ablation_mod, "fit_regime_hmm", spy_hmm_abl)
    monkeypatch.setattr(meta_mod, "fit_meta_model", spy_lgbm)

    runs = run_noise_floor_study(
        data, FAST, seal=noise_seal, log=log_df, seeds=(0, 1), reference_trial=4, jobs=1
    )
    assert len(runs) == 24
    s0_hmm = [m for sd, m in hmm_seeds if sd == 0]
    s1_hmm = [m for sd, m in hmm_seeds if sd == 1]
    s0_lgb = [p for sd, p in lgbm_seeds if sd == 0]
    s1_lgb = [p for sd, p in lgbm_seeds if sd == 1]
    assert s0_hmm and s1_hmm and s0_lgb and s1_lgb
    assert all(sd in (0, 1) for sd, _ in hmm_seeds)
    assert all(sd in (0, 1) for sd, _ in lgbm_seeds)

    # Ambos modelos producen salidas distintas al cambiar la semilla 0 -> 1.
    assert any(
        not np.allclose(m0.transmat, m1.transmat, atol=1e-12)
        for m0, m1 in zip(s0_hmm, s1_hmm, strict=False)
    )
    assert any(
        not np.allclose(p0, p1, atol=1e-12) for p0, p1 in zip(s0_lgb, s1_lgb, strict=False)
    )


# --- 3. Diferencia emparejada y test de signos -----------------------------------


def test_paired_difference_and_exact_sign_test() -> None:
    """Casos 20/0, 18/2, 17/3, 10/10, empates, p exactos con `math.comb` y frontera 17/18."""
    assert exact_binomial_two_sided_pvalue(20, 0) == pytest.approx(2.0 / (1 << 20), rel=1e-15)
    assert exact_binomial_two_sided_pvalue(18, 2) == pytest.approx(
        2 * (190 + 20 + 1) / (1 << 20), rel=1e-15
    )
    assert exact_binomial_two_sided_pvalue(17, 3) == pytest.approx(
        2 * (1 + 20 + 190 + 1140) / (1 << 20), rel=1e-15
    )
    assert exact_binomial_two_sided_pvalue(10, 10) == pytest.approx(1.0, abs=1e-15)

    res_18 = compute_sign_test([1.0] * 18 + [-1.0] * 2)
    assert res_18["n_pos"] == 18 and res_18["n_neg"] == 2 and res_18["n_ties"] == 0
    assert res_18["distinguishable"] is True
    assert res_18["p_sign"] == pytest.approx(2 * (190 + 20 + 1) / (1 << 20), rel=1e-15)

    res_17 = compute_sign_test([-0.5] * 17 + [0.2] * 3)
    assert res_17["n_pos"] == 3 and res_17["n_neg"] == 17 and res_17["n_ties"] == 0
    assert res_17["distinguishable"] is False

    res_ties = compute_sign_test([0.1] * 16 + [0.0] * 3 + [-0.1])
    assert res_ties["n_pos"] == 16 and res_ties["n_neg"] == 1 and res_ties["n_ties"] == 3
    assert res_ties["distinguishable"] is False
    assert res_ties["p_sign"] == pytest.approx(2 * (1 + 17) / (1 << 17), rel=1e-15)

    res_ties_18 = compute_sign_test([0.1] * 18 + [0.0] * 2)
    assert res_ties_18["n_pos"] == 18 and res_ties_18["n_neg"] == 0 and res_ties_18["n_ties"] == 2
    assert res_ties_18["distinguishable"] is True
    assert res_ties_18["p_sign"] == pytest.approx(2.0 / (1 << 18), rel=1e-15)

    pct, rank = compute_percentile_rank([1.0, 2.0, 3.0, 4.0], 2.0)
    assert rank == 2 and pct == pytest.approx(37.5, abs=1e-12)


# --- 4. R5: Delta = 0, exactitud del resumen y signo de Delta ---------------------


def _build_synthetic_runs(
    seeds: tuple[int, ...],
    *,
    sharpe_fn: Callable[[int, int, str], float],
    auc_fn: Callable[[int, int, str], float],
) -> list[dict[str, Any]]:
    """Construye `runs` sintéticos para las 12 filas congeladas sin ejecutar backtests."""
    row_ids = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C"]
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        for idx, rid in enumerate(row_ids):
            runs.append(
                {
                    "seed": seed,
                    "id": rid,
                    "levers": dict.fromkeys(LEVER_ORDER, "safe"),
                    "sharpe_annualized": float(sharpe_fn(seed, idx, rid)),
                    "auc_oos": float(auc_fn(seed, idx, rid)),
                }
            )
    return runs


def test_r5_zero_delta_and_not_contrasted() -> None:
    """En `summary`, R5 tiene Δ=0, `n_ties=len(seeds)`, `p_sign=None` y `distinguishable=None`."""

    def _sr(seed: int, idx: int, rid: str) -> float:
        base_sr = 0.1 + 0.01 * seed
        return base_sr if rid in ("R5", "R6") else base_sr + 0.05 * (idx + 1)

    runs = _build_synthetic_runs(
        tuple(range(5)),
        sharpe_fn=_sr,
        auc_fn=lambda _s, i, rid: 0.51 if rid in ("R5", "R6") else 0.51 + 0.005 * (i + 1),
    )
    summary, r6_dist = summarize_noise_floor(runs, seeds=tuple(range(5)))
    for metric in ANALYZED_METRICS:
        r5 = summary["R5"][metric]
        assert r5["n_pos"] == 0 and r5["n_neg"] == 0 and r5["n_ties"] == 5
        assert r5["p_sign"] is None and r5["distinguishable"] is None
        d = r5["delta"]
        assert d["mean"] == 0.0 and d["min"] == 0.0 and d["max"] == 0.0
        r6 = summary["R6"][metric]
        assert r6["delta"] is None and r6["p_sign"] is None and r6["distinguishable"] is None
        assert r6_dist[metric]["n_seeds"] == 5


def test_summarize_series_exact_hand_calculated_and_quantile_method() -> None:
    """`summarize_series` con valores escritos a mano (`1..20`) distingue `ddof=1` y `linear`."""
    stats = summarize_series([float(x) for x in range(1, 21)])
    assert stats["mean"] == pytest.approx(10.5, rel=1e-12, abs=1e-12)
    assert stats["std"] == pytest.approx(math.sqrt(35.0), rel=1e-12, abs=1e-12)
    assert stats["min"] == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    assert stats["q05"] == pytest.approx(1.95, rel=1e-12, abs=1e-12)
    assert stats["q50"] == pytest.approx(10.5, rel=1e-12, abs=1e-12)
    assert stats["q95"] == pytest.approx(19.05, rel=1e-12, abs=1e-12)
    assert stats["max"] == pytest.approx(20.0, rel=1e-12, abs=1e-12)
    assert QUANTILE_METHOD == "linear"


def test_summarize_noise_floor_delta_sign_r0_vs_r6() -> None:
    """`summarize_noise_floor` calcula Δ = X - R6 en ambos signos (+1 y -1) sobre `R0`."""
    seeds = (0, 1, 2)

    def _sr_with_offset(offset: float) -> Callable[[int, int, str], float]:
        def _sr(seed: int, idx: int, rid: str) -> float:
            r6_sr = 0.2 + 0.05 * seed
            if rid in ("R5", "R6"):
                return r6_sr
            if rid == "R0":
                return r6_sr + offset
            return r6_sr + 0.02 * (idx + 1)

        return _sr

    runs_pos = _build_synthetic_runs(
        seeds,
        sharpe_fn=_sr_with_offset(1.0),
        auc_fn=lambda s, _i, _rid: 0.51 + 0.001 * s,
    )
    summary_pos, _ = summarize_noise_floor(runs_pos, seeds=seeds)
    r0_pos = summary_pos["R0"]["sharpe_annualized"]
    assert r0_pos["delta"]["mean"] == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    assert r0_pos["n_pos"] == 3
    assert r0_pos["n_neg"] == 0
    assert r0_pos["n_ties"] == 0

    runs_neg = _build_synthetic_runs(
        seeds,
        sharpe_fn=_sr_with_offset(-1.0),
        auc_fn=lambda s, _i, _rid: 0.51 + 0.001 * s,
    )
    summary_neg, _ = summarize_noise_floor(runs_neg, seeds=seeds)
    r0_neg = summary_neg["R0"]["sharpe_annualized"]
    assert r0_neg["delta"]["mean"] == pytest.approx(-1.0, rel=1e-12, abs=1e-12)
    assert r0_neg["n_pos"] == 0
    assert r0_neg["n_neg"] == 3
    assert r0_neg["n_ties"] == 0


def test_summarize_noise_floor_rejects_r5_not_equal_r6() -> None:
    """Si `R5` difiere de `R6` en una semilla, `summarize_noise_floor` lanza `ValueError`."""
    seeds = (0, 1, 2)

    def _sr(seed: int, idx: int, rid: str) -> float:
        base = 0.2 + 0.05 * seed
        if rid == "R6":
            return base
        if rid == "R5":
            return base + (0.01 if seed == 1 else 0.0)
        return base + 0.02 * (idx + 1)

    runs = _build_synthetic_runs(
        seeds,
        sharpe_fn=_sr,
        auc_fn=lambda s, i, rid: 0.51 + 0.001 * s if rid in ("R5", "R6") else 0.52 + 0.001 * i,
    )
    with pytest.raises(ValueError, match="R5"):
        summarize_noise_floor(runs, seeds=seeds)


# --- 5. Determinismo con paralelismo real (2 procesos spawn, sin mocks) -----------


def test_parallel_jobs_1_matches_jobs_2_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Con 2 procesos reales (`spawn`, sin mocks de Pool), `--jobs 1` == `--jobs 2`."""
    xau_path, seal_path, log_path, block1_path = _prepare_block1_temp(
        tmp_path, monkeypatch, seed=19
    )
    monkeypatch.setattr(cli_noise, "_git_commit_if_clean", lambda _r, require_clean: "b" * 40)

    out1 = tmp_path / "noise_jobs1.json"
    out2 = tmp_path / "noise_jobs2.json"
    exit1 = cli_noise.run_cli(
        xau_path,
        ablation_path=block1_path,
        log_path=log_path,
        out_path=out1,
        seal_path=seal_path,
        seeds=(0, 1, 2),
        jobs=1,
        repo_root=REPO_ROOT,
    )
    exit2 = cli_noise.run_cli(
        xau_path,
        ablation_path=block1_path,
        log_path=log_path,
        out_path=out2,
        seal_path=seal_path,
        seeds=(0, 1, 2),
        jobs=2,
        repo_root=REPO_ROOT,
    )
    assert exit1 == 0 and exit2 == 0
    j1 = json.loads(out1.read_text(encoding="utf-8"))
    j2 = json.loads(out2.read_text(encoding="utf-8"))
    matched, diffs = cli_noise.compare_noise_floor_json(j1, j2, tolerance=0.0)
    assert matched, diffs
    assert len(j2["runs"]) == 3 * 12


# --- 6. Consistencia con el Bloque 1 ----------------------------------------------


def test_block1_tampering_aborts_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alterar una cifra del JSON del Bloque 1 hace abortar el script sin escribir salida."""
    xau_path, seal_path, log_path, block1_path = _prepare_block1_temp(
        tmp_path, monkeypatch, seed=21
    )
    b1 = json.loads(block1_path.read_text(encoding="utf-8"))
    b1["rows"][0]["sharpe_annualized"] = float(b1["rows"][0]["sharpe_annualized"]) + 0.05
    block1_path.write_text(json.dumps(b1, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    monkeypatch.setattr(cli_noise, "_git_commit_if_clean", lambda _r, require_clean: "b" * 40)
    out_path = tmp_path / "should_not_exist.json"
    with pytest.raises(RuntimeError, match="Inconsistencia con el Bloque 1"):
        cli_noise.run_cli(
            xau_path,
            ablation_path=block1_path,
            log_path=log_path,
            out_path=out_path,
            seal_path=seal_path,
            seeds=(0,),
            jobs=1,
            repo_root=REPO_ROOT,
        )
    assert not out_path.exists()


# --- 7. Log intacto, hold-out rechazado y aislamiento AST -------------------------


def test_log_untouched_holdout_rejected_and_ast_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SHA-256 de log intacto, error tras el sello y cero `append_log` o `leaky` nuevos."""
    for target_file in (
        REPO_ROOT / "gold_quant_bot" / "paper" / "noise_floor.py",
        REPO_ROOT / "paper" / "scripts" / "run_ablation_noise.py",
    ):
        tree = ast.parse(target_file.read_text(encoding="utf-8"), filename=str(target_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "leaky" not in alias.name.split(".")
                    assert alias.name != "append_log"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {alias.name for alias in node.names}
                assert "leaky" not in mod.split(".") and "leaky" not in names
                assert "append_log" not in names

    # Hold-out: datos >= holdout_start deben lanzar ValueError.
    data = _with_spread(random_walk(n=3000, seed=23), seed=23)
    local_seal = seal_holdout(data.index, months=1, seal_path=tmp_path / "S_hold.json")
    dummy_log = pd.DataFrame(
        {
            "n_trials": [1, 2, 3, 4],
            "sharpe_per_period": [0.0, 0.0, 0.0, 0.0],
            "oos_start": [data.index[1500].isoformat()] * 4,
        }
    )
    with pytest.raises(ValueError, match="hold-out"):
        run_noise_floor_study(
            data,
            FAST,
            seal=local_seal,
            log=dummy_log,
            seeds=(0,),
            jobs=1,
        )

    # CLI con append_log prohibido y SHA-256 de log verificado.
    xau_path, seal_path, cli_log_path, block1_path = _prepare_block1_temp(
        tmp_path / "cli_case", monkeypatch, seed=25
    )
    sha_before = _sha256(cli_log_path)

    def forbid_append(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("append_log no debe invocarse en Bloque 1c")

    monkeypatch.setattr(run_mod, "append_log", forbid_append)
    monkeypatch.setattr(cli_noise, "_git_commit_if_clean", lambda _r, require_clean: "c" * 40)
    out_path = tmp_path / "cli_out.json"
    exit_code = cli_noise.run_cli(
        xau_path,
        ablation_path=block1_path,
        log_path=cli_log_path,
        out_path=out_path,
        seal_path=seal_path,
        seeds=(0, 1),
        jobs=1,
        repo_root=REPO_ROOT,
    )
    assert exit_code == 0
    assert _sha256(cli_log_path) == sha_before


# --- 8. Esquema completo, sin NaN ni rutas locales, y --verificar ---------------


def test_schema_allow_nan_false_and_verify_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Esquema exacto, `allow_nan=False`, sin rutas locales y `--verificar` correcto."""
    xau_path, seal_path, log_path, block1_path = _prepare_block1_temp(
        tmp_path, monkeypatch, seed=27
    )
    monkeypatch.setattr(cli_noise, "_git_commit_if_clean", lambda _r, require_clean: "d" * 40)
    out_path = tmp_path / "ablation_noise_floor.json"
    exit_gen = cli_noise.main(
        [
            "--xau",
            str(xau_path),
            "--ablation",
            str(block1_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
            "--jobs",
            "4",
        ]
    )
    assert exit_gen == 0

    raw_text = out_path.read_text(encoding="utf-8")
    assert "C:\\" not in raw_text and "c:/" not in raw_text.lower()
    assert "Users" not in raw_text and "users" not in raw_text.lower()
    user = getpass.getuser().strip()
    if len(user) >= 3:
        assert user.lower() not in raw_text.lower()

    parsed = json.loads(raw_text)
    json.dumps(parsed, allow_nan=False)
    assert set(parsed) == {"meta", "runs", "summary", "r6_distribution"}
    meta = parsed["meta"]
    assert meta["bonferroni_tests"] == BONFERRONI_TESTS
    assert meta["quantile_method"] == "linear"
    assert meta["seeds"] == list(range(20))
    assert "Not a new trial" in meta["note"]
    assert "jobs" not in meta
    assert len(parsed["runs"]) == 20 * 12

    capsys.readouterr()
    exit_ok = cli_noise.main(
        [
            "--xau",
            str(xau_path),
            "--ablation",
            str(block1_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
            "--jobs",
            "2",
            "--verificar",
        ]
    )
    assert exit_ok == 0
    assert "REPRODUCIDO" in capsys.readouterr().out

    # Alterar un número -> NO COINCIDE y no sobrescribe el archivo.
    parsed["summary"]["R0"]["sharpe_annualized"]["n_pos"] = 1
    tampered = json.dumps(parsed, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_path.write_text(tampered, encoding="utf-8")
    exit_bad = cli_noise.main(
        [
            "--xau",
            str(xau_path),
            "--ablation",
            str(block1_path),
            "--log",
            str(log_path),
            "--out",
            str(out_path),
            "--seal",
            str(seal_path),
            "--jobs",
            "4",
            "--verificar",
        ]
    )
    assert exit_bad == 1
    assert "NO COINCIDE" in capsys.readouterr().out
    assert out_path.read_text(encoding="utf-8") == tampered
