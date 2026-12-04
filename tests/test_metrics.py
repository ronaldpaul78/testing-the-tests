"""Pruebas de métricas de rendimiento, PSR/DSR y reporte PNG/HTML."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.backtest.metrics import (
    EULER_GAMMA,
    PerformanceReport,
    deflated_sharpe_ratio,
    equity_curve,
    evaluate_performance,
    infer_periods_per_year,
    max_drawdown,
    probabilistic_sharpe_ratio,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
)
from gold_quant_bot.backtest.report import save_report


def _utc_series(
    values: list[float],
    *,
    start: str = "2024-01-01",
    freq: str = "1D",
) -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx, dtype="float64")


def test_sharpe_and_sortino_match_hand_calculation() -> None:
    # 8 retornos literales para cálculo manual exacto.
    rets = [0.02, -0.01, 0.03, 0.00, -0.02, 0.01, 0.04, -0.01]
    # Para que no salte el aviso < 30 días en este test, usamos 10 días por paso (70 días)
    # y verificamos también el Sharpe/Sortino por periodo exactos.
    s = _utc_series(rets, freq="10D")
    ppy = 252.0

    # Cálculo manual:
    # mean = 0.06 / 8 = 0.0075
    # diff = [0.0125, -0.0175, 0.0225, -0.0075, -0.0275, 0.0025, 0.0325, -0.0175]
    # sum(diff^2) = 0.003150 -> var(ddof=1) = 0.003150 / 7 = 0.00045 -> std = sqrt(0.00045)
    expected_mean = 0.06 / 8.0
    expected_std = math.sqrt(0.003150 / 7.0)
    expected_sharpe_period = expected_mean / expected_std
    expected_sharpe_ann = expected_sharpe_period * math.sqrt(ppy)

    # Downside sobre TODAS las 8 observaciones: (-0.01)^2 + (-0.02)^2 + (-0.01)^2 = 0.0006
    # DD = sqrt(0.0006 / 8) = sqrt(0.000075)
    expected_dd = math.sqrt(0.0006 / 8.0)
    expected_sortino_period = expected_mean / expected_dd
    expected_sortino_ann = expected_sortino_period * math.sqrt(ppy)

    sr_p, sr_a = sharpe_ratio(s, periods_per_year=ppy)
    assert sr_p == pytest.approx(expected_sharpe_period, rel=1e-12)
    assert sr_a == pytest.approx(expected_sharpe_ann, rel=1e-12)

    so = sortino_ratio(s, periods_per_year=ppy)
    assert so.per_period == pytest.approx(expected_sortino_period, rel=1e-12)
    assert so.annualized == pytest.approx(expected_sortino_ann, rel=1e-12)
    assert so.no_downside is False


def test_empirical_annualization_with_weekend_gaps_and_short_period_warning() -> None:
    # Datos sintéticos deterministas de 2 años con huecos de fin de semana (solo L-V, 15m).
    full_idx = pd.date_range("2022-01-03 00:00", "2024-01-03 00:00", freq="15min", tz="UTC")
    weekday_idx = full_idx[full_idx.day_of_week < 5]

    rng = np.random.default_rng(77)
    rets = pd.Series(rng.normal(1e-5, 1e-3, len(weekday_idx)), index=weekday_idx)

    expected_years = (weekday_idx[-1] - weekday_idx[0]).total_seconds() / (365.25 * 86400.0)
    expected_ppy = len(weekday_idx) / expected_years

    ppy = infer_periods_per_year(weekday_idx)
    assert ppy == pytest.approx(expected_ppy, rel=1e-12)
    # Con fines de semana fuera (~5/7 de los días), debe ser bastante menor que 365.25*96 (~35064).
    assert 24_000 < ppy < 26_000

    sr_p, sr_a = sharpe_ratio(rets)
    assert sr_a == pytest.approx(sr_p * math.sqrt(ppy), rel=1e-12)

    # Serie < 30 días debe lanzar aviso explícito.
    short_s = _utc_series([0.01, -0.005, 0.008], freq="5D")
    with pytest.warns(UserWarning, match="30 días"):
        infer_periods_per_year(short_s.index)


def test_max_drawdown_recovered_not_recovered_and_initial_drop() -> None:
    # Curva 1 construida a mano con recuperación exacta:
    # Equity objetivo: [1.0, 1.25, 1.0, 0.75, 1.0, 1.25, 1.40]
    # Pico = 1.25 en t1; Valle = 0.75 en t3 -> MaxDD = (1.25 - 0.75) / 1.25 = 0.40.
    # Recuperación = t5; Duración = t5 - t1 = 4 días.
    eq_levels = [1.0, 1.25, 1.0, 0.75, 1.0, 1.25, 1.40]
    log_rets_1 = [math.log(eq_levels[0])] + [
        math.log(eq_levels[i] / eq_levels[i - 1]) for i in range(1, len(eq_levels))
    ]
    s1 = _utc_series(log_rets_1, freq="1D")
    dd1 = max_drawdown(s1)
    assert dd1.max_drawdown == pytest.approx(0.40, rel=1e-12)
    assert dd1.peak_date == s1.index[1]
    assert dd1.trough_date == s1.index[3]
    assert dd1.recovery_date == s1.index[5]
    assert dd1.duration == pd.Timedelta(days=4)

    # Curva 2 que NO se recupera: [1.0, 1.50, 0.90, 1.10, 1.20]
    eq2 = [1.0, 1.50, 0.90, 1.10, 1.20]
    log_rets_2 = [math.log(eq2[0])] + [math.log(eq2[i] / eq2[i - 1]) for i in range(1, len(eq2))]
    s2 = _utc_series(log_rets_2, freq="1D")
    dd2 = max_drawdown(s2)
    assert dd2.max_drawdown == pytest.approx((1.50 - 0.90) / 1.50, rel=1e-12)
    assert dd2.peak_date == s2.index[1]
    assert dd2.trough_date == s2.index[2]
    assert dd2.recovery_date is None
    assert dd2.duration == s2.index[-1] - s2.index[1]

    # Curva 3 que cae desde la primera vela: r0 = log(0.8) -> MaxDD = 0.20 desde base 1.0.
    s3 = _utc_series([math.log(0.8), math.log(0.9 / 0.8)], freq="1D")
    dd3 = max_drawdown(s3)
    assert dd3.max_drawdown == pytest.approx(0.20, rel=1e-12)
    assert dd3.peak_date == s3.index[0]
    assert dd3.trough_date == s3.index[0]
    assert dd3.recovery_date is None


def test_profit_factor_simple_vs_log_and_edge_cases() -> None:
    # Demuestra numéricamente que Profit Factor en retorno simple difiere del log-retorno:
    # r = [+0.5, -0.5]
    # En log: 0.5 / 0.5 = 1.0
    # En simple: (e^0.5 - 1) / |e^-0.5 - 1| = 0.648721... / 0.393469... ≈ 1.648721...
    trades = _utc_series([0.5, -0.5], freq="1D")
    pf = profit_factor(trades)
    expected_simple_pf = math.expm1(0.5) / abs(math.expm1(-0.5))
    assert pf.profit_factor == pytest.approx(expected_simple_pf, rel=1e-12)
    assert pf.profit_factor != pytest.approx(1.0)
    assert pf.no_losses is False

    # Sin pérdidas -> inf con indicador no_losses=True.
    wins_only = _utc_series([0.02, 0.03], freq="1D")
    pf_win = profit_factor(wins_only)
    assert math.isinf(pf_win.profit_factor)
    assert pf_win.no_losses is True

    # Sin operaciones -> NaN.
    empty_trades = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype="float64")
    pf_empty = profit_factor(empty_trades)
    assert math.isnan(pf_empty.profit_factor)
    assert pf_empty.no_losses is False
    assert math.isnan(profit_factor(None).profit_factor)


def test_psr_hand_calculation_and_dsr_monotonicity() -> None:
    # Serie asimétrica concreta de 6 elementos:
    rets = [0.02, 0.02, 0.02, 0.02, 0.02, -0.04]
    s = _utc_series(rets, freq="10D")
    arr = np.array(rets, dtype=float)
    mean_e = float(np.mean(arr))
    std_e = float(np.std(arr, ddof=1))
    sr_hat = mean_e / std_e
    diff = arr - mean_e
    m2 = float(np.mean(diff**2))
    gamma3 = float(np.mean(diff**3)) / (m2**1.5)
    gamma4 = float(np.mean(diff**4)) / (m2**2.0)
    denom = math.sqrt(1.0 - gamma3 * sr_hat + ((gamma4 - 1.0) / 4.0) * (sr_hat**2))
    expected_psr = NormalDist().cdf(sr_hat * math.sqrt(len(arr) - 1) / denom)

    psr_val = probabilistic_sharpe_ratio(s, sr_benchmark=0.0)
    assert psr_val == pytest.approx(expected_psr, rel=1e-12)

    # N = 1 -> SR0 = 0 y DSR == PSR(0).
    dsr_1, sr0_1 = deflated_sharpe_ratio(s, n_trials=1, sharpe_variance=0.05)
    assert sr0_1 == 0.0
    assert dsr_1 == pytest.approx(psr_val, rel=1e-12)

    # Monotonía: DSR decrece al aumentar N y al aumentar V[SR].
    dsr_n10, sr0_n10 = deflated_sharpe_ratio(s, n_trials=10, sharpe_variance=0.04)
    dsr_n100, sr0_n100 = deflated_sharpe_ratio(s, n_trials=100, sharpe_variance=0.04)
    dsr_high_var, sr0_high_var = deflated_sharpe_ratio(s, n_trials=10, sharpe_variance=0.25)

    # Verifica fórmula exacta de SR0 para N=10, V=0.04:
    nd = NormalDist()
    expected_sr0_n10 = math.sqrt(0.04) * (
        (1.0 - EULER_GAMMA) * nd.inv_cdf(1.0 - 1.0 / 10.0)
        + EULER_GAMMA * nd.inv_cdf(1.0 - 1.0 / (10.0 * math.e))
    )
    assert sr0_n10 == pytest.approx(expected_sr0_n10, rel=1e-12)
    assert sr0_n100 > sr0_n10 > sr0_1
    assert sr0_high_var > sr0_n10
    assert dsr_n100 < dsr_n10 < dsr_1
    assert dsr_high_var < dsr_n10

    # Denominador <= 0: en una distribución de 2 puntos (gamma4 - 1 == gamma3^2),
    # el radicando (1 - gamma3/2 * SR)^2 se anula exactamente en SR = 2 / gamma3.
    base = np.array([0.0] * 10 + [1.0], dtype=float)
    base_m2 = float(np.mean((base - base.mean()) ** 2))
    base_g3 = float(np.mean((base - base.mean()) ** 3)) / (base_m2**1.5)
    shift = (2.0 / base_g3) * float(np.std(base, ddof=1)) - float(base.mean())
    extreme = _utc_series((base + shift).tolist(), freq="10D")
    with pytest.raises(ValueError, match="denominador"):
        probabilistic_sharpe_ratio(extreme)


def test_negative_skewness_reduces_psr_vs_symmetric_same_sharpe() -> None:
    # Dos series con EXACTAMENTE el mismo Sharpe por periodo (> 0) y varianza,
    # una simétrica (dos colas iguales) y otra con cola izquierda pronunciada (gamma3 < 0).
    sym_raw = np.array([-3.0, -1.0, -1.0, 1.0, 1.0, 3.0], dtype=float)
    skew_raw = np.array([-4.0, 0.2, 0.5, 0.9, 1.1, 1.3], dtype=float)

    # Normalizamos ambas a media 0.25 y std(ddof=1) = 1.0 -> mismo SR_period = 0.25.
    target_sr = 0.25
    sym = (sym_raw - sym_raw.mean()) / sym_raw.std(ddof=1) + target_sr
    skew = (skew_raw - skew_raw.mean()) / skew_raw.std(ddof=1) + target_sr

    s_sym = _utc_series(sym.tolist(), freq="10D")
    s_skew = _utc_series(skew.tolist(), freq="10D")

    sr_sym, _ = sharpe_ratio(s_sym, periods_per_year=36.525)
    sr_skew, _ = sharpe_ratio(s_skew, periods_per_year=36.525)
    assert sr_sym == pytest.approx(target_sr, rel=1e-12)
    assert sr_skew == pytest.approx(target_sr, rel=1e-12)

    psr_sym = probabilistic_sharpe_ratio(s_sym)
    psr_skew = probabilistic_sharpe_ratio(s_skew)
    assert psr_skew < psr_sym


def test_degenerate_cases_and_input_validation() -> None:
    # 1. Varianza cero (todos iguales, tanto 0.0 como constante != 0): Sharpe, Sortino, PSR = NaN.
    for const in (0.0, 0.01, -0.01):
        s_const = _utc_series([const] * 10, freq="10D")
        rep = evaluate_performance(s_const)
        assert math.isnan(rep.sharpe_per_period)
        assert math.isnan(rep.sharpe_annualized)
        assert math.isnan(rep.sortino_per_period)
        assert math.isnan(rep.sortino_annualized)
        assert rep.sortino_no_downside is False
        assert math.isnan(rep.psr)
        assert math.isnan(rep.dsr)

    # 2. Varianza > 0 pero sin retornos negativos -> Sortino = +inf con indicador.
    s_pos = _utc_series([0.01, 0.02, 0.0, 0.03, 0.01], freq="10D")
    so_pos = sortino_ratio(s_pos)
    assert math.isinf(so_pos.per_period) and so_pos.per_period > 0
    assert math.isinf(so_pos.annualized) and so_pos.annualized > 0
    assert so_pos.no_downside is True

    # 3. Serie vacía o de 1 elemento -> ValueError.
    empty = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype="float64")
    one = _utc_series([0.01], freq="10D")
    for bad in (empty, one):
        with pytest.raises(ValueError):
            evaluate_performance(bad)

    # 4. Validación estricta de índice y valores.
    naive = pd.Series([0.01, 0.02], index=pd.date_range("2024-01-01", periods=2, freq="1D"))
    with pytest.raises(ValueError, match="UTC"):
        evaluate_performance(naive)

    idx = pd.date_range("2024-01-01", periods=3, freq="10D", tz="UTC")
    with pytest.raises(ValueError, match="ordenado"):
        evaluate_performance(pd.Series([0.01, 0.02, 0.03], index=idx[[0, 2, 1]]))

    with pytest.raises(ValueError, match="duplicadas"):
        evaluate_performance(pd.Series([0.01, 0.02, 0.03], index=idx[[0, 1, 1]]))

    with pytest.raises(ValueError, match="NaN o infinitos"):
        evaluate_performance(pd.Series([0.01, np.nan, 0.02], index=idx))

    with pytest.raises(ValueError, match="NaN o infinitos"):
        evaluate_performance(pd.Series([0.01, np.inf, 0.02], index=idx))


def test_performance_report_to_dict_json_serializable_without_inf_or_nan() -> None:
    # Incluye caso con Sortino = inf y Profit Factor = inf para validar conversión a None.
    rets = _utc_series([0.01, 0.02, 0.0, 0.03, 0.015], freq="10D")
    trades = _utc_series([0.02, 0.03], freq="15D")
    report = evaluate_performance(rets, trades, n_trials=5, sharpe_variance=0.02)

    assert math.isinf(report.sortino_per_period)
    assert math.isinf(report.profit_factor)
    assert report.sortino_no_downside is True
    assert report.profit_factor_no_losses is True

    data = report.to_dict()
    assert data["sortino_per_period"] is None
    assert data["profit_factor"] is None
    assert data["sortino_no_downside"] is True
    assert data["profit_factor_no_losses"] is True

    # json.dumps con allow_nan=False falla si hubiera cualquier NaN o Infinity crudo.
    serialized = json.dumps(data, allow_nan=False)
    decoded: dict[str, Any] = json.loads(serialized)
    assert decoded["n_bars"] == 5
    assert decoded["n_trades"] == 2
    assert decoded["exposure"] == pytest.approx(0.8)


def test_save_report_creates_valid_png_and_self_contained_html(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rets = _utc_series([0.01, -0.005, 0.02, -0.01, 0.015, 0.008], freq="10D")
    trades = _utc_series([0.01, -0.005, 0.02, -0.01, 0.023], freq="10D")
    report: PerformanceReport = evaluate_performance(rets, trades, n_trials=3, sharpe_variance=0.01)
    eq = equity_curve(rets)

    html_path = tmp_path / "report.html"
    png_path = tmp_path / "report.png"
    out_html, out_png = save_report(report, eq, html_path, png_path)

    assert out_html == html_path and html_path.is_file()
    assert out_png == png_path and png_path.is_file()

    # Firma mágica estándar de PNG (8 bytes).
    png_bytes = png_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # HTML autocontenido con base64 y sin ningún enlace http/https.
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "http" not in html_text.lower()
    assert "Sharpe" in html_text
    assert "DSR" in html_text

    # Escritura atómica: si falla a mitad, el PNG anterior queda intacto.
    def boom(*_args: Any, **_kwargs: Any) -> bytes:
        raise OSError("fallo simulado al renderizar")

    monkeypatch.setattr("gold_quant_bot.backtest.report._render_chart_png", boom)
    with pytest.raises(OSError, match="fallo simulado"):
        save_report(report, eq, html_path, png_path)
    assert png_path.read_bytes() == png_bytes


@pytest.mark.filterwarnings("ignore:El periodo de evaluación")
def test_sortino_downside_uses_same_target_as_numerator() -> None:
    """Revisión: con tasa libre de riesgo, los retornos positivos pero inferiores a la
    tasa cuentan como caída. Antes devolvía inf ("sin caídas")."""
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    r = pd.Series([0.01, 0.02, 0.005, 0.015, 0.03], index=idx)
    rf = 0.012
    stats = sortino_ratio(r, risk_free_per_period=rf, periods_per_year=1.0)
    excess = r.to_numpy() - rf
    expected = excess.mean() / np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    assert stats.no_downside is False
    assert stats.per_period == pytest.approx(expected)
