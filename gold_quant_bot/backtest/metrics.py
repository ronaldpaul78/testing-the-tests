"""Métricas de rendimiento, drawdown, PSR y Deflated Sharpe Ratio (SPEC §6).

Todas las series de entrada usan log-retornos con índice ``DatetimeIndex`` en UTC,
ordenado y sin duplicados. Nunca se calculan métricas sobre datos con NaN o ±inf.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

SECONDS_PER_YEAR: float = 365.25 * 86400.0
MIN_RELIABLE_ANNUALIZATION_DAYS: int = 30
EULER_GAMMA: float = 0.5772156649015329
_STANDARD_NORMAL = NormalDist(mu=0.0, sigma=1.0)


@dataclass(frozen=True)
class DrawdownStats:
    """Estadísticas del máximo drawdown sobre la curva de equity."""

    max_drawdown: float
    peak_date: pd.Timestamp
    trough_date: pd.Timestamp
    recovery_date: pd.Timestamp | None
    duration: pd.Timedelta


@dataclass(frozen=True)
class ProfitFactorStats:
    """Profit Factor en retorno simple y bandera cuando no hay pérdidas."""

    profit_factor: float
    no_losses: bool


@dataclass(frozen=True)
class SortinoStats:
    """Sortino por periodo y anualizado con indicador de ausencia de retornos negativos."""

    per_period: float
    annualized: float
    no_downside: bool


def _clean_json_float(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return float(value)


@dataclass(frozen=True)
class PerformanceReport:
    """Resumen completo de rendimiento de una estrategia (serializable a JSON)."""

    start: pd.Timestamp
    end: pd.Timestamp
    n_bars: int
    periods_per_year: float
    total_return: float
    cagr: float
    sharpe_per_period: float
    sharpe_annualized: float
    sortino_per_period: float
    sortino_annualized: float
    sortino_no_downside: bool
    calmar: float
    max_drawdown: float
    drawdown_peak_date: pd.Timestamp
    drawdown_trough_date: pd.Timestamp
    drawdown_recovery_date: pd.Timestamp | None
    drawdown_duration: pd.Timedelta
    n_trades: int
    win_rate: float
    profit_factor: float
    profit_factor_no_losses: bool
    expectancy: float
    exposure: float
    skewness: float
    kurtosis: float
    psr: float
    dsr: float
    dsr_benchmark: float
    n_trials: int
    sharpe_variance: float

    def to_dict(self) -> dict[str, Any]:
        """Convierte el reporte a un diccionario estrictamente serializable a JSON.

        Los valores ``NaN`` o ``±inf`` se representan como ``None`` junto a los
        indicadores booleanos ``sortino_no_downside`` y ``profit_factor_no_losses``.
        """
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "n_bars": self.n_bars,
            "periods_per_year": _clean_json_float(self.periods_per_year),
            "total_return": _clean_json_float(self.total_return),
            "cagr": _clean_json_float(self.cagr),
            "sharpe_per_period": _clean_json_float(self.sharpe_per_period),
            "sharpe_annualized": _clean_json_float(self.sharpe_annualized),
            "sortino_per_period": _clean_json_float(self.sortino_per_period),
            "sortino_annualized": _clean_json_float(self.sortino_annualized),
            "sortino_no_downside": self.sortino_no_downside,
            "calmar": _clean_json_float(self.calmar),
            "max_drawdown": _clean_json_float(self.max_drawdown),
            "drawdown_peak_date": self.drawdown_peak_date.isoformat(),
            "drawdown_trough_date": self.drawdown_trough_date.isoformat(),
            "drawdown_recovery_date": (
                self.drawdown_recovery_date.isoformat()
                if self.drawdown_recovery_date is not None
                else None
            ),
            "drawdown_duration_seconds": float(self.drawdown_duration.total_seconds()),
            "n_trades": self.n_trades,
            "win_rate": _clean_json_float(self.win_rate),
            "profit_factor": _clean_json_float(self.profit_factor),
            "profit_factor_no_losses": self.profit_factor_no_losses,
            "expectancy": _clean_json_float(self.expectancy),
            "exposure": _clean_json_float(self.exposure),
            "skewness": _clean_json_float(self.skewness),
            "kurtosis": _clean_json_float(self.kurtosis),
            "psr": _clean_json_float(self.psr),
            "dsr": _clean_json_float(self.dsr),
            "dsr_benchmark": _clean_json_float(self.dsr_benchmark),
            "n_trials": self.n_trials,
            "sharpe_variance": _clean_json_float(self.sharpe_variance),
        }


def validate_return_series(
    series: pd.Series,
    *,
    name: str = "returns",
    min_length: int = 2,
) -> pd.Series:
    """Valida una serie de log-retornos con índice UTC, ordenada y sin NaN/±inf."""
    if not isinstance(series, pd.Series):
        raise TypeError(f"`{name}` debe ser un pd.Series")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"`{name}` debe tener un DatetimeIndex")
    if series.index.tz is None:
        raise ValueError(f"`{name}` debe tener zona horaria explícita (UTC)")
    if series.index.isna().any():
        raise ValueError(f"`{name}` contiene marcas de tiempo NaT")
    if series.index.has_duplicates:
        raise ValueError(f"`{name}` contiene marcas de tiempo duplicadas")
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"`{name}` debe estar ordenado cronológicamente")

    if len(series) < min_length:
        raise ValueError(
            f"`{name}` requiere al menos {min_length} observaciones (recibidas: {len(series)})"
        )

    out = series.copy()
    out.index = out.index.tz_convert("UTC")
    numeric = pd.to_numeric(out, errors="raise").astype("float64")
    vals = numeric.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError(f"`{name}` contiene valores NaN o infinitos")
    return numeric


def _elapsed_years(index: pd.DatetimeIndex) -> float:
    elapsed_sec = float((index[-1] - index[0]).total_seconds())
    if elapsed_sec <= 0.0:
        raise ValueError("El rango temporal de los retornos debe ser positivo")
    return elapsed_sec / SECONDS_PER_YEAR


def _warn_if_short_period(index: pd.DatetimeIndex) -> None:
    if (index[-1] - index[0]) < pd.Timedelta(days=MIN_RELIABLE_ANNUALIZATION_DAYS):
        warnings.warn(
            "El periodo de evaluación es menor de 30 días; la anualización no es fiable.",
            UserWarning,
            stacklevel=3,
        )


def infer_periods_per_year(index: pd.DatetimeIndex) -> float:
    """Calcula `periods_per_year` empíricamente sin asumir calendarios fijos.

    Fórmula:
        ``periods_per_year = T / ((t_{T-1} - t_0) / 365.25 días)``
    """
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("`index` debe ser un DatetimeIndex con zona horaria UTC")
    if len(index) < 2:
        raise ValueError("Se requieren al menos 2 observaciones para inferir `periods_per_year`")
    if not index.is_monotonic_increasing:
        raise ValueError("`index` debe estar ordenado cronológicamente")
    _warn_if_short_period(index)
    return float(len(index)) / _elapsed_years(index)


def _resolve_periods_per_year(
    index: pd.DatetimeIndex,
    periods_per_year: float | None,
) -> float:
    if periods_per_year is None:
        return infer_periods_per_year(index)
    if not math.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise ValueError("`periods_per_year` debe ser finito y positivo")
    _warn_if_short_period(index)
    return float(periods_per_year)


def _validate_risk_free(risk_free_per_period: float) -> float:
    rf = float(risk_free_per_period)
    if not math.isfinite(rf):
        raise ValueError("`risk_free_per_period` debe ser finito")
    return rf


def equity_curve(log_returns: pd.Series) -> pd.Series:
    """Construye la curva de equity ``E_t = exp(cumsum(r_t))`` partiendo de 1.0."""
    clean = validate_return_series(log_returns, name="log_returns", min_length=2)
    eq = np.exp(clean.cumsum())
    return eq.rename("equity")


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Serie de drawdown relativo ``E_t / max(1.0, max_{i <= t} E_i) - 1`` (<= 0)."""
    if not isinstance(equity, pd.Series) or not isinstance(equity.index, pd.DatetimeIndex):
        raise TypeError("`equity` debe ser un pd.Series con DatetimeIndex")
    if equity.index.tz is None:
        raise ValueError("`equity` debe tener zona horaria UTC")
    if equity.index.has_duplicates or not equity.index.is_monotonic_increasing:
        raise ValueError("`equity` debe estar ordenado y sin duplicados")
    vals = equity.to_numpy(dtype=float)
    if len(vals) < 2 or not np.isfinite(vals).all() or (vals <= 0.0).any():
        raise ValueError("`equity` debe tener >= 2 valores finitos y positivos")

    running_peak = np.maximum(1.0, equity.cummax())
    return (equity / running_peak - 1.0).rename("drawdown")


def sharpe_ratio(
    log_returns: pd.Series,
    *,
    risk_free_per_period: float = 0.0,
    periods_per_year: float | None = None,
) -> tuple[float, float]:
    """Sharpe por periodo y anualizado con desviación muestral (``ddof=1``).

    Fórmula:
        ``e_t = r_t - r_f``
        ``SR_period = mean(e) / std(e, ddof=1)``
        ``SR_ann = SR_period * sqrt(periods_per_year)``
    Con varianza cero devuelve ``(NaN, NaN)``.
    """
    clean = validate_return_series(log_returns, name="log_returns", min_length=2)
    rf = _validate_risk_free(risk_free_per_period)
    ppy = _resolve_periods_per_year(clean.index, periods_per_year)

    excess = clean.to_numpy(dtype=float) - rf
    if float(np.ptp(excess)) == 0.0:
        return math.nan, math.nan

    std = float(np.std(excess, ddof=1))
    if std == 0.0:
        return math.nan, math.nan

    sr_period = float(np.mean(excess)) / std
    sr_ann = sr_period * math.sqrt(ppy)
    return sr_period, sr_ann


def sortino_ratio(
    log_returns: pd.Series,
    *,
    risk_free_per_period: float = 0.0,
    periods_per_year: float | None = None,
) -> SortinoStats:
    """Ratio de Sortino con objetivo 0 sobre todas las observaciones (Sortino & van der Meer).

    Fórmula:
        ``DD = sqrt(mean(min(r_t - r_f, 0)^2))`` sobre las ``T`` observaciones totales
        ``Sortino_period = mean(r_t - r_f) / DD``
        ``Sortino_ann = Sortino_period * sqrt(periods_per_year)``

    La desviación a la baja promedia sobre todas las ``T`` velas (y no solo las negativas)
    para ponderar correctamente la frecuencia de las pérdidas junto con su severidad.
    - Con varianza cero devuelve ``NaN`` (nunca ``inf``).
    - Con varianza > 0 y sin retornos negativos (``DD == 0``) devuelve ``inf`` con
      ``no_downside=True``.
    """
    clean = validate_return_series(log_returns, name="log_returns", min_length=2)
    rf = _validate_risk_free(risk_free_per_period)
    ppy = _resolve_periods_per_year(clean.index, periods_per_year)

    vals = clean.to_numpy(dtype=float)
    excess = vals - rf
    if float(np.ptp(vals)) == 0.0:
        return SortinoStats(per_period=math.nan, annualized=math.nan, no_downside=False)

    # El objetivo de la desviación a la baja es el mismo que se resta en el numerador
    # (la tasa libre de riesgo); con r_f = 0 coincide con el objetivo 0.
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)))
    mean_excess = float(np.mean(excess))

    if downside_dev == 0.0:
        if mean_excess > 0.0:
            return SortinoStats(per_period=math.inf, annualized=math.inf, no_downside=True)
        if mean_excess < 0.0:
            return SortinoStats(per_period=-math.inf, annualized=-math.inf, no_downside=True)
        return SortinoStats(per_period=math.nan, annualized=math.nan, no_downside=True)

    per_period = mean_excess / downside_dev
    return SortinoStats(
        per_period=per_period,
        annualized=per_period * math.sqrt(ppy),
        no_downside=False,
    )


def profit_factor(trade_log_returns: pd.Series | None) -> ProfitFactorStats:
    """Profit Factor sobre retornos simples netos por operación.

    Fórmula:
        ``R_k = exp(r_k) - 1``
        ``PF = sum(R_k para R_k > 0) / |sum(R_k para R_k < 0)|``

    - Sin operaciones: ``NaN`` (``no_losses=False``).
    - Sin pérdidas con ganancias > 0: ``inf`` (``no_losses=True``).
    """
    if trade_log_returns is None:
        return ProfitFactorStats(profit_factor=math.nan, no_losses=False)
    clean = validate_return_series(trade_log_returns, name="trade_returns", min_length=0)
    if len(clean) == 0:
        return ProfitFactorStats(profit_factor=math.nan, no_losses=False)

    simple = np.expm1(clean.to_numpy(dtype=float))
    gross_profit = float(np.sum(simple[simple > 0.0]))
    gross_loss = float(np.abs(np.sum(simple[simple < 0.0])))

    if gross_loss == 0.0:
        if gross_profit > 0.0:
            return ProfitFactorStats(profit_factor=math.inf, no_losses=True)
        return ProfitFactorStats(profit_factor=math.nan, no_losses=True)
    return ProfitFactorStats(profit_factor=gross_profit / gross_loss, no_losses=False)


def max_drawdown(log_returns: pd.Series) -> DrawdownStats:
    """Calcula el máximo drawdown sobre ``equity = exp(cumsum(r))`` partiendo de 1.0.

    Fórmula:
        ``P_t = max(1.0, max_{i <= t} E_i)``
        ``dd_t = 1 - E_t / P_t``
        ``MaxDD = max_t dd_t`` (magnitud en fracción en ``[0, 1]``).
    """
    eq = equity_curve(log_returns)
    eq_vals = eq.to_numpy(dtype=float)
    peak_vals = np.maximum(1.0, np.maximum.accumulate(eq_vals))
    dd_vals = 1.0 - eq_vals / peak_vals
    idx = eq.index

    max_dd = float(np.max(dd_vals))
    if max_dd <= 0.0:
        return DrawdownStats(
            max_drawdown=0.0,
            peak_date=idx[0],
            trough_date=idx[0],
            recovery_date=idx[0],
            duration=pd.Timedelta(0),
        )

    trough_pos = int(np.argmax(dd_vals))
    trough_date = idx[trough_pos]
    peak_level = float(peak_vals[trough_pos])

    # Si ninguna vela hasta el valle alcanzó `peak_level` (p. ej. caída desde bar 0 < 1.0),
    # el pico corresponde al capital inicial 1.0 anclado al inicio de la serie.
    if peak_level == 1.0 and not bool((eq_vals[: trough_pos + 1] >= 1.0 - 1e-12).any()):
        peak_date = idx[0]
    else:
        peak_pos = int(np.argmax(eq_vals[: trough_pos + 1]))
        peak_date = idx[peak_pos]

    post_eq = eq_vals[trough_pos + 1 :]
    recovered = np.flatnonzero(post_eq >= peak_level * (1.0 - 1e-12))
    if recovered.size > 0:
        rec_pos = trough_pos + 1 + int(recovered[0])
        recovery_date: pd.Timestamp | None = idx[rec_pos]
        duration = recovery_date - peak_date
    else:
        recovery_date = None
        duration = idx[-1] - peak_date

    return DrawdownStats(
        max_drawdown=max_dd,
        peak_date=peak_date,
        trough_date=trough_date,
        recovery_date=recovery_date,
        duration=duration,
    )


def _moments_and_psr(
    excess: np.ndarray,
    *,
    sr_benchmark: float,
) -> tuple[float, float, float]:
    """Devuelve ``(skewness, kurtosis_raw, psr)`` usando Sharpe por periodo ``ddof=1``."""
    if not math.isfinite(sr_benchmark):
        raise ValueError("El Sharpe de referencia `sr_benchmark` debe ser finito")
    if float(np.ptp(excess)) == 0.0:
        return math.nan, math.nan, math.nan

    std = float(np.std(excess, ddof=1))
    if std == 0.0:
        return math.nan, math.nan, math.nan

    n = len(excess)
    mean_e = float(np.mean(excess))
    sr_hat = mean_e / std
    diff = excess - mean_e
    m2 = float(np.mean(diff * diff))
    m3 = float(np.mean(diff**3))
    m4 = float(np.mean(diff**4))

    gamma3 = m3 / (m2**1.5)
    gamma4 = m4 / (m2**2.0)

    denom_sq = 1.0 - gamma3 * sr_hat + ((gamma4 - 1.0) / 4.0) * (sr_hat**2)
    if not math.isfinite(denom_sq) or denom_sq <= 1e-15:
        raise ValueError(
            "El denominador bajo la raíz en PSR/DSR es <= 0 (asimetría/curtosis extrema)"
        )

    z = (sr_hat - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return gamma3, gamma4, float(_STANDARD_NORMAL.cdf(z))


def probabilistic_sharpe_ratio(
    log_returns: pd.Series,
    *,
    sr_benchmark: float = 0.0,
    risk_free_per_period: float = 0.0,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012) sobre Sharpe por periodo.

    Fórmula:
        ``PSR(SR*) = Φ((ŜR − SR*)·√(T−1) / √(1 − γ₃·ŜR + ((γ₄ − 1)/4)·ŜR²))``
    donde ``ŜR`` es el Sharpe **por periodo** (``ddof=1``), ``γ₃`` la asimetría y ``γ₄`` la
    curtosis no en exceso (normal = 3). Con varianza cero devuelve ``NaN``.
    """
    clean = validate_return_series(log_returns, name="log_returns", min_length=2)
    rf = _validate_risk_free(risk_free_per_period)
    excess = clean.to_numpy(dtype=float) - rf
    _, _, psr = _moments_and_psr(excess, sr_benchmark=float(sr_benchmark))
    return psr


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Umbral ``SR₀`` del Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Fórmula:
        - Si ``N == 1``: ``SR₀ = 0.0`` (equivale a comparar contra Sharpe 0: ``DSR = PSR(0)``).
        - Si ``N > 1``:
          ``SR₀ = √V[ŜR_n] · ((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))``
          con ``γ ≈ 0.5772156649`` (constante de Euler-Mascheroni).
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("`n_trials` debe ser un entero >= 1")
    var = float(sharpe_variance)
    if not math.isfinite(var) or var < 0.0:
        raise ValueError("`sharpe_variance` debe ser finito y >= 0")

    if n_trials == 1 or var == 0.0:
        return 0.0

    z1 = _STANDARD_NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _STANDARD_NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe_ratio(
    log_returns: pd.Series,
    *,
    n_trials: int = 1,
    sharpe_variance: float = 0.0,
    risk_free_per_period: float = 0.0,
) -> tuple[float, float]:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014) sobre Sharpe por periodo.

    Devuelve ``(dsr, sr0)`` donde ``dsr = PSR(sr0)``. Con ``n_trials = 1``,
    ``sr0 = 0.0`` y ``dsr = PSR(0)``.
    """
    clean = validate_return_series(log_returns, name="log_returns", min_length=2)
    rf = _validate_risk_free(risk_free_per_period)
    sr0 = expected_max_sharpe(n_trials, sharpe_variance)
    excess = clean.to_numpy(dtype=float) - rf
    _, _, dsr = _moments_and_psr(excess, sr_benchmark=sr0)
    return dsr, sr0


def evaluate_performance(
    returns: pd.Series,
    trade_returns: pd.Series | None = None,
    *,
    periods_per_year: float | None = None,
    risk_free_per_period: float = 0.0,
    n_trials: int = 1,
    sharpe_variance: float = 0.0,
) -> PerformanceReport:
    """Calcula el conjunto completo de métricas y devuelve `PerformanceReport`.

    Parámetros:
        returns: Serie de log-retornos por vela (UTC, ordenada, sin NaN/±inf).
        trade_returns: Serie opcional de log-retornos netos por operación (indexada al cierre).
        periods_per_year: Factor anualización explícito; si es ``None``, se infiere como
            ``T / años_transcurridos``.
        risk_free_per_period: Tasa libre de riesgo por periodo (log-retorno).
        n_trials: Número acumulado de ensayos ``N >= 1`` para DSR.
        sharpe_variance: Varianza ``V[ŜR_n]`` de los Sharpe por periodo entre ensayos.
    """
    clean_bars = validate_return_series(returns, name="returns", min_length=2)
    rf = _validate_risk_free(risk_free_per_period)
    ppy = _resolve_periods_per_year(clean_bars.index, periods_per_year)
    sr0 = expected_max_sharpe(n_trials, sharpe_variance)

    bar_vals = clean_bars.to_numpy(dtype=float)
    excess = bar_vals - rf

    sum_log = float(np.sum(bar_vals))
    total_return = float(math.expm1(sum_log))
    years = _elapsed_years(clean_bars.index)
    cagr = float(math.expm1(sum_log / years))

    sr_period, sr_ann = sharpe_ratio(
        clean_bars,
        risk_free_per_period=rf,
        periods_per_year=ppy,
    )
    sortino = sortino_ratio(
        clean_bars,
        risk_free_per_period=rf,
        periods_per_year=ppy,
    )
    dd = max_drawdown(clean_bars)

    if dd.max_drawdown > 0.0:
        calmar = cagr / abs(dd.max_drawdown)
    elif cagr > 0.0:
        calmar = math.inf
    else:
        calmar = math.nan

    gamma3, gamma4, psr = _moments_and_psr(excess, sr_benchmark=0.0)
    _, _, dsr = _moments_and_psr(excess, sr_benchmark=sr0)

    exposure = float(np.mean(bar_vals != 0.0))

    pf_stats = profit_factor(trade_returns)
    if trade_returns is None:
        n_trades = 0
        win_rate = math.nan
        expectancy = math.nan
    else:
        clean_trades = validate_return_series(trade_returns, name="trade_returns", min_length=0)
        n_trades = len(clean_trades)
        if n_trades == 0:
            win_rate = math.nan
            expectancy = math.nan
        else:
            simple_trades = np.expm1(clean_trades.to_numpy(dtype=float))
            win_rate = float(np.mean(simple_trades > 0.0))
            expectancy = float(np.mean(simple_trades))

    return PerformanceReport(
        start=clean_bars.index[0],
        end=clean_bars.index[-1],
        n_bars=len(clean_bars),
        periods_per_year=ppy,
        total_return=total_return,
        cagr=cagr,
        sharpe_per_period=sr_period,
        sharpe_annualized=sr_ann,
        sortino_per_period=sortino.per_period,
        sortino_annualized=sortino.annualized,
        sortino_no_downside=sortino.no_downside,
        calmar=calmar,
        max_drawdown=dd.max_drawdown,
        drawdown_peak_date=dd.peak_date,
        drawdown_trough_date=dd.trough_date,
        drawdown_recovery_date=dd.recovery_date,
        drawdown_duration=dd.duration,
        n_trades=n_trades,
        win_rate=win_rate,
        profit_factor=pf_stats.profit_factor,
        profit_factor_no_losses=pf_stats.no_losses,
        expectancy=expectancy,
        exposure=exposure,
        skewness=gamma3,
        kurtosis=gamma4,
        psr=psr,
        dsr=dsr,
        dsr_benchmark=sr0,
        n_trials=n_trials,
        sharpe_variance=float(sharpe_variance),
    )
