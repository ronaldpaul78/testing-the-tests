"""Comprobador automático de los criterios de aceptación congelados (ensayo 5 y siguientes).

Todos deben cumplirse a la vez, netos de costos, en CADA escenario de costos:
1. DSR > 0.95 (n_trials y V[SR] según la decisión aprobada: opción 2).
2. Sharpe anualizado > el de la línea base "valor de la señal" y > el de la pasiva de
   igual exposición.
3. Frente a la línea base "valor de la señal": MaxDD al menos un 25 % menor; Calmar
   ≥ 1.25 × el suyo; CAGR ≥ 50 % del suyo y > 0. Si su CAGR ≤ 0: CAGR > 0 y Calmar mayor.
4. Retorno positivo en ≥ 60 % de los años naturales fuera de muestra; Sharpe canónico > 0
   y caída del Sharpe < 25 % en TODAS las perturbaciones de sensibilidad.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gold_quant_bot.backtest.metrics import PerformanceReport, evaluate_performance


@dataclass(frozen=True)
class AcceptanceCriteria:
    dsr_min: float = 0.95
    maxdd_reduction: float = 0.25
    calmar_multiple: float = 1.25
    cagr_fraction: float = 0.50
    positive_years_fraction: float = 0.60
    max_sensitivity_drop: float = 0.25


@dataclass(frozen=True)
class Check:
    name: str
    value: str
    threshold: str
    passed: bool


def performance(
    returns: pd.Series, n_trials: int = 1, sharpe_variance: float = 0.0
) -> PerformanceReport:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return evaluate_performance(returns, n_trials=n_trials, sharpe_variance=sharpe_variance)


def calendar_year_returns(log_returns: pd.Series, tz: str = "America/New_York") -> pd.Series:
    """Retorno simple de cada año natural (en la zona horaria del calendario)."""
    years = log_returns.index.tz_convert(tz).year
    return np.expm1(log_returns.groupby(years).sum()).rename("retorno_anual")


def sensitivity_drop(canonical_sharpe: float, perturbed_sharpe: float) -> float:
    """Caída relativa del Sharpe; inf si el canónico no es positivo."""
    if not canonical_sharpe > 0:
        return float("inf")
    return (canonical_sharpe - perturbed_sharpe) / canonical_sharpe


def evaluate_criteria(
    strategy: pd.Series,
    signal_baseline: pd.Series,
    passive_baseline: pd.Series,
    *,
    n_trials: int,
    sharpe_variance: float,
    sensitivity: list[tuple[str, float, float]],
    criteria: AcceptanceCriteria | None = None,
    tz: str = "America/New_York",
) -> tuple[list[Check], dict[str, PerformanceReport]]:
    """Evalúa todos los criterios.

    `sensitivity` = [(nombre, Sharpe canónico, Sharpe perturbado)].
    """
    c = criteria or AcceptanceCriteria()
    if not (
        strategy.index.equals(signal_baseline.index)
        and strategy.index.equals(passive_baseline.index)
    ):
        raise ValueError("Estrategia y líneas base deben cubrir exactamente las mismas sesiones")
    s = performance(strategy, n_trials, sharpe_variance)
    b = performance(signal_baseline)
    p = performance(passive_baseline)
    checks: list[Check] = []

    def add(name: str, value: str, threshold: str, ok: object) -> None:
        checks.append(Check(name, value, threshold, bool(ok)))

    add("DSR", f"{s.dsr:.3f}", f"> {c.dsr_min}", s.dsr > c.dsr_min)
    add(
        "Sharpe vs valor de la señal",
        f"{s.sharpe_annualized:.3f} vs {b.sharpe_annualized:.3f}",
        "mayor",
        s.sharpe_annualized > b.sharpe_annualized,
    )
    add(
        "Sharpe vs pasiva igual exposición",
        f"{s.sharpe_annualized:.3f} vs {p.sharpe_annualized:.3f}",
        "mayor",
        s.sharpe_annualized > p.sharpe_annualized,
    )
    limit_dd = (1 - c.maxdd_reduction) * b.max_drawdown
    add(
        "MaxDD",
        f"{s.max_drawdown:.2%} vs {b.max_drawdown:.2%}",
        f"≤ {limit_dd:.2%}",
        s.max_drawdown <= limit_dd,
    )
    # Con CAGR de la línea base <= 0 la regla general ya exige CAGR > 0 y su umbral de
    # Calmar (1.25 x un valor negativo) es más laxo: se usa la versión explícita y legible.
    if b.cagr > 0:
        add(
            "Calmar",
            f"{s.calmar:.3f} vs {b.calmar:.3f}",
            f"≥ {c.calmar_multiple * b.calmar:.3f}",
            s.calmar >= c.calmar_multiple * b.calmar,
        )
        add(
            "CAGR",
            f"{s.cagr:.2%} vs {b.cagr:.2%}",
            f"≥ {c.cagr_fraction * b.cagr:.2%} y > 0",
            s.cagr >= c.cagr_fraction * b.cagr and s.cagr > 0,
        )
    else:
        add(
            "Calmar",
            f"{s.calmar:.3f} vs {b.calmar:.3f}",
            "mayor (línea base con CAGR ≤ 0)",
            s.calmar > b.calmar,
        )
        add("CAGR", f"{s.cagr:.2%} vs {b.cagr:.2%}", "> 0 (línea base con CAGR ≤ 0)", s.cagr > 0)
    years = calendar_year_returns(strategy, tz)
    frac = float((years > 0).mean()) if len(years) else 0.0
    add(
        "Años positivos",
        f"{int((years > 0).sum())}/{len(years)} = {frac:.1%}",
        f"≥ {c.positive_years_fraction:.0%}",
        frac >= c.positive_years_fraction,
    )
    drops = [sensitivity_drop(canon, pert) for _, canon, pert in sensitivity]
    worst = max(drops) if drops else float("inf")
    add(
        "Sensibilidad ±20 %",
        f"caída máx. {worst:.1%}" if np.isfinite(worst) else "Sharpe canónico ≤ 0",
        f"< {c.max_sensitivity_drop:.0%} en las {len(drops)}",
        bool(drops) and worst < c.max_sensitivity_drop,
    )
    return checks, {"estrategia": s, "valor_senal": b, "pasiva": p}
