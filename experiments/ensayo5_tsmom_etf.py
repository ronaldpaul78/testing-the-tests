"""Ensayo 5: momentum de series temporales (MOP 2012) sobre 6 ETFs de EE. UU., D1.

Especificación y criterios congelados en `experiments/preparacion_ensayo5.md` (§5bis, §5ter)
y `experiments/auditoria_etfs.md` (§5bis). Se ejecuta UNA sola vez:

    .venv\\Scripts\\python experiments\\ensayo5_tsmom_etf.py            # ejecuta y registra
    .venv\\Scripts\\python experiments\\ensayo5_tsmom_etf.py --verificar # reproduce sin escribir

Garantías: datos de la caché auditada (SHA-256), estrictamente anteriores al hold-out;
la ejecución normal exige un repositorio sin cambios y un log con exactamente 4 ensayos.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gold_quant_bot.backtest.portfolio import (
    PortfolioCosts,
    PortfolioResult,
    run_portfolio_backtest,
)
from gold_quant_bot.data.total_return import total_return_index
from gold_quant_bot.data.yahoo_chart import load_cached_payload, parse_chart
from gold_quant_bot.experiments.criteria import evaluate_criteria, performance
from gold_quant_bot.experiments.holdout import seal_holdout
from gold_quant_bot.experiments.run import _git_info, append_log, read_log
from gold_quant_bot.experiments.trials import sharpe_variance_daily
from gold_quant_bot.strategies.tsmom import (
    TsmomSpec,
    equal_weight_targets,
    first_decision_position,
    rebalance_flags,
    tsmom_targets,
)

TRIAL = 5
BASKET = ["GLD", "SPY", "EFA", "TLT", "DBC", "UUP"]
RESEARCH_START = pd.Timestamp("2014-01-01", tz="UTC")
SCENARIOS = {
    "base": PortfolioCosts(
        trade_bps=5.0,
        borrow_annual=0.010,
        long_distribution_factor=0.70,
        short_distribution_factor=1.0,
        cash_annual=0.0,
    ),
    "conservador": PortfolioCosts(
        trade_bps=15.0,
        borrow_annual=0.025,
        long_distribution_factor=0.70,
        short_distribution_factor=1.0,
        cash_annual=0.0,
    ),
}
CANON = TsmomSpec()
SENSITIVITY = [
    ("L = 202", replace(CANON, lookback=202)),
    ("L = 302", replace(CANON, lookback=302)),
    ("com = 48", replace(CANON, vol_com=48.0)),
    ("com = 72", replace(CANON, vol_com=72.0)),
    ("σ* = 0.12", replace(CANON, target_vol=0.12)),
    ("σ* = 0.18", replace(CANON, target_vol=0.18)),
    ("cada 17 sesiones", replace(CANON, rebalance="every_n", every_n=17)),
    ("cada 25 sesiones", replace(CANON, rebalance="every_n", every_n=25)),
]
HYPOTHESIS = (
    "Ensayo 5 (cierre de la línea solo-precio): momentum de series temporales canónico "
    "(Moskowitz-Ooi-Pedersen 2012: 252 sesiones, largo/corto, vol EWMA com=60, objetivo 15 % "
    "por activo, tope 1x, 1/N, rebalanceo mensual) sobre GLD, SPY, EFA, TLT, DBC, UUP en D1. "
    "Especificación única a priori, sin rejilla; DSR opción 2 con n_trials=5."
)


def load_data(holdout_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    opens, closes, dists = {}, {}, {}
    for t in BASKET:
        bars, dist = parse_chart(load_cached_payload(f"yahoo_{t}"))
        keep = (bars.index >= RESEARCH_START) & (bars.index < holdout_start)
        opens[t], closes[t], dists[t] = bars.loc[keep, "open"], bars.loc[keep, "close"], dist[keep]
    o, c, d = pd.DataFrame(opens), pd.DataFrame(closes), pd.DataFrame(dists).fillna(0.0)
    assert o.index.max() < holdout_start, "datos dentro del hold-out"
    assert not o.isna().any().any() and not c.isna().any().any(), "huecos inesperados"
    return o, c, d


def backtest(
    o: pd.DataFrame, c: pd.DataFrame, d: pd.DataFrame, targets: pd.DataFrame, costs: PortfolioCosts
) -> PortfolioResult:
    return run_portfolio_backtest(o, c, targets, costs, distributions=d)


def run_all() -> dict[str, object]:
    holdout_start = seal_holdout(pd.DatetimeIndex([], tz="UTC")).holdout_start
    o, c, d = load_data(holdout_start)
    tr = pd.DataFrame({t: total_return_index(c[t], d[t]) for t in BASKET})
    targets = tsmom_targets(tr, CANON)
    first = first_decision_position(targets)
    oos = first + 1  # primera sesión con posición (ejecución)
    flags = rebalance_flags(tr.index, CANON)
    long_targets = tsmom_targets(tr, replace(CANON, long_only=True))
    log = read_log()
    prior = log.loc[pd.to_numeric(log["n_trials"]) < TRIAL]
    variance = sharpe_variance_daily(prior)  # opción 2: solo ensayos 1-4

    out: dict[str, object] = {
        "oos_start": tr.index[oos],
        "oos_end": tr.index[-1],
        "sessions_oos": len(tr) - oos,
        "variance": variance,
        "first_decision": tr.index[first],
        "scenarios": {},
    }
    for name, costs in SCENARIOS.items():
        strat = backtest(o, c, d, targets, costs)
        signal_base = backtest(o, c, d, long_targets, costs)
        gross_mean = float(strat.gross_exposure.iloc[oos:].mean())
        passive = backtest(
            o,
            c,
            d,
            equal_weight_targets(tr.index, BASKET, flags, scale=min(gross_mean, 1.0), start=first),
            costs,
        )
        sens = []
        for label, spec in SENSITIVITY:
            t_p = tsmom_targets(tr, spec, anchor=first)
            r_p = backtest(o, c, d, t_p, costs)
            start = max(oos, first_decision_position(t_p) + 1)
            canon_sr = performance(strat.bar_returns.iloc[start:]).sharpe_annualized
            pert_sr = performance(r_p.bar_returns.iloc[start:]).sharpe_annualized
            sens.append((label, canon_sr, pert_sr))
        checks, reports = evaluate_criteria(
            strat.bar_returns.iloc[oos:],
            signal_base.bar_returns.iloc[oos:],
            passive.bar_returns.iloc[oos:],
            n_trials=TRIAL,
            sharpe_variance=variance,
            sensitivity=sens,
        )
        years = pd.DataFrame(
            {
                k: np.expm1(
                    r.bar_returns.iloc[oos:]
                    .groupby(r.bar_returns.index[oos:].tz_convert("America/New_York").year)
                    .sum()
                )
                for k, r in (
                    ("estrategia", strat),
                    ("valor_senal", signal_base),
                    ("pasiva", passive),
                )
            }
        )
        out["scenarios"][name] = {
            "checks": checks,
            "reports": reports,
            "sensitivity": sens,
            "years": years,
            "gross_mean": gross_mean,
            "n_trades": len(strat.trades),
            "baseline_trades": len(signal_base.trades),
            "costs": strat.costs.iloc[oos:].sum().to_dict(),
            "weights_mean": strat.weights.iloc[oos:].mean().to_dict(),
            "long_share": float((strat.weights.iloc[oos:] > 0).mean().mean()),
            "n_decisions": int(flags.iloc[oos:].sum()),
        }
    return out


def log_row(res: dict[str, object]) -> dict[str, object]:
    base = res["scenarios"]["base"]
    s, b = base["reports"]["estrategia"], base["reports"]["valor_senal"]
    commit, dirty = _git_info()
    config = {
        "pipeline": "tsmom_portfolio_v1",
        "script": "experiments/ensayo5_tsmom_etf.py",
        "basket": BASKET,
        "spec": asdict(CANON),
        "scenarios": {k: asdict(v) for k, v in SCENARIOS.items()},
        "metricas_del_log": "escenario base; ambos escenarios en experiments/ensayo5_reporte.md",
        "dsr": {"n_trials": TRIAL, "varianza_diaria_ensayos_1_4": res["variance"]},
    }
    return {
        "run_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "hypothesis": HYPOTHESIS,
        "data_start": RESEARCH_START.isoformat(),
        "data_end": res["oos_end"].isoformat(),
        "oos_start": res["oos_start"].isoformat(),
        "n_events": base["n_decisions"],
        "n_trials": TRIAL,
        "sharpe_per_period": s.sharpe_per_period,
        "sharpe_annualized": s.sharpe_annualized,
        "sortino_annualized": s.sortino_annualized,
        "profit_factor": math.nan,
        "max_drawdown": s.max_drawdown,
        "n_trades": base["n_trades"],
        "win_rate": math.nan,
        "psr": s.psr,
        "dsr": s.dsr,
        "baseline_sharpe_annualized": b.sharpe_annualized,
        "baseline_max_drawdown": b.max_drawdown,
        "baseline_n_trades": base["baseline_trades"],
        "config": json.dumps(config, sort_keys=True, default=str),
    }


def report(res: dict[str, object], verdict: bool) -> str:
    lines = [
        "# Ensayo 5 — Reporte (momentum de series temporales, 6 ETFs, D1)",
        "",
        f"Fuera de muestra: **{res['oos_start']} → {res['oos_end']}** "
        f"({res['sessions_oos']} sesiones). Primera decisión: {res['first_decision']}. "
        f"V[SR] diario (ensayos 1–4): {res['variance']:.6f}; n_trials = 5.",
        "",
        f"## Veredicto: {'APROBADO' if verdict else 'RECHAZADO'}",
        "",
    ]
    for name, sc in res["scenarios"].items():
        lines += [
            f"## Escenario {name}",
            "",
            "| Métrica | Estrategia | Valor de la señal (siempre larga) "
            "| Pasiva 1/N igual exposición |",
            "|---|---|---|---|",
        ]
        r = sc["reports"]
        for label, attr, fmt in (
            ("Sharpe anualizado", "sharpe_annualized", "{:.3f}"),
            ("Sortino anualizado", "sortino_annualized", "{:.3f}"),
            ("CAGR", "cagr", "{:.2%}"),
            ("Retorno total", "total_return", "{:.2%}"),
            ("Máx. drawdown", "max_drawdown", "{:.2%}"),
            ("Calmar", "calmar", "{:.3f}"),
            ("PSR", "psr", "{:.3f}"),
            ("DSR", "dsr", "{:.3f}"),
        ):
            vals = [
                fmt.format(getattr(r[k], attr)) for k in ("estrategia", "valor_senal", "pasiva")
            ]
            lines.append(f"| {label} | " + " | ".join(vals) + " |")
        costs = sc["costs"]
        lines += [
            "",
            f"Exposición bruta media: {sc['gross_mean']:.3f}; operaciones: {sc['n_trades']}; "
            f"decisiones: {sc['n_decisions']}; "
            f"fracción de tiempo en largo: {sc['long_share']:.1%}.",
            f"Costos acumulados (fracción del capital inicial): "
            f"negociación {costs['trading']:.4f}, préstamo {costs['borrow']:.4f}, "
            f"distribuciones netas {costs['distributions']:+.4f}.",
            "",
            "| Criterio | Valor | Umbral | ¿Cumple? |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {ck.name} | {ck.value} | {ck.threshold} | {'✅' if ck.passed else '❌'} |"
            for ck in sc["checks"]
        ]
        lines += [
            "",
            "| Sensibilidad | Sharpe canónico (misma ventana) | Sharpe perturbado | Caída |",
            "|---|---|---|---|",
        ]
        for label, cs, ps in sc["sensitivity"]:
            drop = (cs - ps) / cs if cs > 0 else float("nan")
            lines.append(f"| {label} | {cs:.3f} | {ps:.3f} | {drop:+.1%} |")
        lines += ["", "| Año | Estrategia | Valor de la señal | Pasiva |", "|---|---|---|---|"]
        for year, row in sc["years"].iterrows():
            lines.append(
                f"| {year} | {row['estrategia']:+.2%} | {row['valor_senal']:+.2%} "
                f"| {row['pasiva']:+.2%} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(verify: bool) -> int:
    log = read_log()
    trials = pd.to_numeric(log["n_trials"]).tolist()
    if verify:
        if TRIAL not in trials:
            raise SystemExit("El ensayo 5 aún no está registrado")
    else:
        _, dirty = _git_info()
        if dirty:
            raise SystemExit("Repositorio con cambios sin commit: el ensayo exige un commit limpio")
        if trials != [1, 2, 3, 4]:
            raise SystemExit(f"El log debe tener exactamente los ensayos 1-4 (tiene {trials})")
    res = run_all()
    verdict = all(ck.passed for sc in res["scenarios"].values() for ck in sc["checks"])
    row = log_row(res)
    if verify:
        logged = log.loc[pd.to_numeric(log["n_trials"]) == TRIAL].iloc[0]
        keys = [
            "sharpe_per_period",
            "sharpe_annualized",
            "max_drawdown",
            "psr",
            "dsr",
            "n_trades",
            "baseline_sharpe_annualized",
            "baseline_n_trades",
            "n_events",
        ]
        ok = all(
            math.isclose(float(row[k]), float(logged[k]), rel_tol=1e-9, abs_tol=1e-12) for k in keys
        )
        print("REPRODUCIDO" if ok else "NO COINCIDE")
        return 0 if ok else 1
    append_log(row)
    Path("experiments/ensayo5_reporte.md").write_text(report(res, verdict), encoding="utf-8")
    print(report(res, verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(verify="--verificar" in sys.argv))
