"""Generación de las 15 tablas ``booktabs`` (.tex) y ``macros.tex`` desde ``metrics_summary.json``.

Solo lee ``paper/metrics_summary.json``; ningún número se escribe a mano. Toda celda
usa precisión fija por columna, inglés, ``$-$`` para signos negativos, ``\\%`` para
porcentajes, ``--`` para ``None``/``NaN`` y solo reglas ``booktabs``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gold_quant_bot.paper.labels import feature_label, safeguard_label

MACRO_NAME_REGEX = re.compile(r"^\\[A-Za-z]+$")

DIGIT_WORDS: dict[str, str] = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
}

TABLE_FILENAMES: tuple[str, ...] = (
    "t01_safeguards_mutations.tex",
    "t02_data_sources.tex",
    "t03a_cfd_spreads.tex",
    "t03b_cfd_swaps.tex",
    "t04a_trials_registry.tex",
    "t04b_trials_recomputed.tex",
    "t05a_trial5_returns.tex",
    "t05b_trial5_risk.tex",
    "t05c_trial5_criteria_base.tex",
    "t05d_trial5_criteria_conservative.tex",
    "t06_trial5_sensitivity.tex",
    "t07_diagnostic.tex",
    "t08_ablation_path.tex",
    "t09_ablation_loo.tex",
    "t10_noise_floor.tex",
)


@dataclass(frozen=True)
class MacroSpec:
    """Especificación declarativa de una macro escalar extraída de `metrics_summary.json`."""

    name: str
    path: tuple[str | int, ...]
    decimals: int | None
    kind: str = "float"  # "float" | "int" | "date" | "sci"


def _trial_word(n: int) -> str:
    return DIGIT_WORDS[str(n)]


def build_macro_specs() -> tuple[MacroSpec, ...]:
    """Regla documentada: rutas canónicas del JSON -> ``\\PascalCaseOnlyLetters``."""
    specs: list[MacroSpec] = []
    for trial_idx in range(1, 6):
        tw = _trial_word(trial_idx)
        pos = trial_idx - 1
        specs.append(
            MacroSpec(
                f"\\Trial{tw}Sharpe",
                ("trials", "items", pos, "log_metrics", "sharpe_annualized"),
                3,
            )
        )
        specs.append(
            MacroSpec(
                f"\\Trial{tw}Dsr",
                ("trials", "items", pos, "log_metrics", "dsr"),
                3,
            )
        )
        if trial_idx <= 4:
            # Solo ensayos 1-4 usan meta-modelo LightGBM con AUC OOS.
            specs.append(
                MacroSpec(
                    f"\\Trial{tw}Auc",
                    ("trials", "items", pos, "recomputed_metrics", "auc_oos"),
                    3,
                )
            )
            specs.append(
                MacroSpec(
                    f"\\Trial{tw}Trades",
                    ("trials", "items", pos, "log_metrics", "n_trades"),
                    None,
                    "int",
                )
            )
        else:
            specs.append(
                MacroSpec(
                    "\\TrialFiveTrades",
                    ("trials", "items", pos, "log_metrics", "n_trades"),
                    None,
                    "int",
                )
            )

    specs.extend(
        [
            MacroSpec(
                "\\TrialFiveConsSharpe",
                (
                    "trial5",
                    "scenarios",
                    "conservador",
                    "reports",
                    "estrategia",
                    "sharpe_annualized",
                ),
                3,
            ),
            MacroSpec(
                "\\TrialFiveConsDsr",
                ("trial5", "scenarios", "conservador", "reports", "estrategia", "dsr"),
                3,
            ),
            MacroSpec(
                "\\TrialFiveSignalSharpe",
                ("trial5", "scenarios", "base", "reports", "valor_senal", "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\TrialFivePassiveSharpe",
                ("trial5", "scenarios", "base", "reports", "pasiva", "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\TrialFiveSessionsOos",
                ("trial5", "sessions_oos"),
                None,
                "int",
            ),
            MacroSpec(
                "\\TrialFourNoiseMean",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "mean"),
                3,
            ),
            MacroSpec(
                "\\TrialFourNoiseStd",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "std"),
                3,
            ),
            MacroSpec(
                "\\TrialFourNoiseMin",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "min"),
                3,
            ),
            MacroSpec(
                "\\TrialFourNoiseMedian",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "q50"),
                3,
            ),
            MacroSpec(
                "\\TrialFourNoiseMax",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "max"),
                3,
            ),
            MacroSpec(
                "\\TrialFourNoiseRank",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "rank_ascending"),
                None,
                "int",
            ),
            MacroSpec(
                "\\TrialFourNoisePercentile",
                ("noise_floor", "r6_distribution", "sharpe_annualized", "percentile_rank"),
                1,
            ),
            MacroSpec(
                "\\TrialFourNoiseSeeds",
                ("noise_floor", "n_seeds"),
                None,
                "int",
            ),
            MacroSpec(
                "\\TrialFourNoiseDsrMax",
                ("noise_floor", "r6_dsr_max"),
                3,
            ),
            MacroSpec(
                "\\AblationRZeroSharpe",
                ("ablation", "rows", 0, "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\AblationRZeroAuc",
                ("ablation", "rows", 0, "auc_oos"),
                3,
            ),
            MacroSpec(
                "\\AblationRFourSharpe",
                ("ablation", "rows", 4, "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\AblationRSixSharpe",
                ("ablation", "rows", 6, "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\AblationRSixAuc",
                ("ablation", "rows", 6, "auc_oos"),
                3,
            ),
            MacroSpec(
                "\\AblationLKalmanSharpe",
                ("ablation", "rows", 7, "sharpe_annualized"),
                3,
            ),
            MacroSpec(
                "\\AblationLKalmanAuc",
                ("ablation", "rows", 7, "auc_oos"),
                3,
            ),
            MacroSpec(
                "\\MutationsTotal",
                ("mutations", "summary", "totals", "total"),
                None,
                "int",
            ),
            MacroSpec(
                "\\MutationsKilled",
                ("mutations", "summary", "totals", "killed"),
                None,
                "int",
            ),
            MacroSpec(
                "\\MutationsSurvived",
                ("mutations", "summary", "totals", "survived"),
                None,
                "int",
            ),
            MacroSpec(
                "\\MutationsEquivalent",
                ("mutations", "summary", "totals", "equivalent"),
                None,
                "int",
            ),
            MacroSpec(
                "\\CarrySnapshotDate",
                ("cfd_carry", "snapshot_date"),
                None,
                "date",
            ),
            MacroSpec(
                "\\CarrySymbolCount",
                ("cfd_carry", "n_symbols"),
                None,
                "int",
            ),
            MacroSpec(
                "\\DsrThreshold",
                ("trial5", "dsr_threshold"),
                2,
            ),
            MacroSpec(
                "\\HoldoutStartDate",
                ("meta", "seal_holdout_date"),
                None,
                "date",
            ),
            MacroSpec(
                "\\HoldoutBoundaryMinutesOneHour",
                ("holdout_boundary", "xau", "1h", "default_slice", "minutes_after_seal"),
                None,
                "int",
            ),
            MacroSpec(
                "\\GapThresholdHoursIntraday",
                ("data_audit", "xau", "1h", "hole_threshold_hours"),
                None,
                "int",
            ),
            MacroSpec(
                "\\GapThresholdHoursDaily",
                ("data_audit", "xau", "1d", "hole_threshold_hours"),
                None,
                "int",
            ),
            MacroSpec(
                "\\TrialFourStrictSharpe",
                (
                    "holdout_boundary",
                    "trial4_strict_comparison",
                    "metrics",
                    "sharpe_annualized",
                    "strict",
                ),
                7,
                "float",
            ),
            MacroSpec(
                "\\TrialFourStrictDsr",
                (
                    "holdout_boundary",
                    "trial4_strict_comparison",
                    "metrics",
                    "dsr",
                    "strict",
                ),
                6,
                "float",
            ),
            MacroSpec(
                "\\TrialFourSharpeDelta",
                (
                    "holdout_boundary",
                    "trial4_strict_comparison",
                    "metrics",
                    "sharpe_annualized",
                    "delta",
                ),
                2,
                "sci",
            ),
        ]
    )
    return tuple(specs)


def escape_latex(text: object) -> str:
    """Escapa ``_``, ``%``, ``&`` y ``#`` para celdas LaTeX."""
    s = str(text)
    s = s.replace("\\", "\\textbackslash{}")
    s = s.replace("&", "\\&")
    s = s.replace("%", "\\%")
    s = s.replace("#", "\\#")
    s = s.replace("_", "\\_")
    return s


def fmt_num(
    value: Any,
    decimals: int = 3,
    *,
    suffix: str = "",
    latex_minus: bool = True,
) -> str:
    """Formatea flotantes con decimales fijos, ``$-$`` en negativos y ``--`` si falta."""
    if value is None:
        return "--"
    fval = float(value)
    if not math.isfinite(fval):
        return "--"
    rounded = round(fval, decimals)
    if rounded == 0.0:
        rounded = 0.0
    if rounded < 0.0 and latex_minus:
        return f"$-$ {abs(rounded):.{decimals}f}{suffix}".replace("$-$ ", "$-$")
    return f"{rounded:.{decimals}f}{suffix}"


def fmt_int(value: Any) -> str:
    """Formatea enteros sin decimales o ``--`` si es nulo."""
    if value is None:
        return "--"
    return f"{int(value)}"


def fmt_pval(value: Any) -> str:
    """Formatea p-valores con 4 decimales o notación científica limpia si `< 1e-3`."""
    if value is None:
        return "--"
    fval = float(value)
    if not math.isfinite(fval):
        return "--"
    if fval < 1e-3 and fval > 0.0:
        sci = f"{fval:.2e}"
        return sci.replace("e-", "e$-$").replace("e+", "e+")
    return f"{fval:.4f}"


def _wrap_tabular(
    col_spec: str,
    header_rows: Sequence[str],
    body_rows: Sequence[str],
    comments: Sequence[str],
) -> str:
    if "|" in col_spec:
        raise ValueError("Prohibido usar líneas verticales `|` en tablas booktabs")
    lines = [f"% {c}" for c in comments]
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    lines.extend(header_rows)
    lines.append("\\midrule")
    lines.extend(body_rows)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def _row_line(cells: Sequence[str]) -> str:
    return " & ".join(cells) + " \\\\"


def _sentence_case_first(text: str) -> str:
    return text[:1].upper() + text[1:] if text else ""


def render_t01(summary: Mapping[str, Any]) -> str:
    """T1: salvaguarda, amenaza representativa del primer mutante y conteo detectados/equiv."""
    by_sg = summary["mutations"]["summary"]["by_safeguard"]
    totals = summary["mutations"]["summary"]["totals"]
    body: list[str] = []
    for sg in sorted(by_sg):
        entry = by_sg[sg]
        threats = entry["threats"]
        if not threats:
            raise ValueError(f"La salvaguarda `{sg}` no tiene amenazas catalogadas")
        rep_threat = _sentence_case_first(str(threats[0]))
        detected = f"{fmt_int(entry['killed'])}/{fmt_int(entry['non_equivalent_total'])}"
        body.append(
            _row_line(
                [
                    escape_latex(safeguard_label(sg)),
                    escape_latex(rep_threat),
                    detected,
                    fmt_int(entry["equivalent"]),
                ]
            )
        )
    body.append("\\midrule")
    body.append(
        _row_line(
            [
                "Total",
                "All catalogued leakage/cost threats",
                f"{fmt_int(totals['killed'])}/{fmt_int(totals['non_equivalent_total'])}",
                fmt_int(totals["equivalent"]),
            ]
        )
    )
    return _wrap_tabular(
        "llrr",
        [_row_line(["Safeguard", "Representative threat", "Detected", "Equiv."])],
        body,
        [
            "source: mutations.summary.by_safeguard."
            "{threats[0], killed, non_equivalent_total, equivalent}",
            "source_totals: mutations.summary.totals.{killed, non_equivalent_total, equivalent}",
        ],
    )


def render_t02(summary: Mapping[str, Any]) -> str:
    """T2: fuentes de datos XAU (tras research_slice) y ETFs en 5 columnas."""
    xau = summary["data_audit"]["xau"]
    etf = summary["data_audit"]["etf_summary"]
    body: list[str] = []
    for tf in ("15m", "1h", "1d"):
        item = xau[tf]
        longest_days = fmt_num(item["longest_hole"]["duration_days"], 1)
        body.append(
            _row_line(
                [
                    escape_latex(f"XAU/USD ({tf})"),
                    f"{item['start_date']} -- {item['end_date']}",
                    fmt_int(item["n_bars_valid"]),
                    fmt_int(item["n_holes"]),
                    longest_days,
                ]
            )
        )
    body.append(
        _row_line(
            [
                escape_latex(f"US ETFs ({etf['n_etfs']})"),
                f"{etf['window_start_2014']} -- {etf['window_end_etf']}",
                fmt_int(etf["min_sessions_2014"]),
                "--",
                "--",
            ]
        )
    )
    return _wrap_tabular(
        "llrrr",
        [
            _row_line(
                [
                    "Series",
                    "Research window",
                    "Bars",
                    "Gaps",
                    "Longest gap (days)",
                ]
            )
        ],
        body,
        [
            "source_xau: data_audit.xau.{15m,1h,1d}."
            "{start_date,end_date,n_bars_valid,n_holes,longest_hole.duration_days}",
            "source_etf: data_audit.etf_summary."
            "{n_etfs,window_start_2014,window_end_etf,min_sessions_2014}",
        ],
    )


def _fmt_med_range(med: Any, mn: Any, mx: Any, decimals: int, suffix: str = "") -> str:
    return (
        f"{fmt_num(med, decimals, suffix=suffix)} "
        f"[{fmt_num(mn, decimals, suffix=suffix)}, {fmt_num(mx, decimals, suffix=suffix)}]"
    )


def _build_cfd_body(
    summary: Mapping[str, Any],
    row_cells_fn: Any,
) -> list[str]:
    carry = summary["cfd_carry"]
    body = [_row_line(row_cells_fn(row)) for row in carry["by_class"]]
    tot_row = {"class_en": "All", **carry["totals"]}
    body.append("\\midrule")
    body.append(_row_line(row_cells_fn(tot_row)))
    return body


def render_t03a(summary: Mapping[str, Any]) -> str:
    """T3a: spreads de CFDs por clase y total sin fecha de captura."""
    body = _build_cfd_body(
        summary,
        lambda row: [
            escape_latex(row["class_en"]),
            fmt_int(row["n_symbols"]),
            _fmt_med_range(
                row["spread_bps_median"], row["spread_bps_min"], row["spread_bps_max"], 1
            ),
        ],
    )
    return _wrap_tabular(
        "lrr",
        [_row_line(["Asset class", "N", "Spread (bps), median [min, max]"])],
        body,
        [
            "source: cfd_carry.by_class.{class_en,n_symbols,spread_bps_*}",
            "source_totals: cfd_carry.totals.{n_symbols,spread_bps_*}",
        ],
    )


def render_t03b(summary: Mapping[str, Any]) -> str:
    """T3b: swaps anualizados largo y corto de CFDs por clase con cabecera agrupada."""
    body = _build_cfd_body(
        summary,
        lambda row: [
            escape_latex(row["class_en"]),
            _fmt_med_range(
                row["swap_long_pct_median"],
                row["swap_long_pct_min"],
                row["swap_long_pct_max"],
                2,
                suffix="\\%",
            ),
            _fmt_med_range(
                row["swap_short_pct_median"],
                row["swap_short_pct_min"],
                row["swap_short_pct_max"],
                2,
                suffix="\\%",
            ),
        ],
    )
    return _wrap_tabular(
        "lrr",
        [
            _row_line(["", "\\multicolumn{2}{c}{Swap (\\%/yr), median [min, max]}"]),
            "\\cmidrule(lr){2-3}",
            _row_line(["Asset class", "Long", "Short"]),
        ],
        body,
        [
            "source: cfd_carry.by_class.{class_en,swap_long_pct_*,swap_short_pct_*}",
            "source_totals: cfd_carry.totals.{swap_long_pct_*,swap_short_pct_*}",
        ],
    )


def render_t04a(summary: Mapping[str, Any]) -> str:
    """T4a: métricas registradas de los ensayos pre-registrados 1–5."""
    body: list[str] = []
    for item in summary["trials"]["items"]:
        lm = item["log_metrics"]
        body.append(
            _row_line(
                [
                    fmt_int(item["n_trials"]),
                    escape_latex(item["timeframe"]),
                    fmt_int(lm["n_events"]),
                    fmt_int(lm["n_trades"]),
                    fmt_num(lm["sharpe_annualized"], 3),
                    fmt_num(lm["sortino_annualized"], 3),
                    fmt_num(lm["profit_factor"], 3),
                    fmt_num(lm["max_drawdown_pct"], 2, suffix="\\%"),
                    fmt_num(lm["psr"], 3),
                    fmt_num(lm["dsr"], 3),
                ]
            )
        )
    return _wrap_tabular(
        "rlrrrrrrrr",
        [
            _row_line(
                [
                    "Trial",
                    "TF",
                    "Events",
                    "Trades",
                    "Sharpe",
                    "Sortino",
                    "PF",
                    "MaxDD",
                    "PSR",
                    "DSR",
                ]
            )
        ],
        body,
        [
            "source_log: trials.items[*].log_metrics."
            "{n_events,n_trades,sharpe_annualized,sortino_annualized,"
            "profit_factor,max_drawdown_pct,psr,dsr}",
        ],
    )


def render_t04b(summary: Mapping[str, Any]) -> str:
    """T4b: métricas recalculadas por re-ejecución y línea base de los ensayos 1–5."""
    body: list[str] = []
    for item in summary["trials"]["items"]:
        rm = item["recomputed_metrics"]
        bl = item["baseline"]
        body.append(
            _row_line(
                [
                    fmt_int(item["n_trials"]),
                    fmt_num(rm["auc_oos"], 3),
                    fmt_num(rm["cagr_pct"], 2, suffix="\\%"),
                    fmt_num(rm["calmar"], 3),
                    fmt_num(rm["cost_execution_mean_bps"], 2),
                    fmt_num(rm["gross_ret_mean_bps"], 2),
                    fmt_num(bl["sharpe_annualized"], 3),
                    fmt_num(bl["max_drawdown_pct"], 2, suffix="\\%"),
                ]
            )
        )
    return _wrap_tabular(
        "rrrrrrrr",
        [
            _row_line(
                [
                    "Trial",
                    "AUC",
                    "CAGR",
                    "Calmar",
                    "Exec. cost (bps)",
                    "Gross/trade (bps)",
                    "Base Sharpe",
                    "Base MaxDD",
                ]
            )
        ],
        body,
        [
            "source_recomputed: trials.items[*].recomputed_metrics."
            "{auc_oos,cagr_pct,calmar,cost_execution_mean_bps,gross_ret_mean_bps}",
            "source_baseline: trials.items[*].baseline.{sharpe_annualized,max_drawdown_pct}",
        ],
    )


_CRITERIA_THRESHOLD_FMT: dict[str, tuple[str, int, str]] = {
    "dsr": ("> ", 2, ""),
    "maxdd_vs_signal": ("$\\le$ ", 2, "\\%"),
    "calmar_vs_signal": ("$\\ge$ ", 3, ""),
    "cagr_vs_signal": ("$\\ge$ ", 2, "\\% (> 0)"),
    "positive_years": ("$\\ge$ ", 0, "\\%"),
    "sensitivity": ("< ", 0, "\\%"),
}


def _render_t05_portfolio_table(
    summary: Mapping[str, Any],
    metric_headers: Sequence[str],
    extract_cells_fn: Any,
) -> str:
    scenarios = summary["trial5"]["scenarios"]
    body: list[str] = []
    for sc_key, sc_label in (("base", "Base"), ("conservador", "Conservative")):
        reports = scenarios[sc_key]["reports"]
        for r_key, r_label in (
            ("estrategia", "TSMOM Strategy"),
            ("valor_senal", "Always-Long Baseline"),
            ("pasiva", "Passive Equal-Exposure"),
        ):
            rep = reports[r_key]
            sc_cell = sc_label if r_key == "estrategia" else ""
            body.append(_row_line([sc_cell, r_label, *extract_cells_fn(rep)]))
    return _wrap_tabular(
        "llrrrr",
        [_row_line(["Scenario", "Portfolio", *metric_headers])],
        body,
        ["source_reports: trial5.scenarios.{base,conservador}.reports.*"],
    )


def render_t05a(summary: Mapping[str, Any]) -> str:
    """T5a: métricas de rendimiento del ensayo 5 (base y conservador)."""
    return _render_t05_portfolio_table(
        summary,
        ["Sharpe", "Sortino", "CAGR", "Total return"],
        lambda rep: [
            fmt_num(rep["sharpe_annualized"], 3),
            fmt_num(rep["sortino_annualized"], 3),
            fmt_num(rep["cagr_pct"], 2, suffix="\\%"),
            fmt_num(rep["total_return_pct"], 2, suffix="\\%"),
        ],
    )


def render_t05b(summary: Mapping[str, Any]) -> str:
    """T5b: métricas de riesgo y significación del ensayo 5 (base y conservador)."""
    return _render_t05_portfolio_table(
        summary,
        ["MaxDD", "Calmar", "PSR", "DSR"],
        lambda rep: [
            fmt_num(rep["max_drawdown_pct"], 2, suffix="\\%"),
            fmt_num(rep["calmar"], 3),
            fmt_num(rep["psr"], 3),
            fmt_num(rep["dsr"], 3),
        ],
    )


def _format_criteria_threshold(check: Mapping[str, Any]) -> str:
    cid = str(check["id"])
    t_num = check.get("threshold_num")
    if cid in _CRITERIA_THRESHOLD_FMT and t_num is not None:
        prefix, dec, suffix = _CRITERIA_THRESHOLD_FMT[cid]
        return f"{prefix}{fmt_num(t_num, dec, suffix=suffix)}"
    return (
        escape_latex(check["threshold_en"])
        .replace("<=", "$\\le$")
        .replace(">=", "$\\ge$")
    )


def _render_t05_criteria(summary: Mapping[str, Any], scenario_key: str) -> str:
    checks = summary["trial5"]["scenarios"][scenario_key]["checks"]
    pct_ids = ("maxdd_vs_signal", "cagr_vs_signal", "positive_years", "sensitivity")
    body: list[str] = []
    for ck in checks:
        cid = str(ck["id"])
        is_pct = cid in pct_ids
        dec = 2 if cid in ("maxdd_vs_signal", "cagr_vs_signal") else (1 if is_pct else 3)
        suf = "\\%" if is_pct else ""
        body.append(
            _row_line(
                [
                    escape_latex(ck["label_en"]),
                    _format_criteria_threshold(ck),
                    fmt_num(ck["value_num"], dec, suffix=suf),
                    "Pass" if ck["passed"] else "Fail",
                ]
            )
        )
    src_comment = (
        f"source_checks: trial5.scenarios.{scenario_key}.checks[*]."
        "{threshold_num,value_num,passed}"
    )
    return _wrap_tabular(
        "llrl",
        [_row_line(["Criterion", "Threshold", "Value", "Result"])],
        body,
        [src_comment],
    )


def render_t05c(summary: Mapping[str, Any]) -> str:
    """T5c: criterios de aceptación del ensayo 5 en el escenario base."""
    return _render_t05_criteria(summary, "base")


def render_t05d(summary: Mapping[str, Any]) -> str:
    """T5d: criterios de aceptación del ensayo 5 en el escenario conservador."""
    return _render_t05_criteria(summary, "conservador")


def render_t06(summary: Mapping[str, Any]) -> str:
    """T6: sensibilidad +-20% del ensayo 5 (sin columna vacía Cons. Drop)."""
    base_sens = summary["trial5"]["scenarios"]["base"]["sensitivity"]
    cons_sens = summary["trial5"]["scenarios"]["conservador"]["sensitivity"]
    body: list[str] = []
    for b_row, c_row in zip(base_sens, cons_sens, strict=True):
        label_clean = (
            str(b_row["label"])
            .replace("σ*", "Target vol.")
            .replace("cada ", "Every ")
            .replace(" sesiones", " sess.")
        )
        body.append(
            _row_line(
                [
                    escape_latex(label_clean),
                    fmt_num(b_row["canonical_sharpe"], 3),
                    fmt_num(b_row["perturbed_sharpe"], 3),
                    fmt_num(b_row["drop_pct"], 1, suffix="\\%"),
                    fmt_num(c_row["canonical_sharpe"], 3),
                    fmt_num(c_row["perturbed_sharpe"], 3),
                ]
            )
        )
    return _wrap_tabular(
        "lrrrrr",
        [
            _row_line(
                [
                    "Perturbation",
                    "Base Canon.",
                    "Base Pert.",
                    "Base Drop",
                    "Cons. Canon.",
                    "Cons. Pert.",
                ]
            )
        ],
        body,
        [
            "source: trial5.scenarios.{base,conservador}.sensitivity[*]."
            "{canonical,perturbed},base.drop_pct",
        ],
    )


def render_t07(summary: Mapping[str, Any]) -> str:
    """T7: diagnóstico 2013-2018 (Panel A: VR Lo-MacKinlay; Panel B: AUC por feature con IC 95%)."""
    diag = summary["diagnostic"]
    body: list[str] = [
        "\\multicolumn{4}{l}{\\textbf{Panel A: Lo--MacKinlay Variance Ratio Test}} \\\\",
        "\\midrule",
        _row_line(["Horizon (h)", "VR(k)", "z-stat", "Notes"]),
        "\\midrule",
    ]
    for row in diag["vr"]:
        body.append(
            _row_line(
                [
                    fmt_int(row["k"]),
                    fmt_num(row["vr"], 3),
                    fmt_num(row["z"], 2),
                    "Random walk consistent",
                ]
            )
        )
    panel_b = f"Panel B: Single-Feature AUC with {int(diag['ci_level'])}\\% Bootstrap CI"
    body.extend(
        [
            "\\midrule",
            f"\\multicolumn{{4}}{{l}}{{\\textbf{{{panel_b}}}}} \\\\",
            "\\midrule",
            _row_line(["Feature", "AUC", "CI Low", "CI High"]),
            "\\midrule",
        ]
    )
    for f_row in diag["feature_aucs"]:
        body.append(
            _row_line(
                [
                    escape_latex(feature_label(f_row["feature"])),
                    fmt_num(f_row["auc"], 3),
                    fmt_num(f_row["ci_low"], 3),
                    fmt_num(f_row["ci_high"], 3),
                ]
            )
        )
    return _wrap_tabular(
        "lrrl",
        [_row_line(["Item", "Estimate", "Stat / Low", "Info / High"])],
        body,
        [
            "source_vr: diagnostic.vr[*].{k,vr,z}",
            "source_auc: diagnostic.feature_aucs[*].{feature,auc,ci_low,ci_high}",
        ],
    )


def _lever_summary_str(levers: Mapping[str, str]) -> str:
    leaky = [k for k in ("K", "CV", "HF", "HI", "C", "S") if levers.get(k) == "leaky"]
    return "All safe" if not leaky else ", ".join(leaky)


def render_t08(summary: Mapping[str, Any]) -> str:
    """T8: ablación de sesgos en ensayo 4, camino acumulado R0-R6."""
    by_id = {r["id"]: r for r in summary["ablation"]["rows"]}
    body: list[str] = []
    for rid in summary["ablation"]["path_ids"]:
        row = by_id[rid]
        body.append(
            _row_line(
                [
                    escape_latex(rid),
                    escape_latex(_lever_summary_str(row["levers"])),
                    fmt_int(row["n_trades"]),
                    fmt_num(row["sharpe_annualized"], 3),
                    fmt_num(row["profit_factor"], 3),
                    fmt_num(row["max_drawdown_pct"], 2, suffix="\\%"),
                    fmt_num(row["auc_oos"], 3),
                    fmt_num(row["psr_apparent"], 3),
                    fmt_num(row["dsr_real"], 3),
                ]
            )
        )
    return _wrap_tabular(
        "llrrrrrrr",
        [
            _row_line(
                ["Row", "Leaky Levers", "Trades", "Sharpe", "PF", "MaxDD", "AUC", "PSR", "DSR"]
            )
        ],
        body,
        [
            "source: ablation.rows[R0..R6].{n_trades,sharpe,pf,max_drawdown_pct,auc_oos,psr,dsr}",
        ],
    )


def render_t09(summary: Mapping[str, Any]) -> str:
    """T9: ablación leave-one-out frente a R6 (base segura)."""
    by_id = {r["id"]: r for r in summary["ablation"]["rows"]}
    body: list[str] = []
    for rid in summary["ablation"]["loo_ids"]:
        row = by_id[rid]
        body.append(
            _row_line(
                [
                    escape_latex(rid),
                    escape_latex(_lever_summary_str(row["levers"])),
                    fmt_int(row["n_trades"]),
                    fmt_num(row["sharpe_annualized"], 3),
                    fmt_num(row["delta_sharpe_vs_r6"], 3),
                    fmt_num(row["auc_oos"], 3),
                    fmt_num(row["delta_auc_vs_r6"], 3),
                    fmt_num(row["psr_apparent"], 3),
                    fmt_num(row["dsr_real"], 3),
                ]
            )
        )
    return _wrap_tabular(
        "llrrrrrrr",
        [
            _row_line(
                [
                    "Row",
                    "Relaxed Lever",
                    "Trades",
                    "Sharpe",
                    "$\\Delta$ Sharpe",
                    "AUC",
                    "$\\Delta$ AUC",
                    "PSR",
                    "DSR",
                ]
            )
        ],
        body,
        [
            "source: ablation.rows[R6,L-K..L-C].{sharpe,delta_sharpe_vs_r6,auc,delta_auc_vs_r6}",
        ],
    )


def _format_noise_signs(entry: Mapping[str, Any], row_id: str) -> str:
    if row_id in ("R5", "R6") or entry["n_pos"] is None or entry["n_neg"] is None:
        return "--"
    return f"{fmt_int(entry['n_pos'])}/{fmt_int(entry['n_neg'])}"


def _format_noise_distinguishable(entry: Mapping[str, Any]) -> str:
    if entry["distinguishable"] is None:
        return "--"
    return "Yes" if entry["distinguishable"] else "No"


def render_t10(summary: Mapping[str, Any]) -> str:
    """T10: referencia de ruido en 20 semillas (7 columnas, cabecera agrupada booktabs)."""
    nf = summary["noise_floor"]
    nf_sum = nf["summary"]
    r6_sr = nf["r6_distribution"]["sharpe_annualized"]
    row_order = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "L-K", "L-CV", "L-HF", "L-HI", "L-C")
    body: list[str] = []
    for rid in row_order:
        sr = nf_sum[rid]["sharpe_annualized"]
        auc = nf_sum[rid]["auc_oos"]
        sr_ms = f"{fmt_num(sr['metric']['mean'], 3)} $\\pm$ {fmt_num(sr['metric']['std'], 3)}"
        auc_ms = f"{fmt_num(auc['metric']['mean'], 4)} $\\pm$ {fmt_num(auc['metric']['std'], 4)}"
        body.append(
            _row_line(
                [
                    escape_latex(rid),
                    sr_ms,
                    _format_noise_signs(sr, rid),
                    _format_noise_distinguishable(sr),
                    auc_ms,
                    _format_noise_signs(auc, rid),
                    _format_noise_distinguishable(auc),
                ]
            )
        )
    body.append("\\midrule")
    body.append(
        _row_line(
            [
                "R6 audited (trial 4)",
                f"Reg: {fmt_num(r6_sr['registered_value'], 3)}",
                f"Rank {fmt_int(r6_sr['rank_ascending'])}/{fmt_int(r6_sr['n_seeds'])}",
                "--",
                "--",
                "--",
                "--",
            ]
        )
    )
    return _wrap_tabular(
        "lclclcl",
        [
            _row_line(["", "\\multicolumn{3}{c}{Sharpe}", "\\multicolumn{3}{c}{AUC}"]),
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            _row_line(
                ["Row", "Mean $\\pm$ SD", "Signs", "Dist.", "Mean $\\pm$ SD", "Signs", "Dist."]
            ),
        ],
        body,
        [
            "source_summary: noise_floor.summary[*].{sharpe_annualized,auc_oos}."
            "{metric,n_pos,n_neg,distinguishable}",
            "source_r6: noise_floor.r6_distribution.sharpe_annualized."
            "{registered_value,rank_ascending,n_seeds}",
        ],
    )


def render_all_tables(summary: Mapping[str, Any]) -> dict[str, str]:
    """Genera las 15 tablas ``.tex`` exclusivamente a partir de ``metrics_summary.json``."""
    renderers = {
        "t01_safeguards_mutations.tex": render_t01,
        "t02_data_sources.tex": render_t02,
        "t03a_cfd_spreads.tex": render_t03a,
        "t03b_cfd_swaps.tex": render_t03b,
        "t04a_trials_registry.tex": render_t04a,
        "t04b_trials_recomputed.tex": render_t04b,
        "t05a_trial5_returns.tex": render_t05a,
        "t05b_trial5_risk.tex": render_t05b,
        "t05c_trial5_criteria_base.tex": render_t05c,
        "t05d_trial5_criteria_conservative.tex": render_t05d,
        "t06_trial5_sensitivity.tex": render_t06,
        "t07_diagnostic.tex": render_t07,
        "t08_ablation_path.tex": render_t08,
        "t09_ablation_loo.tex": render_t09,
        "t10_noise_floor.tex": render_t10,
    }
    return {filename: fn(summary) for filename, fn in renderers.items()}


def _resolve_json_path(root: Mapping[str, Any], path: Sequence[str | int]) -> Any:
    cur: Any = root
    for part in path:
        if isinstance(part, int):
            cur = cur[part]
        else:
            cur = cur[part]
    return cur


def _format_macro_value(raw: Any, spec: MacroSpec) -> str:
    if raw is None:
        raise ValueError(f"La macro {spec.name} tiene valor nulo en {spec.path}")
    if spec.kind == "date":
        return str(raw)
    if spec.kind == "int":
        ival = round(float(raw)) if isinstance(raw, float) else int(raw)
        if ival < 0:
            return f"$-${abs(ival)}"
        return str(ival)
    fval = float(raw)
    if not math.isfinite(fval):
        raise ValueError(f"La macro {spec.name} tiene valor no finito ({fval!r}) en {spec.path}")
    decimals = 3 if spec.decimals is None else spec.decimals
    if spec.kind == "sci":
        if fval == 0.0:
            return f"${0.0:.{decimals}f} \\times 10^{{0}}$"
        mant_str, _, exp_str = f"{abs(fval):.{decimals}e}".partition("e")
        exp_int = int(exp_str)
        sign = "-" if fval < 0.0 else ""
        return f"${sign}{mant_str} \\times 10^{{{exp_int}}}$"
    rounded = round(fval, decimals)
    if rounded == 0.0:
        rounded = 0.0
    if rounded < 0.0:
        return f"$-${abs(rounded):.{decimals}f}"
    return f"{rounded:.{decimals}f}"


def _visible_cell_length(cell: str) -> int:
    s = cell.strip()
    replacements = (
        ("$-$", "-"),
        (r"$\pm$", "±"),
        (r"\%", "%"),
        (r"\_", "_"),
        (r"\&", "&"),
        (r"\#", "#"),
        (r"$\Delta$", "Δ"),
        (r"$\le$", "≤"),
        (r"$\ge$", "≥"),
        ("--", "–"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    return len(s)


def estimate_table_width(tex: str) -> int:
    """Estima el ancho según §2: suma de máximos visibles por columna + 2 por columna."""
    rows: list[list[int]] = []
    for raw_line in tex.splitlines():
        st = raw_line.strip()
        if (
            not st
            or st.startswith("%")
            or st.startswith("\\begin")
            or st.startswith("\\end")
            or st in ("\\toprule", "\\midrule", "\\bottomrule")
            or st.startswith("\\cmidrule")
            or "\\multicolumn" in st
        ):
            continue
        if st.endswith("\\\\"):
            st = st[:-2].strip()
        rows.append([_visible_cell_length(cell) for cell in re.split(r"(?<!\\)&", st)])
    if not rows:
        return 0
    ncols = len(rows[0])
    return sum(max(r[col] for r in rows) for col in range(ncols)) + 2 * ncols


def render_macros(summary: Mapping[str, Any]) -> str:
    """Genera `macros.tex` validando nombres `^\\[A-Za-z]+$` y unicidad."""
    xau_audit = summary.get("data_audit", {}).get("xau", {})
    if "15m" in xau_audit and "1h" in xau_audit:
        t15 = float(xau_audit["15m"]["hole_threshold_hours"])
        t1h = float(xau_audit["1h"]["hole_threshold_hours"])
        if t15 != t1h:
            raise ValueError(
                f"Los umbrales de hueco 15m ({t15}h) y 1h ({t1h}h) difieren; "
                "no pueden compartir una sola macro."
            )
    specs = build_macro_specs()
    seen_names: set[str] = set()
    header = [
        "% Auto-generated from paper/metrics_summary.json. Do not edit by hand.",
        "% Naming rule: English PascalCase letters only (digits spelled as words).",
    ]
    body: list[str] = []
    for spec in specs:
        if not MACRO_NAME_REGEX.fullmatch(spec.name):
            raise ValueError(f"Nombre de macro inválido (debe cumplir ^[A-Za-z]+$): {spec.name}")
        if spec.name in seen_names:
            raise ValueError(f"Nombre de macro duplicado: {spec.name}")
        seen_names.add(spec.name)
        raw_val = _resolve_json_path(summary, spec.path)
        formatted = _format_macro_value(raw_val, spec)
        body.append(f"\\newcommand{{{spec.name}}}{{{formatted}}}")
    return "\n".join([*header, *body]) + "\n"


def load_json_mapping(path: Path) -> dict[str, Any]:
    """Lee un artefacto JSON del artículo validando existencia y tipo raíz dict."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Falta archivo JSON: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Se esperaba un objeto JSON en {src}, se obtuvo {type(payload).__name__}")
    return payload


def load_metrics_summary(summary_path: Path) -> dict[str, Any]:
    """Carga y valida mínimamente `paper/metrics_summary.json` para tablas y figuras."""
    return load_json_mapping(summary_path)
