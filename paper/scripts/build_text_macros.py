"""Macros de texto del manuscrito (`paper/tables/macros_text.tex`).

Complementan `tables/macros.tex` (generadas por el Bloque 2) con las cifras que cita la
prosa de `main.tex`. Cada macro sale de `paper/metrics_summary.json`, de la configuración
registrada en `experiments/log.csv` o de una constante del código del estudio; ninguna se
escribe a mano. La tabla `SPEC` documenta el origen de cada una.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_text_macros.py [--verificar]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from gold_quant_bot.paper.noise_floor import BONFERRONI_TESTS, MIN_DISTINGUISHABLE_SIGNS

SUMMARY = Path("paper/metrics_summary.json")
LOG = Path("experiments/log.csv")
OUT = Path("paper/tables/macros_text.tex")


def num(value: float, decimals: int) -> str:
    """Decimales fijos y signo menos tipográfico."""
    rounded = round(float(value), decimals)
    if rounded == 0:
        rounded = 0.0
    text = f"{abs(rounded):.{decimals}f}"
    return f"$-${text}" if rounded < 0 else text


def integer(value: float) -> str:
    return str(round(float(value)))


def _config(log: pd.DataFrame, trial: int) -> dict[str, Any]:
    row = log.loc[log["n_trials"] == trial]
    if len(row) != 1:
        raise ValueError(f"El registro no tiene exactamente un ensayo {trial}")
    return dict(json.loads(str(row.iloc[0]["config"])))


def _item(ms: Mapping[str, Any], trial: int) -> Mapping[str, Any]:
    return next(t for t in ms["trials"]["items"] if t["n_trials"] == trial)


def _class(ms: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(c for c in ms["cfd_carry"]["by_class"] if c["class_en"] == name)


def _row(ms: Mapping[str, Any], row_id: str) -> Mapping[str, Any]:
    return next(r for r in ms["ablation"]["rows"] if r["id"] == row_id)


def _sens(ms: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(ms["trial5"]["scenarios"]["base"]["sensitivity"])


def _rep(ms: Mapping[str, Any], scenario: str, portfolio: str) -> Mapping[str, Any]:
    return ms["trial5"]["scenarios"][scenario]["reports"][portfolio]


def _years(ms: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(ms["trial5"]["scenarios"]["base"]["years"])


def _distinguishable(ms: Mapping[str, Any], metric: str) -> int:
    rows = ms["noise_floor"]["summary"].values()
    return sum(1 for r in rows if r[metric]["distinguishable"] is True)


Getter = Callable[[Mapping[str, Any], pd.DataFrame], str]

# nombre -> (origen documentado, función)
SPEC: dict[str, tuple[str, Getter]] = {
    # --- Protocolo y configuración registrada (log.csv, ensayo 4 salvo indicación) ---
    "CostSpreadUsd": (
        "log 4 config.costs.spread",
        lambda m, g: num(_config(g, 4)["costs"]["spread"], 2),
    ),
    "CostSlippageUsd": (
        "log 4 config.costs.slippage",
        lambda m, g: num(_config(g, 4)["costs"]["slippage"], 2),
    ),
    "CostRolloverMult": (
        "log 4 config.costs.rollover_spread_mult",
        lambda m, g: integer(_config(g, 4)["costs"]["rollover_spread_mult"]),
    ),
    "WfSplits": ("log 4 config.n_splits", lambda m, g: integer(_config(g, 4)["n_splits"])),
    "WfMinTrainPct": (
        "log 4 config.min_train_frac x100",
        lambda m, g: integer(100 * _config(g, 4)["min_train_frac"]),
    ),
    "MetaThreshold": (
        "log 4 config.meta.threshold",
        lambda m, g: num(_config(g, 4)["meta"]["threshold"], 2),
    ),
    "CusumMult": ("log 4 config.cusum_mult", lambda m, g: integer(_config(g, 4)["cusum_mult"])),
    "VolWindow": ("log 4 config.vol_window", lambda m, g: integer(_config(g, 4)["vol_window"])),
    "TrialOneTp": (
        "log 1 config.barrier.take_profit_atr",
        lambda m, g: integer(_config(g, 1)["barrier"]["take_profit_atr"]),
    ),
    "TrialOneSl": (
        "log 1 config.barrier.stop_loss_atr",
        lambda m, g: integer(_config(g, 1)["barrier"]["stop_loss_atr"]),
    ),
    "TrialOneHolding": (
        "log 1 config.barrier.max_holding",
        lambda m, g: integer(_config(g, 1)["barrier"]["max_holding"]),
    ),
    "TrialTwoTp": (
        "log 2 config.barrier.take_profit_atr",
        lambda m, g: integer(_config(g, 2)["barrier"]["take_profit_atr"]),
    ),
    "TrialTwoSl": (
        "log 2 config.barrier.stop_loss_atr",
        lambda m, g: integer(_config(g, 2)["barrier"]["stop_loss_atr"]),
    ),
    "TrialTwoHolding": (
        "log 2 config.barrier.max_holding",
        lambda m, g: integer(_config(g, 2)["barrier"]["max_holding"]),
    ),
    "TrialThreeHurstMin": (
        "log 3 config.hurst_min",
        lambda m, g: num(_config(g, 3)["hurst_min"], 2),
    ),
    "TrialThreeHurstWindow": (
        "log 3 config.hurst_window",
        lambda m, g: integer(_config(g, 3)["hurst_window"]),
    ),
    "TrialFourOosStart": ("trials[4].oos_start", lambda m, g: str(_item(m, 4)["oos_start"])[:10]),
    "TrialOneOosStart": ("trials[1].oos_start", lambda m, g: str(_item(m, 1)["oos_start"])[:10]),
    "TrialFiveTradeBps": (
        "log 5 config.scenarios.base.trade_bps",
        lambda m, g: integer(_config(g, 5)["scenarios"]["base"]["trade_bps"]),
    ),
    "TrialFiveConsTradeBps": (
        "log 5 config.scenarios.conservador.trade_bps",
        lambda m, g: integer(_config(g, 5)["scenarios"]["conservador"]["trade_bps"]),
    ),
    "TrialFiveBorrowPct": (
        "log 5 config.scenarios.base.borrow_annual x100",
        lambda m, g: num(100 * _config(g, 5)["scenarios"]["base"]["borrow_annual"], 1),
    ),
    "TrialFiveConsBorrowPct": (
        "log 5 config.scenarios.conservador.borrow_annual x100",
        lambda m, g: num(100 * _config(g, 5)["scenarios"]["conservador"]["borrow_annual"], 1),
    ),
    "TrialFiveWithholdingPct": (
        "log 5 config: (1 - long_distribution_factor) x100",
        lambda m, g: integer(
            100 * (1 - _config(g, 5)["scenarios"]["base"]["long_distribution_factor"])
        ),
    ),
    "TrialFiveLookback": (
        "log 5 config.spec.lookback",
        lambda m, g: integer(_config(g, 5)["spec"]["lookback"]),
    ),
    "TrialFiveVolCom": (
        "log 5 config.spec.vol_com",
        lambda m, g: integer(_config(g, 5)["spec"]["vol_com"]),
    ),
    "TrialFiveTargetVolPct": (
        "log 5 config.spec.target_vol x100",
        lambda m, g: integer(100 * _config(g, 5)["spec"]["target_vol"]),
    ),
    "NoiseSignThreshold": (
        "noise_floor.MIN_DISTINGUISHABLE_SIGNS",
        lambda m, g: str(MIN_DISTINGUISHABLE_SIGNS),
    ),
    "NoiseBonferroniTests": ("noise_floor.BONFERRONI_TESTS", lambda m, g: str(BONFERRONI_TESTS)),
    # --- Datos (data_audit, research_slice) ---
    "ServerRuleSwitchDate": (
        "data_audit.mt5_epochs.server_rule_switch_date",
        lambda m, g: str(m["data_audit"]["mt5_epochs"]["server_rule_switch_date"]),
    ),
    "LegacyOffsetHours": (
        "data_audit.mt5_epochs.legacy_utc_offset_hours",
        lambda m, g: integer(m["data_audit"]["mt5_epochs"]["legacy_utc_offset_hours"]),
    ),
    "ModernOffsetHours": (
        "data_audit.mt5_epochs.modern_ny_offset_hours",
        lambda m, g: integer(m["data_audit"]["mt5_epochs"]["modern_ny_offset_hours"]),
    ),
    "GapDays": (
        "data_audit.xau.1h.longest_hole.duration_days",
        lambda m, g: integer(m["data_audit"]["xau"]["1h"]["longest_hole"]["duration_days"]),
    ),
    "GapStart": (
        "data_audit.xau.1h.longest_hole.start_date",
        lambda m, g: str(m["data_audit"]["xau"]["1h"]["longest_hole"]["start_date"]),
    ),
    "GapEnd": (
        "data_audit.xau.1h.longest_hole.end_date",
        lambda m, g: str(m["data_audit"]["xau"]["1h"]["longest_hole"]["end_date"]),
    ),
    "HourlyStart": (
        "data_audit.xau.1h.start_date",
        lambda m, g: str(m["data_audit"]["xau"]["1h"]["start_date"]),
    ),
    "FifteenStart": (
        "data_audit.xau.15m.start_date",
        lambda m, g: str(m["data_audit"]["xau"]["15m"]["start_date"]),
    ),
    "HourlyBars": (
        "data_audit.xau.1h.n_bars_total",
        lambda m, g: integer(m["data_audit"]["xau"]["1h"]["n_bars_total"]),
    ),
    "EtfMatchMin": (
        "data_audit.etf_summary.nasdaq_match_pct_min",
        lambda m, g: num(m["data_audit"]["etf_summary"]["nasdaq_match_pct_min"], 2),
    ),
    "EtfMatchMax": (
        "data_audit.etf_summary.nasdaq_match_pct_max",
        lambda m, g: num(m["data_audit"]["etf_summary"]["nasdaq_match_pct_max"], 2),
    ),
    "EtfNasdaqDays": (
        "data_audit.etf_summary.nasdaq_days",
        lambda m, g: integer(m["data_audit"]["etf_summary"]["nasdaq_days"]),
    ),
    "HoldoutBoundaryMinutesDaily": (
        "holdout_boundary.xau.1d.default_slice.minutes_after_seal",
        lambda m, g: integer(
            m["holdout_boundary"]["xau"]["1d"]["default_slice"]["minutes_after_seal"]
        ),
    ),
    "EtfMinutesBeforeSeal": (
        "holdout_boundary.trial5_etf.minutes_before_seal",
        lambda m, g: integer(m["holdout_boundary"]["trial5_etf"]["minutes_before_seal"]),
    ),
    # --- Costos ---
    "TrialOneCostBps": (
        "trials[1].recomputed_metrics.cost_execution_mean_bps",
        lambda m, g: num(_item(m, 1)["recomputed_metrics"]["cost_execution_mean_bps"], 2),
    ),
    "TrialTwoCostBps": (
        "trials[2].recomputed_metrics.cost_execution_mean_bps",
        lambda m, g: num(_item(m, 2)["recomputed_metrics"]["cost_execution_mean_bps"], 2),
    ),
    "TrialThreeCostBps": (
        "trials[3].recomputed_metrics.cost_execution_mean_bps",
        lambda m, g: num(_item(m, 3)["recomputed_metrics"]["cost_execution_mean_bps"], 2),
    ),
    "TrialFourCostBps": (
        "trials[4].recomputed_metrics.cost_execution_mean_bps",
        lambda m, g: num(_item(m, 4)["recomputed_metrics"]["cost_execution_mean_bps"], 2),
    ),
    "TrialFourGrossBps": (
        "trials[4].recomputed_metrics.gross_ret_mean_bps",
        lambda m, g: num(_item(m, 4)["recomputed_metrics"]["gross_ret_mean_bps"], 2),
    ),
    "MetalsSwapLong": (
        "cfd_carry.by_class[Metals].swap_long_pct_median",
        lambda m, g: num(_class(m, "Metals")["swap_long_pct_median"], 2),
    ),
    "MetalsSwapShort": (
        "cfd_carry.by_class[Metals].swap_short_pct_median",
        lambda m, g: num(_class(m, "Metals")["swap_short_pct_median"], 2),
    ),
    "IndicesSwapLong": (
        "cfd_carry.by_class[Indices].swap_long_pct_median",
        lambda m, g: num(_class(m, "Indices")["swap_long_pct_median"], 2),
    ),
    "CarrySwapLongMedian": (
        "cfd_carry.totals.swap_long_pct_median",
        lambda m, g: num(m["cfd_carry"]["totals"]["swap_long_pct_median"], 2),
    ),
    # --- Diagnóstico ---
    "DiagWindowStart": (
        "diagnostic.window_start",
        lambda m, g: str(m["diagnostic"]["window_start"])[:10],
    ),
    "DiagWindowEnd": (
        "diagnostic.window_end",
        lambda m, g: str(m["diagnostic"]["window_end"])[:10],
    ),
    "DiagBars": ("diagnostic.n_bars", lambda m, g: integer(m["diagnostic"]["n_bars"])),
    "DiagEvents": (
        "diagnostic.events_count",
        lambda m, g: integer(m["diagnostic"]["events_count"]),
    ),
    "DiagFeatures": ("diagnostic.n_features", lambda m, g: integer(m["diagnostic"]["n_features"])),
    "DiagVrMin": (
        "min diagnostic.vr[].vr",
        lambda m, g: num(min(v["vr"] for v in m["diagnostic"]["vr"]), 3),
    ),
    "DiagVrMax": (
        "max diagnostic.vr[].vr",
        lambda m, g: num(max(v["vr"] for v in m["diagnostic"]["vr"]), 3),
    ),
    "DiagZMaxAbs": (
        "max |diagnostic.vr[].z|",
        lambda m, g: num(max(abs(v["z"]) for v in m["diagnostic"]["vr"]), 2),
    ),
    "DiagAucMin": (
        "min diagnostic.feature_aucs[].auc",
        lambda m, g: num(min(f["auc"] for f in m["diagnostic"]["feature_aucs"]), 3),
    ),
    "DiagAucMax": (
        "max diagnostic.feature_aucs[].auc",
        lambda m, g: num(max(f["auc"] for f in m["diagnostic"]["feature_aucs"]), 3),
    ),
    "DiagSignificant": (
        "count diagnostic.feature_aucs[].significant",
        lambda m, g: str(sum(1 for f in m["diagnostic"]["feature_aucs"] if f["significant"])),
    ),
    "DiagHurstAuc": (
        "diagnostic.feature_aucs[hurst_500].auc",
        lambda m, g: num(
            next(f for f in m["diagnostic"]["feature_aucs"] if f["feature"] == "hurst_500")["auc"],
            3,
        ),
    ),
    "DiagHitKalman": (
        "diagnostic.hit_rate_kalman_pct",
        lambda m, g: num(m["diagnostic"]["hit_rate_kalman_pct"], 1),
    ),
    "DiagHitLong": (
        "diagnostic.hit_rate_always_long_pct",
        lambda m, g: num(m["diagnostic"]["hit_rate_always_long_pct"], 1),
    ),
    "DiagGrossR": (
        "diagnostic.mean_gross_ret_r",
        lambda m, g: num(m["diagnostic"]["mean_gross_ret_r"], 3),
    ),
    "DiagCostR": (
        "diagnostic.estimated_conservative_cost_r",
        lambda m, g: num(m["diagnostic"]["estimated_conservative_cost_r"], 3),
    ),
    # --- Ensayo 5 ---
    "TrialFiveOosStart": ("trial5.oos_start", lambda m, g: str(m["trial5"]["oos_start"])[:10]),
    "TrialFiveOosEnd": ("trial5.oos_end", lambda m, g: str(m["trial5"]["oos_end"])[:10]),
    "TrialFiveCagr": (
        "trial5 base estrategia cagr_pct",
        lambda m, g: num(_rep(m, "base", "estrategia")["cagr_pct"], 2),
    ),
    "TrialFiveSignalCagr": (
        "trial5 base valor_senal cagr_pct",
        lambda m, g: num(_rep(m, "base", "valor_senal")["cagr_pct"], 2),
    ),
    "TrialFivePassiveCagr": (
        "trial5 base pasiva cagr_pct",
        lambda m, g: num(_rep(m, "base", "pasiva")["cagr_pct"], 2),
    ),
    "TrialFiveMaxDd": (
        "trial5 base estrategia max_drawdown_pct",
        lambda m, g: num(_rep(m, "base", "estrategia")["max_drawdown_pct"], 2),
    ),
    "TrialFiveSignalMaxDd": (
        "trial5 base valor_senal max_drawdown_pct",
        lambda m, g: num(_rep(m, "base", "valor_senal")["max_drawdown_pct"], 2),
    ),
    "TrialFivePositiveYears": (
        "count trial5 base years[].estrategia > 0",
        lambda m, g: str(sum(1 for y in _years(m) if y["estrategia"] > 0)),
    ),
    "TrialFiveYears": ("len trial5 base years", lambda m, g: str(len(_years(m)))),
    "TrialFiveLongShare": (
        "trial5.scenarios.base.long_share_pct",
        lambda m, g: num(m["trial5"]["scenarios"]["base"]["long_share_pct"], 1),
    ),
    "TrialFiveDecisions": (
        "trial5.scenarios.base.n_decisions",
        lambda m, g: integer(m["trial5"]["scenarios"]["base"]["n_decisions"]),
    ),
    "TrialFiveTradingCostPct": (
        "trial5.scenarios.base.costs.trading x100",
        lambda m, g: num(100 * m["trial5"]["scenarios"]["base"]["costs"]["trading"], 2),
    ),
    "TrialFiveBorrowCostPct": (
        "trial5.scenarios.base.costs.borrow x100",
        lambda m, g: num(100 * m["trial5"]["scenarios"]["base"]["costs"]["borrow"], 2),
    ),
    "TrialFiveSensMaxDrop": (
        "max trial5 base sensitivity[].drop_pct",
        lambda m, g: num(max(s["drop_pct"] for s in _sens(m)), 1),
    ),
    "TrialFiveSensWorstSharpe": (
        "perturbed_sharpe of the max drop",
        lambda m, g: num(max(_sens(m), key=lambda s: s["drop_pct"])["perturbed_sharpe"], 3),
    ),
    # --- Ablación y ruido ---
    "AblationLCvSharpe": (
        "ablation.rows[L-CV].sharpe_annualized",
        lambda m, g: num(_row(m, "L-CV")["sharpe_annualized"], 3),
    ),
    "AblationLHiSharpe": (
        "ablation.rows[L-HI].sharpe_annualized",
        lambda m, g: num(_row(m, "L-HI")["sharpe_annualized"], 3),
    ),
    "AblationLHfSharpe": (
        "ablation.rows[L-HF].sharpe_annualized",
        lambda m, g: num(_row(m, "L-HF")["sharpe_annualized"], 3),
    ),
    "AblationLCSharpe": (
        "ablation.rows[L-C].sharpe_annualized",
        lambda m, g: num(_row(m, "L-C")["sharpe_annualized"], 3),
    ),
    "AblationROneSharpe": (
        "ablation.rows[R1].sharpe_annualized",
        lambda m, g: num(_row(m, "R1")["sharpe_annualized"], 3),
    ),
    "AblationRTwoSharpe": (
        "ablation.rows[R2].sharpe_annualized",
        lambda m, g: num(_row(m, "R2")["sharpe_annualized"], 3),
    ),
    "NoiseLCvMean": (
        "noise_floor.summary[L-CV].sharpe_annualized.metric.mean",
        lambda m, g: num(
            m["noise_floor"]["summary"]["L-CV"]["sharpe_annualized"]["metric"]["mean"], 3
        ),
    ),
    "NoiseLCvDelta": (
        "noise_floor.summary[L-CV].sharpe_annualized.delta.mean",
        lambda m, g: num(
            m["noise_floor"]["summary"]["L-CV"]["sharpe_annualized"]["delta"]["mean"], 3
        ),
    ),
    "NoiseLCvPos": (
        "noise_floor.summary[L-CV].sharpe_annualized.n_pos",
        lambda m, g: str(m["noise_floor"]["summary"]["L-CV"]["sharpe_annualized"]["n_pos"]),
    ),
    "NoiseLHiPos": (
        "noise_floor.summary[L-HI].sharpe_annualized.n_pos",
        lambda m, g: str(m["noise_floor"]["summary"]["L-HI"]["sharpe_annualized"]["n_pos"]),
    ),
    "NoiseLHiAucPos": (
        "noise_floor.summary[L-HI].auc_oos.n_pos",
        lambda m, g: str(m["noise_floor"]["summary"]["L-HI"]["auc_oos"]["n_pos"]),
    ),
    "NoiseLCPos": (
        "noise_floor.summary[L-C].sharpe_annualized.n_pos",
        lambda m, g: str(m["noise_floor"]["summary"]["L-C"]["sharpe_annualized"]["n_pos"]),
    ),
    "NoiseLCDelta": (
        "noise_floor.summary[L-C].sharpe_annualized.delta.mean",
        lambda m, g: num(
            m["noise_floor"]["summary"]["L-C"]["sharpe_annualized"]["delta"]["mean"], 3
        ),
    ),
    "NoiseLKMean": (
        "noise_floor.summary[L-K].sharpe_annualized.metric.mean",
        lambda m, g: num(
            m["noise_floor"]["summary"]["L-K"]["sharpe_annualized"]["metric"]["mean"], 2
        ),
    ),
    "NoiseDistinguishableSharpe": (
        "count summary[*].sharpe_annualized.distinguishable",
        lambda m, g: str(_distinguishable(m, "sharpe_annualized")),
    ),
    "NoiseDistinguishableAuc": (
        "count summary[*].auc_oos.distinguishable",
        lambda m, g: str(_distinguishable(m, "auc_oos")),
    ),
    "MutationsTruncationKilled": (
        "mutations.summary.by_safeguard.truncation_invariance.killed",
        lambda m, g: str(
            m["mutations"]["summary"]["by_safeguard"]["truncation_invariance"]["killed"]
        ),
    ),
}


def build(ms: Mapping[str, Any], log: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, (_, getter) in SPEC.items():
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Nombre de macro inválido: {name}")
        value = getter(ms, log)
        if value in ("", "nan", "None") or "nan" in value.lower():
            raise ValueError(f"Valor vacío o NaN en {name}")
        out[name] = value
    return out


def render(macros: Mapping[str, str]) -> str:
    lines = [
        "% Auto-generated by paper/scripts/build_text_macros.py from paper/metrics_summary.json,",
        "% experiments/log.csv and study constants. Do not edit by hand.",
    ]
    for name, (source, _) in SPEC.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}% {source}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_text_macros.py")
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    ms = json.loads(SUMMARY.read_text(encoding="utf-8"))
    text = render(build(ms, pd.read_csv(LOG)))
    if args.verificar:
        stored = OUT.read_text(encoding="utf-8").replace("\r\n", "\n") if OUT.exists() else ""
        ok = stored == text
        print("REPRODUCIDO" if ok else "NO COINCIDE")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(SPEC)} macros -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
