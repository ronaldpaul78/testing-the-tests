"""Diagnóstico previo al ensayo 5. NO es un ensayo: no elige ni evalúa estrategias.

Solo usa la ventana de ENTRENAMIENTO inicial del ensayo 4 (velas de 1 hora,
2013-01-02 → 2018-04-17). Nunca toca el periodo fuera de muestra (2018-04-17 en
adelante) ni el hold-out. Toda etiqueta usada debe haberse cerrado antes del corte.

Preguntas:
1. ¿El oro en 1h sigue la tendencia o revierte, y en qué horizonte? (ratio de varianzas)
2. ¿Alguna feature contiene información sobre el resultado de las operaciones? (AUC por feature)
3. ¿Hay diferencias por sesión, día o régimen de volatilidad?

Ejecutar desde la raíz:  .venv\\Scripts\\python experiments\\diagnostico_2013_2018.py
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from gold_quant_bot.data.fetcher import load_ohlcv
from gold_quant_bot.features.pipeline import build_features
from gold_quant_bot.features.volatility import atr, log_returns
from gold_quant_bot.models.events import cusum_events
from gold_quant_bot.models.labeling import BarrierConfig, triple_barrier_labels
from gold_quant_bot.models.regime import rolling_hurst

DEFAULT_XAU_1H_PATH = Path("data_store/XAU_USD_1h.parquet")
DEFAULT_CUTOFF = pd.Timestamp("2018-04-17 03:00", tz="UTC")
VR_HORIZONS: tuple[int, ...] = (2, 4, 8, 12, 24, 48, 96)
EXCLUDED_FEATURE_COLS: frozenset[str] = frozenset({"hour_sin", "hour_cos", "dow_sin", "dow_cos"})
DIRECTIONAL_FEATURE_COLS: frozenset[str] = frozenset(
    {"log_ret", "mom_4", "mom_16", "kf_velocity", "kf_zscore", "kf_dist_atr"}
)


def auc_with_ci(
    y: np.ndarray,
    s: np.ndarray,
    boots: int = 300,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Calcula AUC ROC e intervalo de confianza al 95 % por bootstrap."""
    gen = rng if rng is not None else np.random.default_rng(0)
    ok = np.isfinite(s)
    y_ok, s_ok = y[ok], s[ok]
    base = float(roc_auc_score(y_ok, s_ok))
    stats: list[float] = []
    for _ in range(boots):
        idx = gen.integers(0, y_ok.size, y_ok.size)
        if y_ok[idx].min() != y_ok[idx].max():
            stats.append(float(roc_auc_score(y_ok[idx], s_ok[idx])))
    return base, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run_diagnostic(
    ohlc: pd.DataFrame,
    *,
    cutoff: pd.Timestamp = DEFAULT_CUTOFF,
    seed: int = 0,
) -> dict[str, Any]:
    """Ejecuta el diagnóstico pre-ensayo 5 estrictamente antes de ``cutoff``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rng = np.random.default_rng(seed)
        full = ohlc.drop(columns=["spread_close", "bid_close", "ask_close"], errors="ignore")
        data = full.loc[full.index < cutoff]
        if data.empty:
            raise ValueError("No hay velas anteriores al corte en `ohlc`")
        assert data.index.max() < cutoff

        # --- 1. Tendencia frente a reversión: ratio de varianzas (Lo-MacKinlay) -----------
        r = log_returns(data["close"]).dropna()
        r = r - r.mean()
        x = r.to_numpy()
        n = x.size
        var1 = float(np.mean(x**2))
        vr_rows: list[dict[str, Any]] = []
        for k in VR_HORIZONS:
            sums = np.convolve(x, np.ones(k), mode="valid")
            vr = float(np.mean(sums**2) / (k * var1))
            theta = 0.0
            for j in range(1, k):
                delta = float(np.sum((x[j:] ** 2) * (x[:-j] ** 2)) / (np.sum(x**2) ** 2) * n)
                theta += ((2 * (k - j) / k) ** 2) * delta
            z = float((vr - 1.0) / math.sqrt(theta / n))
            vr_rows.append({"k": k, "vr": vr, "z": z})

        # --- 2. Información de cada feature sobre el resultado ----------------------------
        features = build_features(data)
        features["hurst_500"] = rolling_hurst(np.log(data["close"]), window=500, max_lag=20)
        ret_all = log_returns(data["close"])
        vol = ret_all.rolling(96, min_periods=96).std()
        events = cusum_events(ret_all, 2.0 * vol)
        atr_s = atr(data, 14)
        barrier = BarrierConfig(take_profit_atr=4.0, stop_loss_atr=2.0, max_holding=48)

        side_kalman = np.sign(features.loc[events, "kf_velocity"]).astype(int)
        events = events[side_kalman.to_numpy() != 0]
        labels_long = triple_barrier_labels(
            data, events, atr_s, barrier, side=pd.Series(1, index=events)
        )
        labels_kf = triple_barrier_labels(
            data, events, atr_s, barrier, side=side_kalman.reindex(events)
        )
        for name, lab in (("largo", labels_long), ("kalman", labels_kf)):
            assert (lab["t_exit"] < cutoff).all(), f"etiqueta {name} posterior al corte"

        hit_kalman = float((labels_kf["ret"] > 0).mean())
        hit_long = float((labels_long["ret"] > 0).mean())

        y = (labels_kf["ret"] > 0).astype(int).to_numpy()
        cols = [c for c in features.columns if c not in EXCLUDED_FEATURE_COLS]
        auc_raw: list[tuple[str, float, float, float]] = []
        for c in cols:
            s = features.loc[labels_kf.index, c].to_numpy(dtype=float)
            if c in DIRECTIONAL_FEATURE_COLS:
                s = s * labels_kf["side"].to_numpy()
            auc, lo, hi = auc_with_ci(y, s, rng=rng)
            auc_raw.append((c, auc, lo, hi))

        feature_aucs = [
            {
                "feature": c,
                "auc": auc,
                "ci_low": lo,
                "ci_high": hi,
                "significant": bool(lo > 0.5 or hi < 0.5),
            }
            for c, auc, lo, hi in sorted(auc_raw, key=lambda t: -abs(t[1] - 0.5))
        ]

        # --- 3. Sesión, día y régimen ----------------------------------------------------
        ny_hour = pd.DatetimeIndex(labels_kf["t_entry"]).tz_convert("America/New_York").hour
        bucket = pd.cut(
            ny_hour,
            [-1, 2, 7, 11, 16, 23],
            labels=["NY 0-2h", "Asia 3-7h", "Londres/NY 8-11h", "NY tarde 12-16h", "Noche 17-23h"],
        )
        win_series = pd.Series((labels_kf["ret"] > 0).to_numpy(), index=bucket)
        sess_df = win_series.groupby(level=0, observed=True).agg(["mean", "count"])
        by_session = [
            {"session": str(idx), "mean": float(row["mean"]), "count": int(row["count"])}
            for idx, row in sess_df.iterrows()
        ]

        vol_t = pd.qcut(
            features.loc[labels_kf.index, "atr_pct"], 3, labels=["baja", "media", "alta"]
        )
        tercile_df = (
            pd.Series((labels_kf["ret"] > 0).to_numpy(), index=vol_t.to_numpy())
            .groupby(level=0)
            .agg(["mean", "count"])
        )
        by_volatility_tercile = [
            {"tercile": str(idx), "mean": float(row["mean"]), "count": int(row["count"])}
            for idx, row in tercile_df.iterrows()
        ]

        ret_r = labels_kf["ret"] / (
            barrier.stop_loss_atr * atr_s.reindex(labels_kf.index) / labels_kf["entry_price"]
        )
        side_df = ret_r.groupby(labels_kf["side"]).agg(["mean", "count"])
        by_side_r = [
            {"side": int(idx), "mean": float(row["mean"]), "count": int(row["count"])}
            for idx, row in side_df.iterrows()
        ]
        estimated_cost_r = float((0.40 / (2 * atr_s.loc[labels_kf.index])).median())

    return {
        "cutoff": cutoff.isoformat(),
        "window_start": str(data.index.min()),
        "window_end": str(data.index.max()),
        "n_bars": len(data),
        "ci_level": 95,
        "vr": vr_rows,
        "events_count": len(events),
        "trades_count_kalman": len(labels_kf),
        "trades_count_long": len(labels_long),
        "hit_rate_kalman": hit_kalman,
        "hit_rate_always_long": hit_long,
        "random_2to1_hit_rate_approx": 0.33,
        "feature_aucs": feature_aucs,
        "n_features": len(cols),
        "by_session": by_session,
        "by_volatility_tercile": by_volatility_tercile,
        "by_side_r": by_side_r,
        "mean_gross_ret_r": float(ret_r.mean()),
        "estimated_conservative_cost_r": estimated_cost_r,
    }


def format_diagnostic_report(diag: Mapping[str, Any]) -> str:
    """Formatea el diccionario de `run_diagnostic` con la salida textual canónica."""
    lines: list[str] = [
        f"Ventana: {diag['window_start']} -> {diag['window_end']} ({diag['n_bars']} velas)\n",
        "1) Ratio de varianzas VR(k) = Var(suma de k retornos) / (k * Var(1)).",
        "   >1 = tendencia, <1 = reversión. z robusto a heterocedasticidad.",
    ]
    for row in diag["vr"]:
        k = int(row["k"])
        lines.append(f"   k={k:3d} ({k:3d} h): VR={float(row['vr']):.3f}  z={float(row['z']):+.2f}")

    lines.append(f"\n2) Eventos CUSUM en la ventana: {diag['events_count']}")
    lines.append(
        "   Acierto (TP antes que SL o salida en ganancia): "
        f"lado Kalman {100 * float(diag['hit_rate_kalman']):.1f} %, "
        f"siempre largo {100 * float(diag['hit_rate_always_long']):.1f} %, "
        "azar con 2:1 ~33 %"
    )
    lines.append("\n   AUC de cada feature frente a 'la operación del lado Kalman gana'")
    lines.append("   (0.50 = sin información; se muestra |AUC-0.5| con IC 95 % por bootstrap).")
    for row in diag["feature_aucs"]:
        flag = "  <-- IC no incluye 0.5" if row["significant"] else ""
        lines.append(
            f"   {row['feature']!s:14s} AUC={float(row['auc']):.3f}  "
            f"IC95=[{float(row['ci_low']):.3f}, {float(row['ci_high']):.3f}]{flag}"
        )
    n_feats = int(diag["n_features"])
    lines.append(
        f"   (Con {n_feats} features, ~{n_feats * 0.05:.1f} saldrían 'significativas' por azar.)"
    )

    lines.append("\n3) Acierto del lado Kalman por sesión de la entrada (hora de Nueva York):")
    sess_df = pd.DataFrame(
        [{"mean": r["mean"], "count": r["count"]} for r in diag["by_session"]],
        index=[r["session"] for r in diag["by_session"]],
    )
    lines.append(sess_df.round(3).to_string())

    lines.append("\n   Acierto por tercil de volatilidad (atr_pct en el evento):")
    vol_df = pd.DataFrame(
        [{"mean": r["mean"], "count": r["count"]} for r in diag["by_volatility_tercile"]],
        index=[r["tercile"] for r in diag["by_volatility_tercile"]],
    )
    lines.append(vol_df.round(3).to_string())

    lines.append("\n   Retorno medio por operación (en R, antes de costos) por lado del Kalman:")
    side_df = pd.DataFrame(
        [{"mean": r["mean"], "count": r["count"]} for r in diag["by_side_r"]],
        index=pd.Index([r["side"] for r in diag["by_side_r"]], name="side"),
    )
    lines.append(side_df.round(3).to_string())
    cost_r = float(diag["estimated_conservative_cost_r"])
    lines.append(f"   Costo conservador estimado en la ventana: {cost_r:.3f} R")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI de diagnóstico: lee 1h local y muestra el informe idéntico al original."""
    del argv
    full = load_ohlcv(DEFAULT_XAU_1H_PATH)
    diag = run_diagnostic(full)
    print(format_diagnostic_report(diag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
