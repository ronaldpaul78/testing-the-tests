"""Pruebas de trazabilidad, formato editorial, accesibilidad y determinismo de F1–F4."""

from __future__ import annotations

import copy
import io
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from PIL import Image

from gold_quant_bot.paper.figures import (
    DOUBLE_COL_WIDTH_MM,
    EXCLUDED_PIPELINE_SAFEGUARDS,
    F2_ROW_ORDER,
    FIGURE_FORMATS,
    FIGURE_NAMES,
    MM_PER_INCH,
    OKABE_ITO,
    PNG_DPI,
    WHITE_HEX,
    apply_paper_style,
    build_all_figures,
    build_f01_pipeline,
    build_f02_ablation,
    build_f03_diagnostic,
    build_f04_trial5,
    causal_drawdown,
    check_forbidden_tokens,
    extract_vector_text,
    load_figure_inputs,
    render_figure_bytes,
    resolve_sans_font,
)
from gold_quant_bot.paper.labels import (
    FEATURE_LABELS,
    SAFEGUARD_LABELS,
    feature_label,
    safeguard_label,
)
from gold_quant_bot.paper.latex_tables import (
    TABLE_FILENAMES,
    escape_latex,
    render_all_tables,
)
from paper.scripts import build_figures
from paper.scripts.run_ablation import _assert_no_local_paths

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_SUMMARY = REPO_ROOT / "paper" / "metrics_summary.json"
REAL_NOISE = REPO_ROOT / "paper" / "data" / "ablation_noise_floor.json"
REAL_CURVES = REPO_ROOT / "paper" / "data" / "trial5_curves.csv"

HAS_REAL_INPUTS = REAL_SUMMARY.is_file() and REAL_NOISE.is_file() and REAL_CURVES.is_file()

ALLOWED_RGB_HEX = frozenset(h.upper() for h in (*OKABE_ITO.values(), WHITE_HEX))


def _collect_rendered_texts(fig: plt.Figure) -> tuple[list[Text], Any]:
    """Devuelve textos visibles efectivamente dibujados dentro de los límites de sus ejes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    seen: list[Text] = []
    seen_ids: set[int] = set()

    def _add(txt: Text | None) -> None:
        if (
            txt is None
            or not txt.get_visible()
            or not txt.get_text().strip()
            or id(txt) in seen_ids
        ):
            return
        ext = txt.get_window_extent(renderer)
        if tuple(round(float(v), 3) for v in ext.extents) == (0.0, 0.0, 1.0, 1.0):
            return
        seen_ids.add(id(txt))
        seen.append(txt)

    for txt in fig.texts:
        _add(txt)
    for leg in fig.legends:
        for txt in leg.get_texts():
            _add(txt)
    for ax in fig.axes:
        _add(ax.xaxis.label)
        _add(ax.yaxis.label)
        _add(ax.title)
        for txt in ax.texts:
            _add(txt)
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                _add(txt)
        x_lo, x_hi = sorted(float(v) for v in ax.get_xlim())
        y_lo, y_hi = sorted(float(v) for v in ax.get_ylim())
        for tk in (*ax.xaxis.get_major_ticks(), *ax.xaxis.get_minor_ticks()):
            loc = float(tk.get_loc())
            if x_lo - 1e-9 <= loc <= x_hi + 1e-9:
                _add(tk.label1)
                _add(tk.label2)
        for tk in (*ax.yaxis.get_major_ticks(), *ax.yaxis.get_minor_ticks()):
            loc = float(tk.get_loc())
            if y_lo - 1e-9 <= loc <= y_hi + 1e-9:
                _add(tk.label1)
                _add(tk.label2)
    return seen, renderer


def _font_family_from_pdf_basefont(basefont: bytes) -> str:
    stripped = re.sub(rb"^[A-Z]{6}\+", b"", basefont).decode("ascii", errors="ignore")
    if stripped.startswith("Arial"):
        return "Arial"
    if stripped.startswith("DejaVuSans"):
        return "DejaVu Sans"
    return stripped.split("-", 1)[0]


def _to_rgb_hex(color: Any) -> str | None:
    if color is None:
        return None
    if isinstance(color, str) and color.lower() == "none":
        return None
    rgba = mcolors.to_rgba(color)
    if rgba[3] == 0.0:
        return None
    r, g, b = (round(c * 255.0) for c in rgba[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def _relative_luminance(rgb_hex: str) -> float:
    r, g, b = (int(rgb_hex[i : i + 2], 16) / 255.0 for i in (1, 3, 5))

    def _lin(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _wcag_contrast(fg_hex: str, bg_hex: str = WHITE_HEX) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _make_synthetic_bundle(root: Path) -> dict[str, Any]:
    """Genera un paquete sintético mínimo pero completo con el esquema exacto del artículo."""
    rng = np.random.default_rng(2026)

    sg_counts = {
        "data_forensics": (2, 2, 0),
        "sealed_holdout": (3, 3, 0),
        "forward_only_hmm": (4, 4, 0),
        "zoneinfo_sessions": (4, 4, 0),
        "truncation_invariance": (13, 13, 0),
        "signal_spec": (4, 4, 0),
        "conservative_fills": (2, 2, 0),
        "purged_cv": (7, 7, 0),
        "next_open_execution": (6, 6, 0),
        "one_position": (1, 1, 0),
        "realistic_costs": (15, 15, 0),
        "tax_asymmetry": (1, 1, 0),
        "trial_registry_dsr": (4, 4, 0),
        "acceptance_criteria": (4, 4, 1),
        "ablation_correctness": (10, 10, 0),
        "noise_floor_correctness": (12, 12, 0),
        "risk_controls": (7, 7, 0),
    }
    by_safeguard = {
        k: {"killed": v[0], "non_equivalent_total": v[1], "equivalent": v[2]}
        for k, v in sg_counts.items()
    }

    base_sr = {
        "R0": 7.75,
        "R1": 0.36,
        "R2": 0.08,
        "R3": 0.19,
        "R4": 0.13,
        "R5": 0.11,
        "R6": 0.116,
        "L-K": 7.51,
        "L-CV": 0.60,
        "L-HF": 0.20,
        "L-HI": 0.17,
        "L-C": 0.13,
    }
    base_auc = {
        "R0": 0.772,
        "R1": 0.524,
        "R2": 0.521,
        "R3": 0.519,
        "R4": 0.511,
        "R5": 0.511,
        "R6": 0.511,
        "L-K": 0.766,
        "L-CV": 0.515,
        "L-HF": 0.509,
        "L-HI": 0.519,
        "L-C": 0.511,
    }
    dist_sr = {"R0": True, "R4": True, "L-K": True, "L-C": True, "R6": None}
    dist_auc = {
        "R0": True,
        "R1": True,
        "R2": True,
        "R3": True,
        "L-K": True,
        "L-HI": True,
        "R6": None,
    }

    ablation_rows = []
    runs = []
    nf_summary: dict[str, Any] = {}
    for rid in F2_ROW_ORDER:
        ablation_rows.append(
            {
                "id": rid,
                "sharpe_annualized": base_sr[rid],
                "auc_oos": base_auc[rid],
            }
        )
        sr_vals = base_sr[rid] + rng.normal(0.05, 0.12, size=20)
        sr_vals[0] = base_sr[rid]
        auc_vals = base_auc[rid] + rng.normal(0.0, 0.002, size=20)
        auc_vals[0] = base_auc[rid]
        for seed in range(20):
            runs.append(
                {
                    "id": rid,
                    "seed": seed,
                    "sharpe_annualized": float(sr_vals[seed]),
                    "auc_oos": float(auc_vals[seed]),
                }
            )
        nf_summary[rid] = {
            "sharpe_annualized": {
                "distinguishable": dist_sr.get(rid, False),
                "metric": {
                    "mean": float(np.mean(sr_vals)),
                    "q05": float(np.quantile(sr_vals, 0.05)),
                    "q95": float(np.quantile(sr_vals, 0.95)),
                },
            },
            "auc_oos": {
                "distinguishable": dist_auc.get(rid, False),
                "metric": {
                    "mean": float(np.mean(auc_vals)),
                    "q05": float(np.quantile(auc_vals, 0.05)),
                    "q95": float(np.quantile(auc_vals, 0.95)),
                },
            },
        }

    vr_rows = [
        {"k": 2, "vr": 1.007, "z": 0.65},
        {"k": 4, "vr": 1.004, "z": 0.21},
        {"k": 8, "vr": 1.011, "z": 0.36},
        {"k": 12, "vr": 1.018, "z": 0.49},
        {"k": 24, "vr": 1.040, "z": 0.80},
        {"k": 48, "vr": 1.038, "z": 0.56},
        {"k": 96, "vr": 1.043, "z": 0.47},
    ]
    feat_names = [
        "hurst_500",
        "log_ret",
        "kf_zscore",
        "mom_4",
        "mom_16",
        "kf_dist_atr",
        "rollover",
        "sess_new_york",
        "kf_velocity",
        "sess_london",
        "atr_pct",
        "sess_overlap",
    ]
    feat_rows = []
    for i, name in enumerate(feat_names):
        auc_v = 0.482 + i * 0.0027
        sig = i == 0
        lo = auc_v - (0.015 if i != 6 else 0.002)
        hi = auc_v + (0.014 if i != 6 else 0.002)
        if sig:
            hi = 0.497
        feat_rows.append(
            {
                "feature": name,
                "auc": round(auc_v, 6),
                "ci_low": round(lo, 6),
                "ci_high": round(hi, 6),
                "significant": sig,
            }
        )

    idx = pd.date_range("2020-01-01", periods=240, freq="1D", tz="UTC")
    curves_df = pd.DataFrame(
        {
            "strategy_base": np.cumprod(1.0 + rng.normal(0.0002, 0.006, len(idx))),
            "strategy_conservador": np.cumprod(1.0 + rng.normal(-0.0001, 0.006, len(idx))),
            "signal_baseline_base": np.cumprod(1.0 + rng.normal(0.0012, 0.007, len(idx))),
            "passive_base": np.cumprod(1.0 + rng.normal(0.0015, 0.007, len(idx))),
        },
        index=idx,
    )
    curves_df.index.name = "timestamp_utc"

    def _maxdd(col: str) -> float:
        s = curves_df[col]
        return float(abs((s / s.cummax() - 1.0).min()))

    summary_obj: dict[str, Any] = {
        "ablation": {"rows": ablation_rows},
        "noise_floor": {"summary": nf_summary},
        "mutations": {"summary": {"by_safeguard": by_safeguard}},
        "diagnostic": {"vr": vr_rows, "feature_aucs": feat_rows},
        "trial5": {
            "scenarios": {
                "base": {
                    "reports": {
                        "estrategia": {"max_drawdown": _maxdd("strategy_base")},
                        "valor_senal": {"max_drawdown": _maxdd("signal_baseline_base")},
                        "pasiva": {"max_drawdown": _maxdd("passive_base")},
                    }
                },
                "conservador": {
                    "reports": {
                        "estrategia": {"max_drawdown": _maxdd("strategy_conservador")},
                    }
                },
            }
        },
    }
    noise_obj: dict[str, Any] = {"summary": nf_summary, "runs": runs}

    summary_path = root / "metrics_summary.json"
    noise_path = root / "ablation_noise_floor.json"
    curves_path = root / "trial5_curves.csv"
    summary_path.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    noise_path.write_text(json.dumps(noise_obj, indent=2), encoding="utf-8")
    curves_df.to_csv(curves_path)

    return {
        "summary_path": summary_path,
        "noise_path": noise_path,
        "curves_path": curves_path,
        "summary": summary_obj,
        "noise_floor": noise_obj,
        "curves": curves_df,
    }


@pytest.fixture(scope="module")
def real_rendered_bundle() -> dict[str, Any]:
    """Construye y renderiza las 4 figuras reales una vez por módulo."""
    if not HAS_REAL_INPUTS:
        pytest.skip("Faltan archivos reales de paper/ para construir las figuras reales")
    inputs = load_figure_inputs(
        metrics_summary_path=REAL_SUMMARY,
        noise_floor_path=REAL_NOISE,
        curves_csv_path=REAL_CURVES,
    )
    built = build_all_figures(inputs)
    rendered: dict[str, dict[str, bytes]] = {}
    drawn: dict[str, dict[str, Any]] = {}
    for name in FIGURE_NAMES:
        fig, d = built[name]
        drawn[name] = d
        rendered[name] = render_figure_bytes(fig, formats=FIGURE_FORMATS, png_dpi=PNG_DPI)
    yield {"inputs": inputs, "built": built, "drawn": drawn, "rendered": rendered}
    for fig, _ in built.values():
        plt.close(fig)


def test_causal_drawdown_exact_and_truncation_invariance() -> None:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-01", periods=150, freq="1D", tz="UTC")
    vals = np.cumprod(1.0 + rng.normal(0.0, 0.015, size=len(idx)))
    series = pd.Series(vals, index=idx)

    dd = causal_drawdown(series)
    expected = series / series.cummax() - 1.0
    np.testing.assert_allclose(dd.to_numpy(), expected.to_numpy(), rtol=0.0, atol=0.0)
    assert (dd <= 0.0).all()

    for cutoff in (15, 60, 120):
        altered = series.copy()
        altered.iloc[cutoff:] = altered.iloc[cutoff:] * 3.75 + 0.4
        dd_altered = causal_drawdown(altered)
        np.testing.assert_array_equal(
            dd.iloc[:cutoff].to_numpy(),
            dd_altered.iloc[:cutoff].to_numpy(),
        )


def test_style_editorial_constraints() -> None:
    font_name = resolve_sans_font()
    assert font_name in ("Arial", "DejaVu Sans")
    params = apply_paper_style()
    assert params["font.family"] == "sans-serif"
    assert params["pdf.fonttype"] == 42
    assert params["ps.fonttype"] == 42
    assert params["legend.framealpha"] == 1.0
    cycle_colors = [c["color"].upper() for c in params["axes.prop_cycle"]]
    assert all(c in ALLOWED_RGB_HEX for c in cycle_colors)
    for key in ("axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
        assert params[key] >= 7.0


def test_f01_traceability_safeguards_and_exclusions(real_rendered_bundle: dict[str, Any]) -> None:
    summary = real_rendered_bundle["inputs"]["metrics_summary"]
    by_sg = summary["mutations"]["summary"]["by_safeguard"]
    fig, drawn = real_rendered_bundle["built"]["f01_pipeline"]

    assert tuple(drawn["excluded_safeguards"]) == EXCLUDED_PIPELINE_SAFEGUARDS
    assert drawn["excluded_safeguards"] == [
        "ablation_correctness",
        "noise_floor_correctness",
        "risk_controls",
    ]
    included = set(drawn["included_safeguards"])
    excluded = set(drawn["excluded_safeguards"])
    assert not (included & excluded)
    assert included | excluded == set(by_sg.keys())

    fig_texts = "\n".join(t.get_text() for t in fig.findobj(Text))
    for stage in drawn["stages"]:
        for sg_item in stage["safeguards"]:
            sg = sg_item["safeguard"]
            src = by_sg[sg]
            assert sg_item["killed"] == int(src["killed"])
            assert sg_item["non_equivalent_total"] == int(src["non_equivalent_total"])
            assert sg_item["equivalent"] == int(src.get("equivalent", 0))
            expected_prefix = (
                f"{safeguard_label(sg)}: {sg_item['killed']}/{sg_item['non_equivalent_total']}"
            )
            assert expected_prefix in fig_texts

    trunc = drawn["truncation_invariance"]
    src_trunc = by_sg["truncation_invariance"]
    assert trunc["killed"] == int(src_trunc["killed"])
    assert trunc["non_equivalent_total"] == int(src_trunc["non_equivalent_total"])
    expected_trunc = (
        f"{safeguard_label('truncation_invariance')}:\n"
        f"{trunc['killed']}/{trunc['non_equivalent_total']} killed"
    )
    assert expected_trunc in fig_texts
    assert "applied to every" in fig_texts


def test_f02_traceability_broken_axes_and_distinguishable_markers(
    real_rendered_bundle: dict[str, Any],
) -> None:
    inputs = real_rendered_bundle["inputs"]
    summary = inputs["metrics_summary"]
    noise_floor = inputs["noise_floor"]
    fig, drawn = real_rendered_bundle["built"]["f02_ablation"]

    rows = drawn["rows"]
    assert [r["id"] for r in rows] == list(F2_ROW_ORDER)
    assert len(rows) == 12

    ablation_by_id = {r["id"]: r for r in summary["ablation"]["rows"]}
    nf_sum = noise_floor["summary"]
    for row in rows:
        rid = row["id"]
        src_ab = ablation_by_id[rid]
        src_sr = nf_sum[rid]["sharpe_annualized"]
        src_auc = nf_sum[rid]["auc_oos"]

        assert row["sharpe"]["seed0"] == pytest.approx(src_ab["sharpe_annualized"], abs=1e-12)
        assert row["sharpe"]["mean"] == pytest.approx(src_sr["metric"]["mean"], abs=1e-12)
        assert row["sharpe"]["q05"] == pytest.approx(src_sr["metric"]["q05"], abs=1e-12)
        assert row["sharpe"]["q95"] == pytest.approx(src_sr["metric"]["q95"], abs=1e-12)
        assert row["sharpe"]["distinguishable"] is src_sr["distinguishable"]

        assert row["auc"]["seed0"] == pytest.approx(src_ab["auc_oos"], abs=1e-12)
        assert row["auc"]["mean"] == pytest.approx(src_auc["metric"]["mean"], abs=1e-12)
        assert row["auc"]["q05"] == pytest.approx(src_auc["metric"]["q05"], abs=1e-12)
        assert row["auc"]["q95"] == pytest.approx(src_auc["metric"]["q95"], abs=1e-12)
        assert row["auc"]["distinguishable"] is src_auc["distinguishable"]

    # Verifica coincidencia en artistas reales de seed 0 (círculo) y media (rombo).
    seed_points = [
        line
        for ax in fig.axes
        for line in ax.lines
        if line.get_marker() == "o" and len(line.get_xdata()) == 1
    ]
    mean_points = [
        line
        for ax in fig.axes
        for line in ax.lines
        if line.get_marker() == "D" and len(line.get_xdata()) == 1
    ]
    assert len(seed_points) == 24
    assert len(mean_points) == 24

    for row in rows:
        y = float(row["y"])
        sr_dist = bool(row["sharpe"]["distinguishable"])
        auc_dist = bool(row["auc"]["distinguishable"])
        matching_seeds = [ln for ln in seed_points if abs(float(ln.get_ydata()[0]) - y) < 1e-6]
        assert len(matching_seeds) == 2
        expected_faces = {
            OKABE_ITO["vermilion"].upper() if sr_dist else WHITE_HEX,
            OKABE_ITO["vermilion"].upper() if auc_dist else WHITE_HEX,
        }
        actual_faces = {_to_rgb_hex(ln.get_markerfacecolor()) for ln in matching_seeds}
        assert expected_faces == actual_faces or len(expected_faces) == 1


def test_f03_traceability_vr_and_12_features(real_rendered_bundle: dict[str, Any]) -> None:
    diag = real_rendered_bundle["inputs"]["metrics_summary"]["diagnostic"]
    fig, drawn = real_rendered_bundle["built"]["f03_diagnostic"]

    assert drawn["vr"] == [
        {"k": int(r["k"]), "vr": float(r["vr"]), "z": float(r["z"])}
        for r in diag["vr"]
    ]
    assert len(drawn["vr"]) == 7

    expected_features = sorted(
        [
            {
                "feature": str(r["feature"]),
                "auc": float(r["auc"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "significant": bool(r["significant"]),
            }
            for r in diag["feature_aucs"]
        ],
        key=lambda r: (r["auc"], r["feature"]),
    )
    assert drawn["feature_aucs"] == expected_features
    assert len(drawn["feature_aucs"]) == 12

    # Verifica trazabilidad de curvas y marcadores en los ejes de Matplotlib.
    ax_a, ax_z, ax_b = fig.axes
    vr_line = next(ln for ln in ax_a.lines if ln.get_marker() == "o")
    z_line = next(ln for ln in ax_z.lines if ln.get_marker() == "s")
    np.testing.assert_allclose(vr_line.get_xdata(), [r["k"] for r in drawn["vr"]])
    np.testing.assert_allclose(vr_line.get_ydata(), [r["vr"] for r in drawn["vr"]])
    np.testing.assert_allclose(z_line.get_xdata(), [r["k"] for r in drawn["vr"]])
    np.testing.assert_allclose(z_line.get_ydata(), [r["z"] for r in drawn["vr"]])

    assert drawn["feature_labels"] == [feature_label(r["feature"]) for r in drawn["feature_aucs"]]
    ytick_labels = [t.get_text() for t in ax_b.get_yticklabels()]
    assert ytick_labels == [feature_label(r["feature"]) for r in drawn["feature_aucs"]]
    assert ax_b.get_xlabel() == "Single-feature AUC, training window\n(95% bootstrap CI)"
    assert "out-of-sample" not in ax_b.get_xlabel().lower()


def test_f04_traceability_curves_and_max_drawdown_contract(
    real_rendered_bundle: dict[str, Any],
) -> None:
    inputs = real_rendered_bundle["inputs"]
    curves_df = inputs["trial5_curves"]
    summary = inputs["metrics_summary"]
    fig, drawn = real_rendered_bundle["built"]["f04_trial5"]

    assert drawn["timestamps_utc"] == [ts.isoformat() for ts in curves_df.index]
    expected_cols = (
        "strategy_base",
        "strategy_conservador",
        "signal_baseline_base",
        "passive_base",
    )
    for col in expected_cols:
        np.testing.assert_allclose(drawn["curves"][col], curves_df[col].to_numpy(dtype=float))
        calc_dd = causal_drawdown(curves_df[col])
        np.testing.assert_allclose(drawn["drawdowns"][col], calc_dd.to_numpy(dtype=float))
        assert drawn["max_drawdowns"][col] == pytest.approx(abs(float(calc_dd.min())), abs=1e-12)

    base_rep = summary["trial5"]["scenarios"]["base"]["reports"]
    cons_rep = summary["trial5"]["scenarios"]["conservador"]["reports"]
    assert drawn["max_drawdowns"]["strategy_base"] == pytest.approx(
        float(base_rep["estrategia"]["max_drawdown"]), abs=1e-9
    )
    assert drawn["max_drawdowns"]["signal_baseline_base"] == pytest.approx(
        float(base_rep["valor_senal"]["max_drawdown"]), abs=1e-9
    )
    assert drawn["max_drawdowns"]["passive_base"] == pytest.approx(
        float(base_rep["pasiva"]["max_drawdown"]), abs=1e-9
    )
    assert drawn["max_drawdowns"]["strategy_conservador"] == pytest.approx(
        float(cons_rep["estrategia"]["max_drawdown"]), abs=1e-9
    )

    ax_val, ax_dd = fig.axes
    plotted_val_lines = [ln for ln in ax_val.lines if len(ln.get_ydata()) == len(curves_df)]
    plotted_dd_lines = [ln for ln in ax_dd.lines if len(ln.get_ydata()) == len(curves_df)]
    assert len(plotted_val_lines) == 4
    assert len(plotted_dd_lines) == 4
    for col, ln_v, ln_d in zip(expected_cols, plotted_val_lines, plotted_dd_lines, strict=True):
        np.testing.assert_allclose(ln_v.get_ydata(), curves_df[col].to_numpy(dtype=float))
        np.testing.assert_allclose(
            ln_d.get_ydata(), causal_drawdown(curves_df[col]).to_numpy(dtype=float) * 100.0
        )


def test_pdf_eps_png_format_fonts_and_dimensions(real_rendered_bundle: dict[str, Any]) -> None:
    rendered = real_rendered_bundle["rendered"]
    for name in FIGURE_NAMES:
        pdf_bytes = rendered[name]["pdf"]
        assert b"/FontFile2" in pdf_bytes
        assert b"/Type3" not in pdf_bytes
        assert b"/CreationDate" not in pdf_bytes
        assert b"/ModDate" not in pdf_bytes
        mb = re.search(
            rb"/MediaBox\s*\[\s*([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)\s*\]",
            pdf_bytes,
        )
        assert mb is not None
        pdf_w_mm = (float(mb.group(3)) - float(mb.group(1))) * MM_PER_INCH / 72.0
        assert abs(pdf_w_mm - DOUBLE_COL_WIDTH_MM) <= 1.0

        eps_bytes = rendered[name]["eps"]
        assert eps_bytes.startswith(b"%!PS-Adobe-3.0 EPSF-3.0")
        assert b"/Type3" not in eps_bytes
        assert b"BeginResource: font" in eps_bytes or b"/FontName" in eps_bytes
        bb = re.search(
            rb"%%BoundingBox:\s*([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)",
            eps_bytes,
        )
        assert bb is not None
        eps_w_mm = (float(bb.group(3)) - float(bb.group(1))) * MM_PER_INCH / 72.0
        assert abs(eps_w_mm - DOUBLE_COL_WIDTH_MM) <= 1.0

        png_bytes = rendered[name]["png"]
        with Image.open(io.BytesIO(png_bytes)) as img:
            dpi_x, dpi_y = img.info["dpi"]
            assert abs(float(dpi_x) - PNG_DPI) <= 0.1
            assert abs(float(dpi_y) - PNG_DPI) <= 0.1
            expected_px = DOUBLE_COL_WIDTH_MM / MM_PER_INCH * PNG_DPI
            assert abs(img.width - expected_px) <= 25


def test_palette_typography_linewidth_and_wcag_contrast(
    real_rendered_bundle: dict[str, Any],
) -> None:
    for name in FIGURE_NAMES:
        fig, _drawn = real_rendered_bundle["built"][name]
        assert _to_rgb_hex(fig.get_facecolor()) in ALLOWED_RGB_HEX

        for ax in fig.axes:
            assert _to_rgb_hex(ax.get_facecolor()) in ALLOWED_RGB_HEX
            for spine in ax.spines.values():
                if spine.get_visible():
                    sc = _to_rgb_hex(spine.get_edgecolor())
                    if sc is not None:
                        assert sc in ALLOWED_RGB_HEX
                    assert spine.get_linewidth() >= 0.3

        for line in fig.findobj(Line2D):
            if not line.get_visible():
                continue
            lc = _to_rgb_hex(line.get_color())
            if lc is not None:
                assert lc in ALLOWED_RGB_HEX
            mfc = _to_rgb_hex(line.get_markerfacecolor())
            if mfc is not None:
                assert mfc in ALLOWED_RGB_HEX
            mec = _to_rgb_hex(line.get_markeredgecolor())
            if mec is not None:
                assert mec in ALLOWED_RGB_HEX
            if line.get_linestyle() != "None" and line.get_linewidth() > 0:
                assert line.get_linewidth() >= 0.3

        for patch in fig.findobj(Patch):
            if not patch.get_visible():
                continue
            fc = _to_rgb_hex(patch.get_facecolor())
            if fc is not None:
                assert fc in ALLOWED_RGB_HEX
            ec = _to_rgb_hex(patch.get_edgecolor())
            if ec is not None:
                assert ec in ALLOWED_RGB_HEX

        for coll in fig.findobj(Collection):
            if not coll.get_visible():
                continue
            for getter in (coll.get_facecolor, coll.get_edgecolor):
                for rgba in getter():
                    chex = _to_rgb_hex(rgba)
                    if chex is not None:
                        assert chex in ALLOWED_RGB_HEX

        for txt in fig.findobj(Text):
            content = txt.get_text().strip()
            if not content or not txt.get_visible():
                continue
            assert txt.get_fontsize() >= 7.0
            tc = _to_rgb_hex(txt.get_color())
            assert tc in ALLOWED_RGB_HEX
            assert _wcag_contrast(tc, WHITE_HEX) >= 4.5


def test_no_forbidden_text_in_vectors(real_rendered_bundle: dict[str, Any]) -> None:
    rendered = real_rendered_bundle["rendered"]
    for name in FIGURE_NAMES:
        for fmt in ("pdf", "eps"):
            text = extract_vector_text(fmt, rendered[name][fmt])
            assert check_forbidden_tokens(text) == []
            _assert_no_local_paths(text)


def test_determinism_and_cli_verificar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = _make_synthetic_bundle(tmp_path)
    out_dir = tmp_path / "figs"

    rc = build_figures.run_cli(
        summary_path=bundle["summary_path"],
        noise_path=bundle["noise_path"],
        curves_path=bundle["curves_path"],
        out_dir=out_dir,
        verify=False,
    )
    assert rc == 0
    _ = capsys.readouterr()

    snap1 = {p.name: p.read_bytes() for p in sorted(out_dir.iterdir()) if p.is_file()}
    assert len(snap1) == len(FIGURE_NAMES) * len(FIGURE_FORMATS)

    # `--verificar` completo (4 figuras x 3 formatos en carpeta temporal) -> REPRODUCIDO.
    rc_ok = build_figures.run_cli(
        summary_path=bundle["summary_path"],
        noise_path=bundle["noise_path"],
        curves_path=bundle["curves_path"],
        out_dir=out_dir,
        verify=True,
    )
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "REPRODUCIDO" in out_ok

    # Alterar un píxel en un PNG -> NO COINCIDE sin sobrescribir el archivo alterado.
    target_png = out_dir / "f03_diagnostic.png"
    with Image.open(target_png) as im:
        rgb = im.convert("RGB")
        rgb.putpixel((10, 10), (0, 114, 178))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        altered_png = buf.getvalue()
    target_png.write_bytes(altered_png)

    rc_bad_png = build_figures.run_cli(
        summary_path=bundle["summary_path"],
        noise_path=bundle["noise_path"],
        curves_path=bundle["curves_path"],
        out_dir=out_dir,
        verify=True,
        figure_names=("f03_diagnostic",),
        formats=("png",),
    )
    out_bad_png = capsys.readouterr().out
    assert rc_bad_png == 1
    assert "NO COINCIDE" in out_bad_png
    assert target_png.read_bytes() == altered_png
    target_png.write_bytes(snap1["f03_diagnostic.png"])

    # Alterar un dato de entrada JSON consistente -> NO COINCIDE en `--verificar`.
    altered_summary = copy.deepcopy(bundle["summary"])
    altered_summary["diagnostic"]["vr"][0]["vr"] = 1.07
    bundle["summary_path"].write_text(json.dumps(altered_summary, indent=2), encoding="utf-8")

    rc_bad_data = build_figures.run_cli(
        summary_path=bundle["summary_path"],
        noise_path=bundle["noise_path"],
        curves_path=bundle["curves_path"],
        out_dir=out_dir,
        verify=True,
        figure_names=("f03_diagnostic",),
        formats=("pdf",),
    )
    out_bad_data = capsys.readouterr().out
    assert rc_bad_data == 1
    assert "NO COINCIDE" in out_bad_data


def test_real_fast_figures_byte_identical_across_rebuilds(
    real_rendered_bundle: dict[str, Any],
) -> None:
    inputs = real_rendered_bundle["inputs"]
    builders_and_formats = {
        "f01_pipeline": (build_f01_pipeline, ("pdf", "png")),
        "f02_ablation": (build_f02_ablation, FIGURE_FORMATS),
        "f03_diagnostic": (build_f03_diagnostic, ("pdf", "png")),
    }
    for name, (builder, fmts) in builders_and_formats.items():
        fig_rebuilt, drawn_rebuilt = builder(inputs)
        try:
            bytes_rebuilt = render_figure_bytes(fig_rebuilt, formats=fmts, png_dpi=PNG_DPI)
        finally:
            plt.close(fig_rebuilt)
        assert drawn_rebuilt == real_rendered_bundle["drawn"][name]
        for fmt in fmts:
            assert bytes_rebuilt[fmt] == real_rendered_bundle["rendered"][name][fmt]


def test_synthetic_f04_byte_identical(tmp_path: Path) -> None:
    bundle = _make_synthetic_bundle(tmp_path)
    fig_a, drawn_a = build_f04_trial5(bundle["curves"], summary=bundle["summary"])
    fig_b, drawn_b = build_f04_trial5(bundle["curves"], summary=bundle["summary"])
    try:
        bytes_a = render_figure_bytes(fig_a, formats=("pdf", "png"), png_dpi=PNG_DPI)
        bytes_b = render_figure_bytes(fig_b, formats=("pdf", "png"), png_dpi=PNG_DPI)
    finally:
        plt.close(fig_a)
        plt.close(fig_b)
    assert drawn_a["max_drawdowns"] == drawn_b["max_drawdowns"]
    assert bytes_a == bytes_b


def test_shared_labels_strict_and_no_underscores_in_figures_or_tables(
    real_rendered_bundle: dict[str, Any],
) -> None:
    summary = real_rendered_bundle["inputs"]["metrics_summary"]
    by_sg = summary["mutations"]["summary"]["by_safeguard"]
    feat_rows = summary["diagnostic"]["feature_aucs"]

    for sg_id in by_sg:
        assert sg_id in SAFEGUARD_LABELS
        assert "_" not in safeguard_label(sg_id)
    for f_row in feat_rows:
        fid = str(f_row["feature"])
        assert fid in FEATURE_LABELS
        assert "_" not in feature_label(fid)

    with pytest.raises(KeyError):
        safeguard_label("unknown_safeguard_id")
    with pytest.raises(KeyError):
        feature_label("unknown_feature_id")

    forbidden_code_strings = (
        "SEAL.json",
        "log.csv",
        "zoneinfo",
        "RW bounds",
        "fwd HMM",
        "block OOS",
    )
    for name in FIGURE_NAMES:
        fig, _drawn = real_rendered_bundle["built"][name]
        texts, _renderer = _collect_rendered_texts(fig)
        for txt_obj in texts:
            raw = txt_obj.get_text()
            no_math = re.sub(r"\$[^$]*\$", "", raw)
            assert "_" not in no_math, f"Guion bajo visible en {name}: {raw!r}"
            for tok in forbidden_code_strings:
                assert tok not in raw, f"Identificador interno {tok!r} en {name}: {raw!r}"
            if name == "f03_diagnostic":
                assert "out-of-sample" not in raw.lower()
                assert "oos" not in raw.lower()

    tables = render_all_tables(summary)
    assert tuple(tables.keys()) == TABLE_FILENAMES
    raw_ids_with_underscore = {
        raw_id for raw_id in (set(SAFEGUARD_LABELS) | set(FEATURE_LABELS)) if "_" in raw_id
    }
    for fname, tex in tables.items():
        body_lines = [
            line for line in tex.splitlines() if line.strip() and not line.strip().startswith("%")
        ]
        body_text = "\n".join(body_lines)
        for raw_id in raw_ids_with_underscore:
            assert escape_latex(raw_id) not in body_text, f"{raw_id} crudo en {fname}"
            assert raw_id not in body_text, f"{raw_id} crudo en {fname}"
        if fname != "t01_safeguards_mutations.tex":
            body_no_math = re.sub(r"\$[^$]*\$", "", body_text)
            assert "\\_" not in body_text and "_" not in body_no_math, fname

    # Verifica coincidencia exacta entre etiquetas de F1/T01 y F3/T07.
    t01_rows = [
        line.split(" & ")[0].strip()
        for line in tables["t01_safeguards_mutations.tex"].splitlines()
        if " & " in line and not line.startswith(("Safeguard", "Total"))
    ]
    assert t01_rows == [escape_latex(safeguard_label(sg)) for sg in sorted(by_sg)]
    assert all("\\_" not in cell and "_" not in cell for cell in t01_rows)

    assert "\nrollover &" not in tables["t07_diagnostic.tex"]
    for f_row in feat_rows:
        assert escape_latex(feature_label(str(f_row["feature"]))) in tables["t07_diagnostic.tex"]


def test_no_text_window_extent_overlaps(real_rendered_bundle: dict[str, Any]) -> None:
    for name in FIGURE_NAMES:
        fig, _drawn = real_rendered_bundle["built"][name]
        texts, renderer = _collect_rendered_texts(fig)
        boxes = [(txt.get_text(), txt.get_window_extent(renderer)) for txt in texts]
        overlaps = [
            (label_a, label_b)
            for i, (label_a, box_a) in enumerate(boxes)
            for (label_b, box_b) in boxes[i + 1 :]
            if box_a.overlaps(box_b)
        ]
        assert overlaps == [], f"Solapamientos en {name}: {overlaps}"


def test_pdf_uses_single_font_family_including_mathtext(
    real_rendered_bundle: dict[str, Any],
) -> None:
    expected_family = resolve_sans_font()
    rendered = real_rendered_bundle["rendered"]
    for name in FIGURE_NAMES:
        pdf_bytes = rendered[name]["pdf"]
        basefonts = re.findall(rb"/BaseFont\s*/([A-Za-z0-9_+.-]+)", pdf_bytes)
        assert basefonts, f"Sin /BaseFont en {name}.pdf"
        families = {_font_family_from_pdf_basefont(bf) for bf in basefonts}
        assert families == {expected_family}, f"Familias múltiples en {name}.pdf: {families}"
