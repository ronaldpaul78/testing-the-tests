"""Generación determinista y accesible de las figuras vectoriales F1–F4 del artículo.

Todas las cifras, barras, curvas y recuentos provienen exclusivamente de:
- ``paper/metrics_summary.json``
- ``paper/data/ablation_noise_floor.json``
- ``paper/data/trial5_curves.csv``

Características de publicación (*Computational Management Science*, Springer):
- Ancho de doble columna: 174 mm (una columna declarada: 84 mm).
- Paleta Okabe–Ito única, siempre acompañada de marcadores o trazos distintos.
- Tipografía sin serifa única (``Arial`` si está instalada, si no ``DejaVu Sans``),
  tamaño base 8 pt (mínimo 7 pt), grosor mínimo de línea >= 0.3 pt y contraste >= 4.5:1.
- Fuentes TrueType incrustadas (``pdf.fonttype = 42``, ``ps.fonttype = 42``) y salidas
  ``.pdf``, ``.eps`` y ``.png`` (600 DPI) deterministas byte a byte.
"""

from __future__ import annotations

import dataclasses
import io
import os
import re
import tempfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedFormatter, FixedLocator

from gold_quant_bot.paper.labels import feature_label, safeguard_label
from gold_quant_bot.paper.latex_tables import (
    load_json_mapping,
    load_metrics_summary,
)

MM_PER_INCH: float = 25.4
SINGLE_COL_WIDTH_MM: float = 84.0
DOUBLE_COL_WIDTH_MM: float = 174.0
DOUBLE_COL_WIDTH_IN: float = DOUBLE_COL_WIDTH_MM / MM_PER_INCH
PNG_DPI: int = 600
SOURCE_DATE_EPOCH_FIXED: str = "1700000000"
EPS_FIXED_CREATION_DATE: str = "%%CreationDate: 1970-01-01T00:00:00Z"

FIGURE_NAMES: tuple[str, ...] = (
    "f01_pipeline",
    "f02_ablation",
    "f03_diagnostic",
    "f04_trial5",
)
FIGURE_FORMATS: tuple[str, ...] = ("pdf", "eps", "png")

# Paleta Okabe-Ito definida una sola vez (el color nunca es el único canal visual).
OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
}
OKABE_ITO_CYCLE: tuple[str, ...] = (
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["yellow"],
    OKABE_ITO["black"],
)
WHITE_HEX: str = "#FFFFFF"

# Salvaguardas del catálogo excluidas de F1 por no pertenecer al pipeline de evaluación.
EXCLUDED_PIPELINE_SAFEGUARDS: tuple[str, ...] = (
    "ablation_correctness",
    "noise_floor_correctness",
    "risk_controls",
)

# Orden fijo de filas en F2: camino acumulado (R0..R6) y leave-one-out (L-K..L-C).
F2_ROW_ORDER: tuple[str, ...] = (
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
)


@dataclasses.dataclass(frozen=True)
class PaperStyle:
    """Configuración única de tipografía, tamaños y determinismo editorial."""

    single_col_mm: float = SINGLE_COL_WIDTH_MM
    double_col_mm: float = DOUBLE_COL_WIDTH_MM
    base_font_pt: float = 8.0
    min_font_pt: float = 7.0
    min_linewidth_pt: float = 0.3
    png_dpi: int = PNG_DPI
    sans_priority: tuple[str, ...] = ("Arial", "DejaVu Sans")
    mathtext_fontset: str = "custom"
    svg_hashsalt: str = "gold_quant_bot_paper"


DEFAULT_STYLE = PaperStyle()


def resolve_sans_font(priority: Sequence[str] = DEFAULT_STYLE.sans_priority) -> str:
    """Devuelve ``Arial`` si está disponible en Matplotlib; si no, ``DejaVu Sans``."""
    installed = {entry.name for entry in fm.fontManager.ttflist}
    for candidate in priority:
        if candidate in installed:
            return candidate
    return "DejaVu Sans"


def build_rc_params(style: PaperStyle = DEFAULT_STYLE) -> dict[str, Any]:
    """Construye los parámetros ``rcParams`` comunes y deterministas para todas las figuras."""
    primary_font = resolve_sans_font(style.sans_priority)
    sans_list = [primary_font, *[f for f in style.sans_priority if f != primary_font]]
    if "DejaVu Sans" not in sans_list:
        sans_list.append("DejaVu Sans")
    return {
        "font.family": "sans-serif",
        "font.sans-serif": sans_list,
        "mathtext.fontset": style.mathtext_fontset,
        "mathtext.rm": primary_font,
        "mathtext.sf": primary_font,
        "mathtext.tt": primary_font,
        "mathtext.cal": f"{primary_font}:italic",
        "mathtext.it": f"{primary_font}:italic",
        "mathtext.bf": f"{primary_font}:bold",
        "mathtext.bfit": f"{primary_font}:italic:bold",
        "mathtext.fallback": None,
        "font.size": style.base_font_pt,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.framealpha": 1.0,
        "legend.facecolor": WHITE_HEX,
        "legend.edgecolor": OKABE_ITO["black"],
        "axes.edgecolor": OKABE_ITO["black"],
        "axes.prop_cycle": cycler(color=OKABE_ITO_CYCLE),
        "axes.labelcolor": OKABE_ITO["black"],
        "text.color": OKABE_ITO["black"],
        "xtick.color": OKABE_ITO["black"],
        "ytick.color": OKABE_ITO["black"],
        "grid.color": OKABE_ITO["black"],
        "grid.linewidth": 0.35,
        "axes.linewidth": 0.6,
        "lines.color": OKABE_ITO["blue"],
        "lines.linewidth": 1.1,
        "patch.facecolor": OKABE_ITO["blue"],
        "patch.edgecolor": OKABE_ITO["black"],
        "patch.linewidth": 0.8,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "axes.unicode_minus": True,
        "figure.facecolor": WHITE_HEX,
        "axes.facecolor": WHITE_HEX,
        "savefig.facecolor": WHITE_HEX,
        "savefig.edgecolor": WHITE_HEX,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.hashsalt": style.svg_hashsalt,
    }


def apply_paper_style(style: PaperStyle = DEFAULT_STYLE) -> dict[str, Any]:
    """Aplica globalmente el estilo editorial único y devuelve los parámetros activos."""
    params = build_rc_params(style)
    matplotlib.rcParams.update(params)
    return params


@contextmanager
def paper_style_context(style: PaperStyle = DEFAULT_STYLE) -> Iterator[dict[str, Any]]:
    """Aplica temporalmente el estilo editorial sin contaminar pruebas externas."""
    params = build_rc_params(style)
    with plt.rc_context(params):
        yield params


def load_figure_inputs(
    *,
    metrics_summary_path: Path = Path("paper/metrics_summary.json"),
    noise_floor_path: Path = Path("paper/data/ablation_noise_floor.json"),
    curves_csv_path: Path = Path("paper/data/trial5_curves.csv"),
) -> dict[str, Any]:
    """Carga las tres fuentes permitidas reutilizando el lector JSON de ``latex_tables``."""
    summary = load_metrics_summary(metrics_summary_path)
    noise_floor = load_json_mapping(noise_floor_path)
    csv_resolved = Path(curves_csv_path)
    if not csv_resolved.is_file():
        raise FileNotFoundError(f"Falta archivo de curvas: {csv_resolved}")
    curves = pd.read_csv(csv_resolved, index_col="timestamp_utc")
    curves.index = pd.DatetimeIndex(curves.index, tz="UTC")
    curves.index.name = "timestamp_utc"
    return {
        "metrics_summary": summary,
        "noise_floor": noise_floor,
        "trial5_curves": curves,
    }


def _unwrap_summary(data: Mapping[str, Any]) -> Mapping[str, Any]:
    return data["metrics_summary"] if "metrics_summary" in data else data


def causal_drawdown(curve: pd.Series) -> pd.Series:
    """Calcula el drawdown causal ``valor / máximo acumulado - 1`` paso a paso."""
    values = pd.to_numeric(curve, errors="raise").astype(float)
    running_peak = values.cummax()
    return values / running_peak - 1.0


def render_figure_bytes(
    fig: Figure,
    *,
    formats: Sequence[str] = FIGURE_FORMATS,
    png_dpi: int = PNG_DPI,
) -> dict[str, bytes]:
    """Serializa la figura en ``.pdf``, ``.eps`` y ``.png`` de forma determinista byte a byte."""
    outputs: dict[str, bytes] = {}
    with paper_style_context():
        for fmt in formats:
            buf = io.BytesIO()
            if fmt == "pdf":
                fig.savefig(
                    buf,
                    format="pdf",
                    metadata={"CreationDate": None, "ModDate": None},
                )
                outputs["pdf"] = buf.getvalue()
            elif fmt == "eps":
                prev_epoch = os.environ.get("SOURCE_DATE_EPOCH")
                os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH_FIXED
                try:
                    fig.savefig(buf, format="eps")
                finally:
                    if prev_epoch is None:
                        os.environ.pop("SOURCE_DATE_EPOCH", None)
                    else:
                        os.environ["SOURCE_DATE_EPOCH"] = prev_epoch
                raw_eps = buf.getvalue().decode("latin1")
                normalized_eps = re.sub(
                    r"^%%CreationDate:.*$",
                    EPS_FIXED_CREATION_DATE,
                    raw_eps,
                    count=1,
                    flags=re.MULTILINE,
                )
                outputs["eps"] = normalized_eps.encode("latin1")
            elif fmt == "png":
                fig.savefig(
                    buf,
                    format="png",
                    dpi=png_dpi,
                    metadata={"Software": None},
                )
                outputs["png"] = buf.getvalue()
            else:
                raise ValueError(f"Formato de figura no soportado: {fmt!r}")
    return outputs


# --- F1: Arquitectura del pipeline anti-fuga -------------------------------------

_F1_STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "number": 1,
        "title": "[1] Data & Hold-out",
        "subtitle": "MT5 data, ETFs,\nsealed hold-out",
        "safeguards": ("data_forensics", "sealed_holdout"),
        "color_key": "reddish_purple",
        "row": 0,
        "col": 0,
    },
    {
        "number": 2,
        "title": "[2] Causal Features",
        "subtitle": "Kalman filter, forward-\nonly HMM, IANA sessions",
        "safeguards": ("forward_only_hmm", "zoneinfo_sessions"),
        "color_key": "blue",
        "row": 0,
        "col": 1,
    },
    {
        "number": 3,
        "title": "[3] CUSUM & Signal",
        "subtitle": "Causal threshold,\nlagged side, TSMOM",
        "safeguards": ("signal_spec",),
        "color_key": "blue",
        "row": 0,
        "col": 2,
    },
    {
        "number": 4,
        "title": "[4] Triple-Barrier",
        "subtitle": "Next-open entry,\nconservative fills",
        "safeguards": ("conservative_fills",),
        "color_key": "bluish_green",
        "row": 0,
        "col": 3,
    },
    {
        "number": 5,
        "title": "[5] Purged WF CV",
        "subtitle": "Embargo >= vertical\nbarrier",
        "safeguards": ("purged_cv",),
        "color_key": "bluish_green",
        "row": 1,
        "col": 0,
    },
    {
        "number": 6,
        "title": "[6] Meta-Model",
        "subtitle": "P(profitable) per\nwalk-forward block",
        "safeguards": (),
        "color_key": "bluish_green",
        "row": 1,
        "col": 1,
    },
    {
        "number": 7,
        "title": "[7] Execution & Costs",
        "subtitle": "Next-open execution,\nspread, swap, tax",
        "safeguards": ("next_open_execution", "one_position", "realistic_costs", "tax_asymmetry"),
        "color_key": "bluish_green",
        "row": 1,
        "col": 2,
    },
    {
        "number": 8,
        "title": "[8] Registry & DSR",
        "subtitle": "Append-only trial\nregistry & criteria",
        "safeguards": ("trial_registry_dsr", "acceptance_criteria"),
        "color_key": "reddish_purple",
        "row": 1,
        "col": 3,
    },
)


def _format_safeguard_label(sg: str, sg_entry: Mapping[str, Any]) -> str:
    label = safeguard_label(sg)
    killed = int(sg_entry["killed"])
    applicable = int(sg_entry["non_equivalent_total"])
    eq = int(sg_entry.get("equivalent", 0))
    base = f"{label}: {killed}/{applicable}"
    if eq > 0:
        return f"{base}\n(+{eq} eq.)"
    return base


def build_f01_pipeline(data: Mapping[str, Any]) -> tuple[Figure, dict[str, Any]]:
    """Construye F1 (``f01_pipeline``): diagrama de flujo anti-fuga y mutantes detectados."""
    summary = _unwrap_summary(data)
    by_sg = summary["mutations"]["summary"]["by_safeguard"]

    missing = [
        sg
        for spec in _F1_STAGE_SPECS
        for sg in spec["safeguards"]
        if sg not in by_sg
    ]
    if "truncation_invariance" not in by_sg:
        missing.append("truncation_invariance")
    if missing:
        raise KeyError(f"Faltan salvaguardas en by_safeguard: {sorted(set(missing))}")

    trunc_entry = by_sg["truncation_invariance"]
    trunc_info = {
        "safeguard": "truncation_invariance",
        "killed": int(trunc_entry["killed"]),
        "non_equivalent_total": int(trunc_entry["non_equivalent_total"]),
        "equivalent": int(trunc_entry.get("equivalent", 0)),
    }

    with paper_style_context():
        fig_w = DOUBLE_COL_WIDTH_IN
        fig_h = 102.0 / MM_PER_INCH
        fig = plt.figure(figsize=(fig_w, fig_h))
        ax = fig.add_axes((0.01, 0.02, 0.98, 0.96))
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 64.0)
        ax.axis("off")

        box_w = 17.6
        box_h = 13.8
        col_x = (1.0, 21.8, 42.6, 63.4)
        row_y = (45.2, 15.8)

        stage_records: list[dict[str, Any]] = []
        centers: dict[int, tuple[float, float]] = {}

        for spec in _F1_STAGE_SPECS:
            x0 = col_x[spec["col"]]
            y0 = row_y[spec["row"]]
            centers[spec["number"]] = (x0 + box_w / 2.0, y0 + box_h / 2.0)

            box = FancyBboxPatch(
                (x0, y0),
                box_w,
                box_h,
                boxstyle="round,pad=0.4,rounding_size=1.2",
                facecolor=WHITE_HEX,
                edgecolor=OKABE_ITO[spec["color_key"]],
                linewidth=1.1,
                linestyle="-",
                zorder=2,
            )
            ax.add_patch(box)

            ax.text(
                x0 + box_w / 2.0,
                y0 + box_h * 0.72,
                spec["title"],
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=OKABE_ITO["black"],
                zorder=3,
            )
            ax.text(
                x0 + box_w / 2.0,
                y0 + box_h * 0.30,
                spec["subtitle"],
                ha="center",
                va="center",
                fontsize=7.0,
                linespacing=1.16,
                color=OKABE_ITO["black"],
                zorder=3,
            )

            sg_records: list[dict[str, Any]] = []
            sg_lines: list[str] = []
            for sg in spec["safeguards"]:
                entry = by_sg[sg]
                sg_records.append(
                    {
                        "safeguard": sg,
                        "killed": int(entry["killed"]),
                        "non_equivalent_total": int(entry["non_equivalent_total"]),
                        "equivalent": int(entry.get("equivalent", 0)),
                    }
                )
                sg_lines.append(_format_safeguard_label(sg, entry))

            if sg_lines:
                ax.text(
                    x0 + box_w / 2.0,
                    y0 - 1.3,
                    "\n".join(sg_lines),
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    linespacing=1.22,
                    color=OKABE_ITO["black"],
                    zorder=3,
                )
            else:
                ax.text(
                    x0 + box_w / 2.0,
                    y0 - 1.3,
                    "protected by [2] & [5]",
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    style="italic",
                    color=OKABE_ITO["black"],
                    zorder=3,
                )

            stage_records.append(
                {
                    "number": spec["number"],
                    "title": spec["title"],
                    "safeguards": sg_records,
                }
            )

        # Conectores direccionales 1->2->3->4, bajada limpia 4->5 y 5->6->7->8.
        arrow_kw: dict[str, Any] = {
            "arrowstyle": "-|>",
            "mutation_scale": 9.0,
            "linewidth": 0.9,
            "color": OKABE_ITO["black"],
            "zorder": 1,
        }
        for src_idx in (1, 2, 3, 5, 6, 7):
            sx, sy = centers[src_idx]
            tx, ty = centers[src_idx + 1]
            ax.add_patch(
                FancyArrowPatch(
                    (sx + box_w / 2.0 + 0.5, sy),
                    (tx - box_w / 2.0 - 0.5, ty),
                    **arrow_kw,
                )
            )

        # Conector escalonado etapa 4 -> etapa 5 por la zona abierta entre filas.
        x4_end = col_x[3] + box_w / 2.0
        y4_bot = row_y[0] - 5.2
        x5_in = col_x[0] + box_w / 2.0
        y5_top = row_y[1] + box_h + 0.6
        mid_y = 33.8
        ax.plot(
            [x4_end, x4_end, x5_in],
            [y4_bot, mid_y, mid_y],
            color=OKABE_ITO["black"],
            linewidth=0.9,
            zorder=1,
        )
        ax.add_patch(
            FancyArrowPatch(
                (x5_in, mid_y),
                (x5_in, y5_top),
                **arrow_kw,
            )
        )

        # Banda lateral derecha de invariancia por truncamiento (sin alpha < 1 para EPS).
        band_x0 = 83.6
        band_w = 15.2
        band_y0 = 4.0
        band_h = 56.0
        band = FancyBboxPatch(
            (band_x0, band_y0),
            band_w,
            band_h,
            boxstyle="round,pad=0.4,rounding_size=1.2",
            facecolor=WHITE_HEX,
            edgecolor=OKABE_ITO["vermilion"],
            linewidth=1.1,
            linestyle="--",
            zorder=2,
        )
        ax.add_patch(band)

        trunc_label = safeguard_label("truncation_invariance")
        trunc_txt = (
            "Truncation invariance\n"
            "test (stages [2]–[5]):\n\n"
            "$f(X_{[:t]}) = f(X)_{[:t]}$\n"
            "applied to every\n"
            "feature\n\n"
            f"{trunc_label}:\n"
            f"{trunc_info['killed']}/{trunc_info['non_equivalent_total']} killed"
        )
        ax.text(
            band_x0 + band_w / 2.0,
            band_y0 + band_h * 0.50,
            trunc_txt,
            ha="center",
            va="center",
            fontsize=7.0,
            linespacing=1.28,
            color=OKABE_ITO["black"],
            zorder=3,
        )

    drawn_data: dict[str, Any] = {
        "stages": stage_records,
        "included_safeguards": [
            sg["safeguard"] for st in stage_records for sg in st["safeguards"]
        ]
        + ["truncation_invariance"],
        "excluded_safeguards": list(EXCLUDED_PIPELINE_SAFEGUARDS),
        "truncation_invariance": trunc_info,
    }
    return fig, drawn_data


# --- F2: Degradación con referencia de ruido (eje partido) ----------------------


def _draw_break_slashes(ax_left: Axes, ax_right: Axes) -> None:
    d_x = 0.018
    d_y = 0.025
    kwargs = {"color": OKABE_ITO["black"], "linewidth": 0.8, "clip_on": False}
    ax_left.plot((1.0 - d_x, 1.0 + d_x), (-d_y, +d_y), transform=ax_left.transAxes, **kwargs)
    ax_right.plot((-d_x, +d_x), (-d_y, +d_y), transform=ax_right.transAxes, **kwargs)


def _configure_broken_pair(ax_left: Axes, ax_right: Axes, *, show_left_ticks: bool) -> None:
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.tick_params(axis="y", left=False, labelleft=False)
    if not show_left_ticks:
        ax_left.tick_params(axis="y", left=False, labelleft=False)
    _draw_break_slashes(ax_left, ax_right)


def build_f02_ablation(
    data: Mapping[str, Any],
    noise_floor: Mapping[str, Any] | None = None,
) -> tuple[Figure, dict[str, Any]]:
    """Construye F2 (``f02_ablation``): Sharpe y AUC de ablación con rango 5–95% de 20 semillas."""
    summary = _unwrap_summary(data)
    nf_obj = (
        noise_floor
        if noise_floor is not None
        else data.get("noise_floor", summary.get("noise_floor"))
    )
    if nf_obj is None:
        raise KeyError("Se requiere `noise_floor` para construir F2")

    abl_rows = {str(r["id"]): r for r in summary["ablation"]["rows"]}
    nf_summary = nf_obj["summary"]

    # Verificar semilla 0 si `runs` está presente en ablation_noise_floor.json.
    seed0_by_id: dict[str, Mapping[str, Any]] = {}
    if "runs" in nf_obj:
        for run in nf_obj["runs"]:
            if int(run["seed"]) == 0:
                seed0_by_id[str(run["id"])] = run

    y_coords: dict[str, float] = {}
    for idx, rid in enumerate(F2_ROW_ORDER):
        # Grupo acumulado R0..R6 arriba (y = 12.2 .. 6.2), grupo LOO abajo (y = 4.8 .. 0.8).
        y_coords[rid] = (12.2 - idx) if idx < 7 else (11.8 - idx)

    drawn_rows: list[dict[str, Any]] = []
    for rid in F2_ROW_ORDER:
        row_abl = abl_rows[rid]
        sr_nf = nf_summary[rid]["sharpe_annualized"]
        auc_nf = nf_summary[rid]["auc_oos"]
        sr_s0 = float(row_abl["sharpe_annualized"])
        auc_s0 = float(row_abl["auc_oos"])
        if rid in seed0_by_id:
            s0_run = seed0_by_id[rid]
            if not np.isclose(sr_s0, float(s0_run["sharpe_annualized"]), rtol=1e-9, atol=1e-9):
                raise ValueError(f"Semilla 0 de {rid} difiere en Sharpe entre fuentes")
            if not np.isclose(auc_s0, float(s0_run["auc_oos"]), rtol=1e-9, atol=1e-9):
                raise ValueError(f"Semilla 0 de {rid} difiere en AUC entre fuentes")

        drawn_rows.append(
            {
                "id": rid,
                "y": y_coords[rid],
                "sharpe": {
                    "seed0": sr_s0,
                    "mean": float(sr_nf["metric"]["mean"]),
                    "q05": float(sr_nf["metric"]["q05"]),
                    "q95": float(sr_nf["metric"]["q95"]),
                    "distinguishable": sr_nf["distinguishable"],
                },
                "auc": {
                    "seed0": auc_s0,
                    "mean": float(auc_nf["metric"]["mean"]),
                    "q05": float(auc_nf["metric"]["q05"]),
                    "q95": float(auc_nf["metric"]["q95"]),
                    "distinguishable": auc_nf["distinguishable"],
                },
            }
        )

    sr_split = (0.90, 7.10)
    auc_split = (0.530, 0.757)

    with paper_style_context():
        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH_IN, 108.0 / MM_PER_INCH))
        outer = fig.add_gridspec(1, 2, wspace=0.14, left=0.10, right=0.985, bottom=0.11, top=0.82)
        gs_a = outer[0].subgridspec(1, 2, width_ratios=[2.5, 1.0], wspace=0.12)
        gs_b = outer[1].subgridspec(1, 2, width_ratios=[2.5, 1.0], wspace=0.12)

        ax_al = fig.add_subplot(gs_a[0])
        ax_ar = fig.add_subplot(gs_a[1], sharey=ax_al)
        ax_bl = fig.add_subplot(gs_b[0], sharey=ax_al)
        ax_br = fig.add_subplot(gs_b[1], sharey=ax_al)

        _configure_broken_pair(ax_al, ax_ar, show_left_ticks=True)
        _configure_broken_pair(ax_bl, ax_br, show_left_ticks=False)

        ax_al.set_xlim(0.0, sr_split[0])
        ax_ar.set_xlim(sr_split[1], 8.15)
        ax_bl.set_xlim(0.495, auc_split[0])
        ax_br.set_xlim(auc_split[1], 0.778)

        ax_al.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax_ar.set_xticks([7.2, 7.6, 8.0])
        ax_bl.set_xticks([0.50, 0.51, 0.52])
        ax_br.set_xticks([0.76, 0.77])

        y_vals = [r["y"] for r in drawn_rows]
        y_labels = ["R6 (ref.)" if r["id"] == "R6" else r["id"] for r in drawn_rows]
        ax_al.set_yticks(y_vals)
        ax_al.set_yticklabels(y_labels)
        for tick in ax_al.get_yticklabels():
            if tick.get_text() == "R6 (ref.)":
                tick.set_fontweight("bold")
        ax_al.set_ylim(0.1, 12.9)

        y_r6 = y_coords["R6"]
        for ax in (ax_al, ax_ar, ax_bl, ax_br):
            ax.axhline(
                y_r6 - 0.42,
                color=OKABE_ITO["sky_blue"],
                linestyle="--",
                linewidth=0.75,
                zorder=1,
            )
            ax.axhline(
                y_r6 + 0.42,
                color=OKABE_ITO["sky_blue"],
                linestyle="--",
                linewidth=0.75,
                zorder=1,
            )
            ax.axhline(5.5, color=OKABE_ITO["black"], linestyle=(0, (3, 3)), linewidth=0.55)
            ax.grid(axis="y", color=OKABE_ITO["black"], linestyle=(0, (1, 5)), linewidth=0.35)

        r6_row = next(r for r in drawn_rows if r["id"] == "R6")
        ax_al.axvline(
            r6_row["sharpe"]["seed0"],
            color=OKABE_ITO["black"],
            linestyle="--",
            linewidth=0.75,
            zorder=1,
        )
        ax_bl.axvline(
            0.50,
            color=OKABE_ITO["black"],
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )

        for row in drawn_rows:
            y = row["y"]
            for metric_key, ax_l, ax_r, split_lo in (
                ("sharpe", ax_al, ax_ar, sr_split[0]),
                ("auc", ax_bl, ax_br, auc_split[0]),
            ):
                m = row[metric_key]
                target_ax = ax_l if m["mean"] <= split_lo else ax_r
                dist = m["distinguishable"] is True

                target_ax.plot(
                    [m["q05"], m["q95"]],
                    [y, y],
                    color=OKABE_ITO["blue"],
                    linewidth=1.8,
                    solid_capstyle="round",
                    zorder=2,
                )
                target_ax.plot(
                    [m["mean"]],
                    [y],
                    color=OKABE_ITO["blue"],
                    marker="D",
                    markersize=4.3,
                    markerfacecolor=OKABE_ITO["blue"] if dist else WHITE_HEX,
                    markeredgecolor=OKABE_ITO["blue"],
                    markeredgewidth=0.9,
                    linestyle="none",
                    zorder=4,
                )
                target_ax.plot(
                    [m["seed0"]],
                    [y],
                    color=OKABE_ITO["vermilion"],
                    marker="o",
                    markersize=4.1,
                    markerfacecolor=OKABE_ITO["vermilion"] if dist else WHITE_HEX,
                    markeredgecolor=OKABE_ITO["vermilion"],
                    markeredgewidth=0.9,
                    linestyle="none",
                    zorder=5,
                )

        # Etiquetas de panel y ejes centradas por par de subejes.
        pos_al = ax_al.get_position()
        pos_ar = ax_ar.get_position()
        pos_bl = ax_bl.get_position()
        pos_br = ax_br.get_position()
        mid_a = 0.5 * (pos_al.x0 + pos_ar.x1)
        mid_b = 0.5 * (pos_bl.x0 + pos_br.x1)

        fig.text(
            pos_al.x0,
            0.845,
            "(a)",
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
        fig.text(
            pos_bl.x0,
            0.845,
            "(b)",
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
        fig.text(mid_a, 0.025, "Annualised Sharpe ratio", ha="center", va="bottom", fontsize=8.0)
        fig.text(mid_b, 0.025, "Out-of-sample AUC", ha="center", va="bottom", fontsize=8.0)

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["vermilion"],
                marker="o",
                linestyle="none",
                markersize=4.5,
                markerfacecolor=OKABE_ITO["vermilion"],
                markeredgecolor=OKABE_ITO["vermilion"],
                label="Seed 0 (distinguishable)",
            ),
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["vermilion"],
                marker="o",
                linestyle="none",
                markersize=4.5,
                markerfacecolor=WHITE_HEX,
                markeredgecolor=OKABE_ITO["vermilion"],
                label="Seed 0 (not dist. / ref.)",
            ),
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["blue"],
                marker="D",
                linestyle="none",
                markersize=4.5,
                markerfacecolor=OKABE_ITO["blue"],
                markeredgecolor=OKABE_ITO["blue"],
                label="20-seed mean (distinguishable)",
            ),
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["blue"],
                marker="D",
                linestyle="none",
                markersize=4.5,
                markerfacecolor=WHITE_HEX,
                markeredgecolor=OKABE_ITO["blue"],
                label="20-seed mean (not dist. / ref.)",
            ),
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["blue"],
                linewidth=1.8,
                label="5%–95% range (20 seeds)",
            ),
        ]
        leg = fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.985),
            ncol=3,
            frameon=True,
            facecolor=WHITE_HEX,
            edgecolor=OKABE_ITO["black"],
            handletextpad=0.5,
            columnspacing=1.1,
        )
        leg.get_frame().set_linewidth(0.5)

    drawn_data: dict[str, Any] = {
        "row_order": list(F2_ROW_ORDER),
        "rows": drawn_rows,
        "axis_break": {
            "sharpe": {"left_max": sr_split[0], "right_min": sr_split[1]},
            "auc": {"left_max": auc_split[0], "right_min": auc_split[1]},
        },
        "r6_reference_sharpe_seed0": float(r6_row["sharpe"]["seed0"]),
        "auc_random_line": 0.5,
    }
    return fig, drawn_data


# --- F3: Diagnóstico intradía 2013-2018 -------------------------------------------


def build_f03_diagnostic(data: Mapping[str, Any]) -> tuple[Figure, dict[str, Any]]:
    """Construye F3 (``f03_diagnostic``): ratio de varianzas con eje secundario z y AUC."""
    summary = _unwrap_summary(data)
    diag = summary["diagnostic"]
    vr_rows = [
        {"k": int(row["k"]), "vr": float(row["vr"]), "z": float(row["z"])}
        for row in diag["vr"]
    ]
    auc_rows = sorted(
        [
            {
                "feature": str(row["feature"]),
                "auc": float(row["auc"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "significant": bool(row["significant"]),
            }
            for row in diag["feature_aucs"]
        ],
        key=lambda r: (r["auc"], r["feature"]),
    )

    k_vals = [r["k"] for r in vr_rows]
    vr_vals = [r["vr"] for r in vr_rows]
    z_vals = [r["z"] for r in vr_rows]

    with paper_style_context():
        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH_IN, 92.0 / MM_PER_INCH))
        gs_a = fig.add_gridspec(1, 1, left=0.080, right=0.415, bottom=0.17, top=0.88)
        gs_b = fig.add_gridspec(1, 1, left=0.750, right=0.985, bottom=0.17, top=0.88)

        # Panel (a): Variance ratio + eje secundario z alineado (VR=1.0 <-> z=0.0).
        ax_a = fig.add_subplot(gs_a[0])
        ax_a.spines["top"].set_visible(False)
        ax_a.set_xscale("log")
        ax_a.set_xticks(k_vals)
        ax_a.get_xaxis().set_major_formatter(FixedFormatter([str(k) for k in k_vals]))
        ax_a.xaxis.set_minor_locator(FixedLocator([]))
        ax_a.set_xlim(min(k_vals) * 0.78, max(k_vals) * 1.28)

        vr_span = max(0.08, 1.35 * max(abs(v - 1.0) for v in vr_vals))
        z_span = max(2.35, 1.15 * max(abs(z) for z in z_vals))
        ax_a.set_ylim(1.0 - vr_span, 1.0 + vr_span)

        ax_z = ax_a.twinx()
        ax_z.spines["top"].set_visible(False)
        ax_z.set_ylim(-z_span, z_span)

        ax_a.axhline(1.0, color=OKABE_ITO["black"], linestyle="--", linewidth=0.8, zorder=1)
        ax_z.axhline(
            1.96, color=OKABE_ITO["bluish_green"], linestyle="-.", linewidth=0.8, zorder=1
        )
        ax_z.axhline(
            -1.96, color=OKABE_ITO["bluish_green"], linestyle="-.", linewidth=0.8, zorder=1
        )

        line_vr = ax_a.plot(
            k_vals,
            vr_vals,
            color=OKABE_ITO["blue"],
            marker="o",
            markersize=4.2,
            linewidth=1.25,
            label="VR(k) (left axis)",
            zorder=4,
        )[0]
        line_z = ax_z.plot(
            k_vals,
            z_vals,
            color=OKABE_ITO["vermilion"],
            marker="s",
            markersize=4.0,
            linestyle="--",
            linewidth=1.1,
            label="z-stat (right axis)",
            zorder=5,
        )[0]
        bound_handle = Line2D(
            [0],
            [0],
            color=OKABE_ITO["bluish_green"],
            linestyle="-.",
            linewidth=0.8,
            label=r"$\pm 1.96$ (95% random-walk bounds)",
        )

        ax_a.set_xlabel("Horizon $k$ (hours, log scale)")
        ax_a.set_ylabel("Variance ratio VR($k$)")
        ax_z.set_ylabel("Lo–MacKinlay $z$-statistic")
        leg_a = ax_a.legend(
            handles=[line_vr, line_z, bound_handle],
            loc="lower left",
            bbox_to_anchor=(0.015, 0.08),
            fontsize=7.0,
            frameon=True,
            facecolor=WHITE_HEX,
            edgecolor=OKABE_ITO["black"],
        )
        leg_a.get_frame().set_linewidth(0.5)
        ax_a.text(
            -0.16,
            1.04,
            "(a)",
            transform=ax_a.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

        # Panel (b): AUC por feature ordenada ascendentemente con IC 95%.
        ax_b = fig.add_subplot(gs_b[0])
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.axvline(0.5, color=OKABE_ITO["black"], linestyle="--", linewidth=0.8, zorder=1)

        y_pos = np.arange(len(auc_rows), dtype=float)
        for idx, row in enumerate(auc_rows):
            err_lo = row["auc"] - row["ci_low"]
            err_hi = row["ci_high"] - row["auc"]
            is_sig = row["significant"]
            color = OKABE_ITO["vermilion"] if is_sig else OKABE_ITO["blue"]
            marker = "D" if is_sig else "o"
            mfc = OKABE_ITO["vermilion"] if is_sig else WHITE_HEX
            ax_b.errorbar(
                row["auc"],
                y_pos[idx],
                xerr=[[err_lo], [err_hi]],
                fmt=marker,
                markersize=4.2,
                color=color,
                markerfacecolor=mfc,
                markeredgecolor=color,
                ecolor=color,
                elinewidth=1.0,
                capsize=2.0,
                capthick=0.8,
                zorder=3,
            )

        feat_labels = [feature_label(r["feature"]) for r in auc_rows]
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(feat_labels)
        ax_b.set_ylim(-0.7, len(auc_rows) + 2.0)
        min_ci = min(r["ci_low"] for r in auc_rows)
        max_ci = max(r["ci_high"] for r in auc_rows)
        ax_b.set_xlim(min(0.458, min_ci - 0.005), max(0.534, max_ci + 0.005))
        ax_b.set_xlabel("Single-feature AUC, training window\n(95% bootstrap CI)")
        ax_b.grid(axis="y", color=OKABE_ITO["black"], linestyle=(0, (1, 5)), linewidth=0.35)

        leg_b = ax_b.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color=OKABE_ITO["vermilion"],
                    marker="D",
                    linestyle="none",
                    markersize=4.3,
                    markerfacecolor=OKABE_ITO["vermilion"],
                    markeredgecolor=OKABE_ITO["vermilion"],
                    label="95% CI excludes 0.50",
                ),
                Line2D(
                    [0],
                    [0],
                    color=OKABE_ITO["blue"],
                    marker="o",
                    linestyle="none",
                    markersize=4.3,
                    markerfacecolor=WHITE_HEX,
                    markeredgecolor=OKABE_ITO["blue"],
                    label="95% CI includes 0.50",
                ),
            ],
            loc="upper left",
            frameon=True,
            facecolor=WHITE_HEX,
            edgecolor=OKABE_ITO["black"],
        )
        leg_b.get_frame().set_linewidth(0.5)
        ax_b.text(
            -0.24,
            1.04,
            "(b)",
            transform=ax_b.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    drawn_data: dict[str, Any] = {
        "vr": vr_rows,
        "feature_aucs": auc_rows,
        "feature_labels": feat_labels,
        "z_bounds": (-1.96, 1.96),
        "auc_reference": 0.5,
    }
    return fig, drawn_data


# --- F4: Ensayo 5 (curvas de valor y drawdown) -----------------------------------


def build_f04_trial5(
    data: Mapping[str, Any] | pd.DataFrame,
    summary: Mapping[str, Any] | None = None,
) -> tuple[Figure, dict[str, Any]]:
    """Construye F4 (``f04_trial5``): valor en escala logarítmica y drawdown causal."""
    if isinstance(data, pd.DataFrame):
        curves = data.copy()
        summary_obj = summary
    else:
        curves = data["trial5_curves"].copy()
        summary_obj = data.get("metrics_summary", summary)

    curves.index = pd.DatetimeIndex(curves.index, tz="UTC")
    curve_specs: tuple[tuple[str, str, str, str, float], ...] = (
        ("strategy_base", "TSMOM Strategy (base)", OKABE_ITO["blue"], "-", 1.25),
        (
            "strategy_conservador",
            "TSMOM Strategy (conservative)",
            OKABE_ITO["vermilion"],
            "--",
            1.15,
        ),
        (
            "signal_baseline_base",
            "Always-long baseline (base)",
            OKABE_ITO["bluish_green"],
            "-.",
            1.15,
        ),
        (
            "passive_base",
            "Passive 1/N equal-exposure (base)",
            OKABE_ITO["black"],
            ":",
            1.15,
        ),
    )

    drawdowns: dict[str, pd.Series] = {}
    max_drawdowns: dict[str, float] = {}
    for col, _label, _color, _ls, _lw in curve_specs:
        dd = causal_drawdown(curves[col])
        drawdowns[col] = dd
        max_drawdowns[col] = float(abs(dd.min()))

    with paper_style_context():
        fig = plt.figure(figsize=(DOUBLE_COL_WIDTH_IN, 108.0 / MM_PER_INCH))
        gs = fig.add_gridspec(
            2,
            1,
            height_ratios=[1.15, 0.95],
            hspace=0.14,
            left=0.10,
            right=0.98,
            bottom=0.095,
            top=0.845,
        )
        ax_val = fig.add_subplot(gs[0])
        ax_dd = fig.add_subplot(gs[1], sharex=ax_val)

        for ax in (ax_val, ax_dd):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        ax_val.set_yscale("log")
        ax_val.axhline(
            1.0,
            color=OKABE_ITO["black"],
            linestyle=(0, (2, 3)),
            linewidth=0.55,
            zorder=1,
        )
        ax_dd.axhline(
            0.0,
            color=OKABE_ITO["black"],
            linestyle=(0, (2, 3)),
            linewidth=0.55,
            zorder=1,
        )

        x_dates = curves.index
        legend_handles: list[Line2D] = []
        for col, label, color, ls, lw in curve_specs:
            vals = curves[col].to_numpy(dtype=float)
            dd_pct = drawdowns[col].to_numpy(dtype=float) * 100.0
            line_v = ax_val.plot(
                x_dates,
                vals,
                color=color,
                linestyle=ls,
                linewidth=lw,
                label=label,
                zorder=3,
            )[0]
            ax_dd.plot(
                x_dates,
                dd_pct,
                color=color,
                linestyle=ls,
                linewidth=lw,
                zorder=3,
            )
            legend_handles.append(line_v)

        all_vals = np.concatenate([curves[c[0]].to_numpy(dtype=float) for c in curve_specs])
        lo_v = float(np.min(all_vals)) * 0.96
        hi_v = float(np.max(all_vals)) * 1.05
        ax_val.set_ylim(lo_v, hi_v)
        candidate_ticks = [0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0]
        visible_ticks = [t for t in candidate_ticks if lo_v <= t <= hi_v]
        if visible_ticks:
            ax_val.yaxis.set_major_locator(FixedLocator(visible_ticks))
            ax_val.yaxis.set_major_formatter(FixedFormatter([f"{t:.1f}" for t in visible_ticks]))
        ax_val.yaxis.set_minor_locator(FixedLocator([]))

        ax_val.tick_params(axis="x", labelbottom=False)
        ax_val.set_ylabel("Portfolio value (log scale)")
        ax_val.grid(axis="y", color=OKABE_ITO["black"], linestyle=(0, (1, 5)), linewidth=0.35)

        min_dd_pct = min(float(dd.min()) * 100.0 for dd in drawdowns.values())
        ax_dd.set_ylim(min(-22.5, min_dd_pct - 1.5), 1.0)
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.set_xlabel("Date (UTC)")
        ax_dd.xaxis.set_major_locator(mdates.YearLocator())
        ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_dd.grid(axis="y", color=OKABE_ITO["black"], linestyle=(0, (1, 5)), linewidth=0.35)

        ax_val.text(
            -0.09,
            1.02,
            "(a)",
            transform=ax_val.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax_dd.text(
            -0.09,
            1.02,
            "(b)",
            transform=ax_dd.transAxes,
            fontsize=9.0,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

        leg = fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.54, 0.985),
            ncol=2,
            frameon=True,
            facecolor=WHITE_HEX,
            edgecolor=OKABE_ITO["black"],
        )
        leg.get_frame().set_linewidth(0.5)

    summary_max_dd: dict[str, float] | None = None
    if summary_obj is not None:
        sc_base = summary_obj["trial5"]["scenarios"]["base"]["reports"]
        sc_cons = summary_obj["trial5"]["scenarios"]["conservador"]["reports"]
        summary_max_dd = {
            "strategy_base": float(sc_base["estrategia"]["max_drawdown"]),
            "strategy_conservador": float(sc_cons["estrategia"]["max_drawdown"]),
            "signal_baseline_base": float(sc_base["valor_senal"]["max_drawdown"]),
            "passive_base": float(sc_base["pasiva"]["max_drawdown"]),
        }

    drawn_data: dict[str, Any] = {
        "timestamps_utc": [ts.isoformat() for ts in curves.index],
        "curves": {col: curves[col].tolist() for col, *_ in curve_specs},
        "drawdowns": {col: drawdowns[col].tolist() for col, *_ in curve_specs},
        "max_drawdowns": max_drawdowns,
        "summary_max_drawdowns": summary_max_dd,
    }
    return fig, drawn_data


def build_all_figures(
    inputs: Mapping[str, Any],
) -> dict[str, tuple[Figure, dict[str, Any]]]:
    """Construye las cuatro figuras vectoriales F1–F4 a partir de las fuentes cargadas."""
    return {
        "f01_pipeline": build_f01_pipeline(inputs),
        "f02_ablation": build_f02_ablation(inputs),
        "f03_diagnostic": build_f03_diagnostic(inputs),
        "f04_trial5": build_f04_trial5(inputs),
    }


def extract_vector_text(fmt: str, raw: bytes) -> str:
    """Extrae texto legible (incluidos flujos zlib de PDF) para validar texto prohibido."""
    chunks = [raw.decode("latin1", errors="ignore")]
    if fmt == "pdf":
        for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
            payload = match.group(1)
            try:
                decompressed = zlib.decompress(payload)
            except zlib.error:
                continue
            chunks.append(decompressed.decode("latin1", errors="ignore"))
    return "\n".join(chunks)


def check_forbidden_tokens(text: str) -> list[str]:
    """Devuelve coincidencias de ``nan`` o ``None`` como tokens aislados."""
    hits: list[str] = []
    if re.search(r"(?<![A-Za-z0-9_])nan(?![A-Za-z0-9_])", text, flags=re.IGNORECASE):
        hits.append("nan")
    if re.search(r"(?<![A-Za-z0-9_])None(?![A-Za-z0-9_])", text):
        hits.append("None")
    return hits


def write_bytes_atomic(data: bytes, out_path: Path) -> None:
    """Escribe un archivo binario de forma atómica en ``out_path``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_path.parent, prefix=".figures.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
