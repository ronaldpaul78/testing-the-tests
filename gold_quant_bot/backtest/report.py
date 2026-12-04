"""Generación de reportes visuales PNG y HTML autocontenidos sin enlaces externos."""

from __future__ import annotations

import base64
import html
import io
import math
import os
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from gold_quant_bot.backtest.metrics import PerformanceReport, drawdown_series


def _write_bytes_atomic(target_path: Path, data: bytes) -> Path:
    out_path = Path(target_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=f".tmp{out_path.suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def _render_chart_png(equity: pd.Series) -> bytes:
    matplotlib.use("Agg")
    dd = drawdown_series(equity) * 100.0
    peak = np.maximum(1.0, equity.cummax())

    fig = Figure(figsize=(11, 6.5), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    ax_eq, ax_dd = fig.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )

    ax_eq.plot(
        equity.index,
        equity.to_numpy(dtype=float),
        color="#1f6feb",
        linewidth=1.6,
        label="Equity",
    )
    ax_eq.plot(
        peak.index,
        peak.to_numpy(dtype=float),
        color="#6e7781",
        linestyle="--",
        linewidth=0.9,
        alpha=0.8,
        label="Máximo acumulado",
    )
    ax_eq.set_title("Curva de Equity y Drawdown (UTC)", fontsize=12, fontweight="bold")
    ax_eq.set_ylabel("Equity (base 1.0)")
    ax_eq.grid(True, linestyle=":", alpha=0.45)
    ax_eq.legend(loc="upper left", frameon=False)

    dd_vals = dd.to_numpy(dtype=float)
    ax_dd.fill_between(dd.index, dd_vals, 0.0, color="#cf222e", alpha=0.35)
    ax_dd.plot(dd.index, dd_vals, color="#cf222e", linewidth=1.0)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Fecha (UTC)")
    ax_dd.grid(True, linestyle=":", alpha=0.45)
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_dd.tick_params(axis="x", labelrotation=25)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


def _fmt_float(value: float, *, decimals: int = 4, pct: bool = False) -> str:
    if math.isnan(value):
        return "N/A"
    if math.isinf(value):
        return "+inf" if value > 0 else "-inf"
    if pct:
        return f"{value * 100.0:.{decimals}f}%"
    return f"{value:.{decimals}f}"


def _build_html(report: PerformanceReport, png_bytes: bytes) -> str:
    b64_img = base64.b64encode(png_bytes).decode("ascii")
    rec = (
        report.drawdown_recovery_date.isoformat()
        if report.drawdown_recovery_date is not None
        else "Sin recuperación"
    )
    rows: list[tuple[str, str]] = [
        ("Inicio (UTC)", report.start.isoformat()),
        ("Fin (UTC)", report.end.isoformat()),
        ("Velas analizadas", str(report.n_bars)),
        ("Periodos por año (empírico)", _fmt_float(report.periods_per_year, decimals=2)),
        ("Retorno total", _fmt_float(report.total_return, decimals=2, pct=True)),
        ("CAGR", _fmt_float(report.cagr, decimals=2, pct=True)),
        ("Sharpe (por periodo)", _fmt_float(report.sharpe_per_period)),
        ("Sharpe (anualizado)", _fmt_float(report.sharpe_annualized)),
        ("Sortino (por periodo)", _fmt_float(report.sortino_per_period)),
        ("Sortino (anualizado)", _fmt_float(report.sortino_annualized)),
        ("Sortino sin pérdidas", str(report.sortino_no_downside)),
        ("Calmar", _fmt_float(report.calmar)),
        ("Max Drawdown", _fmt_float(report.max_drawdown, decimals=2, pct=True)),
        ("Drawdown pico", report.drawdown_peak_date.isoformat()),
        ("Drawdown valle", report.drawdown_trough_date.isoformat()),
        ("Drawdown recuperación", rec),
        ("Duración Max Drawdown", str(report.drawdown_duration)),
        ("Número de operaciones", str(report.n_trades)),
        ("Win rate", _fmt_float(report.win_rate, decimals=2, pct=True)),
        ("Profit Factor", _fmt_float(report.profit_factor)),
        ("Profit Factor sin pérdidas", str(report.profit_factor_no_losses)),
        ("Expectancy (simple/op)", _fmt_float(report.expectancy, decimals=4, pct=True)),
        ("Exposición", _fmt_float(report.exposure, decimals=2, pct=True)),
        ("Asimetría (γ₃)", _fmt_float(report.skewness)),
        ("Curtosis total (γ₄)", _fmt_float(report.kurtosis)),
        ("PSR (SR*=0)", _fmt_float(report.psr)),
        (
            f"DSR (N={report.n_trials}, SR₀={_fmt_float(report.dsr_benchmark)})",
            _fmt_float(report.dsr),
        ),
    ]

    table_rows = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(val)}</td></tr>"
        for label, val in rows
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Reporte de Rendimiento — XAU/USD</title>
<style>
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    margin: 2rem auto;
    max-width: 1000px;
    color: #1f2328;
  }}
  h1 {{ font-size: 1.5rem; margin-bottom: 0.4rem; }}
  p.meta {{ color: #57606a; margin-top: 0; }}
  img.chart {{ width: 100%; border: 1px solid #d0d7de; border-radius: 6px; margin: 1rem 0 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ padding: 0.45rem 0.75rem; border-bottom: 1px solid #d8dee4; text-align: left; }}
  th {{ width: 42%; background: #f6f8fa; font-weight: 600; }}
  td {{ font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
  <h1>Reporte de Rendimiento — Bot Cuantitativo XAU/USD</h1>
  <p class="meta">
    Periodo: {html.escape(report.start.isoformat())} — {html.escape(report.end.isoformat())}
  </p>
  <img class="chart" alt="Curva de Equity y Drawdown" src="data:image/png;base64,{b64_img}">
  <table>
    <tbody>
      {table_rows}
    </tbody>
  </table>
</body>
</html>
"""


def save_report(
    report: PerformanceReport,
    equity: pd.Series,
    path_html: str | Path,
    path_png: str | Path,
) -> tuple[Path, Path]:
    """Genera atómicamente el gráfico PNG (equity + drawdown) y el HTML autocontenido.

    Usa el backend `Agg` de Matplotlib y embebe el PNG en base64 dentro del HTML,
    sin enlaces externos.
    """
    png_bytes = _render_chart_png(equity)
    html_text = _build_html(report, png_bytes)

    png_out = _write_bytes_atomic(Path(path_png), png_bytes)
    html_out = _write_bytes_atomic(Path(path_html), html_text.encode("utf-8"))
    return html_out, png_out
