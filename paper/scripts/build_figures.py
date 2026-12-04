"""CLI para generar las 4 figuras vectoriales (`paper/figures/f01_pipeline..f04_trial5`).

Lee únicamente ``paper/metrics_summary.json``, ``paper/data/ablation_noise_floor.json`` y
``paper/data/trial5_curves.csv`` (sin volver a ejecutar backtests ni simulaciones).
Exporta ``.pdf``, ``.eps`` y ``.png`` (600 DPI) deterministas byte a byte, y soporta
``--verificar`` para regenerar en una carpeta temporal y contrastar PDF/EPS byte a byte
y PNG byte a byte + píxel a píxel.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_figures.py
    .venv\\Scripts\\python paper\\scripts\\build_figures.py --verificar
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageChops

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gold_quant_bot.paper.figures import (  # noqa: E402
    FIGURE_FORMATS,
    FIGURE_NAMES,
    PNG_DPI,
    build_f01_pipeline,
    build_f02_ablation,
    build_f03_diagnostic,
    build_f04_trial5,
    check_forbidden_tokens,
    extract_vector_text,
    load_figure_inputs,
    render_figure_bytes,
    write_bytes_atomic,
)
from paper.scripts.run_ablation import _assert_no_local_paths  # noqa: E402

DEFAULT_SUMMARY_PATH = Path("paper/metrics_summary.json")
DEFAULT_NOISE_PATH = Path("paper/data/ablation_noise_floor.json")
DEFAULT_CURVES_PATH = Path("paper/data/trial5_curves.csv")
DEFAULT_OUT_DIR = Path("paper/figures")

_FIGURE_BUILDERS = {
    "f01_pipeline": build_f01_pipeline,
    "f02_ablation": build_f02_ablation,
    "f03_diagnostic": build_f03_diagnostic,
    "f04_trial5": build_f04_trial5,
}


def _png_pixels_match(expected_path: Path, actual_path: Path) -> bool:
    """Compara dos imágenes PNG píxel a píxel tras convertir a RGBA."""
    with Image.open(expected_path) as exp_img, Image.open(actual_path) as act_img:
        exp_rgba = exp_img.convert("RGBA")
        act_rgba = act_img.convert("RGBA")
        if exp_rgba.size != act_rgba.size:
            return False
        diff = ImageChops.difference(exp_rgba, act_rgba)
        return diff.getbbox() is None


def _render_all_files(
    *,
    summary_file: Path,
    noise_file: Path,
    curves_file: Path,
    figure_names: Sequence[str] = FIGURE_NAMES,
    formats: Sequence[str] = FIGURE_FORMATS,
) -> dict[str, bytes]:
    inputs = load_figure_inputs(
        metrics_summary_path=summary_file,
        noise_floor_path=noise_file,
        curves_csv_path=curves_file,
    )
    rendered_files: dict[str, bytes] = {}
    built_figs = []
    try:
        for fig_name in figure_names:
            fig, _drawn = _FIGURE_BUILDERS[fig_name](inputs)
            built_figs.append(fig)
            fmt_bytes = render_figure_bytes(fig, formats=formats, png_dpi=PNG_DPI)
            for fmt, raw in fmt_bytes.items():
                if fmt in ("pdf", "eps"):
                    vec_text = extract_vector_text(fmt, raw)
                    _assert_no_local_paths(vec_text)
                    forbidden = check_forbidden_tokens(vec_text)
                    if forbidden:
                        raise ValueError(
                            f"Texto prohibido en {fig_name}.{fmt}: {', '.join(forbidden)}"
                        )
                rendered_files[f"{fig_name}.{fmt}"] = raw
    finally:
        for fig in built_figs:
            plt.close(fig)
    return rendered_files


def _verify_against_dir(rendered_files: dict[str, bytes], dst_dir: Path) -> list[str]:
    """Regenera en directorio temporal y contrasta PDF/EPS (bytes) y PNG (píxel + bytes)."""
    mismatches: list[str] = []
    with tempfile.TemporaryDirectory(prefix="figures_verify_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for fname, raw in sorted(rendered_files.items()):
            tmp_file = tmp_dir / fname
            tmp_file.write_bytes(raw)
            target = dst_dir / fname
            if not target.is_file():
                mismatches.append(f"Falta archivo: {fname}")
                continue
            actual_bytes = target.read_bytes()
            if fname.endswith(".png"):
                if not _png_pixels_match(tmp_file, target):
                    mismatches.append(f"Píxeles distintos en {fname}")
                elif actual_bytes != raw:
                    mismatches.append(f"Bytes PNG distintos en {fname}")
            elif actual_bytes != raw:
                mismatches.append(f"Contenido distinto en {fname}")
    return mismatches


def run_cli(
    *,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    noise_path: Path = DEFAULT_NOISE_PATH,
    curves_path: Path = DEFAULT_CURVES_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    verify: bool = False,
    figure_names: Sequence[str] = FIGURE_NAMES,
    formats: Sequence[str] = FIGURE_FORMATS,
    repo_root: Path | None = None,
) -> int:
    """Genera o verifica ``f01_pipeline..f04_trial5`` en ``.pdf``, ``.eps`` y ``.png``."""
    root = (repo_root or REPO_ROOT).resolve()
    src_summary = summary_path if summary_path.is_absolute() else root / summary_path
    src_noise = noise_path if noise_path.is_absolute() else root / noise_path
    src_curves = curves_path if curves_path.is_absolute() else root / curves_path
    dst_dir = out_dir if out_dir.is_absolute() else root / out_dir

    rendered_files = _render_all_files(
        summary_file=src_summary,
        noise_file=src_noise,
        curves_file=src_curves,
        figure_names=figure_names,
        formats=formats,
    )

    if verify:
        mismatches = _verify_against_dir(rendered_files, dst_dir)
        if mismatches:
            for item in mismatches:
                print(item)
            print("NO COINCIDE")
            return 1
        print("REPRODUCIDO")
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname, raw in sorted(rendered_files.items()):
        write_bytes_atomic(raw, dst_dir / fname)
    print(f"Generados {len(rendered_files)} archivos de figuras en {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_figures.py")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--noise", type=Path, default=DEFAULT_NOISE_PATH)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(
        summary_path=args.summary,
        noise_path=args.noise,
        curves_path=args.curves,
        out_dir=args.out_dir,
        verify=args.verificar,
    )


if __name__ == "__main__":
    sys.exit(main())
