"""CLI para generar las 15 tablas LaTeX (`paper/tables/*.tex`) y `macros.tex`.

Lee únicamente `paper/metrics_summary.json` (sin volver a correr backtests) y
soporta `--verificar` para contrastar que el contenido en disco coincide byte a byte.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_tables.py
    .venv\\Scripts\\python paper\\scripts\\build_tables.py --verificar
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gold_quant_bot.paper.latex_tables import (  # noqa: E402
    load_metrics_summary,
    render_all_tables,
    render_macros,
)
from paper.scripts.run_ablation import (  # noqa: E402
    _assert_no_local_paths,
    _write_json_atomic,
)

DEFAULT_SUMMARY_PATH = Path("paper/metrics_summary.json")
DEFAULT_OUT_DIR = Path("paper/tables")
LEGACY_TABLE_FILES: tuple[str, ...] = (
    "t05_trial5.tex",
    "t04_trials.tex",
    "t03_cfd_carry.tex",
    "t05a_trial5_metrics.tex",
    "t05b_trial5_criteria.tex",
)


def run_cli(
    *,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    verify: bool = False,
    repo_root: Path | None = None,
) -> int:
    """Genera o verifica los archivos `.tex` y `macros.tex` a partir de `metrics_summary.json`."""
    root = (repo_root or REPO_ROOT).resolve()
    src = summary_path if summary_path.is_absolute() else root / summary_path
    dst_dir = out_dir if out_dir.is_absolute() else root / out_dir
    summary = load_metrics_summary(src)
    outputs = render_all_tables(summary)
    outputs["macros.tex"] = render_macros(summary)

    for _fname, content in outputs.items():
        _assert_no_local_paths(content)

    if verify:
        mismatches: list[str] = []
        for fname, expected_content in sorted(outputs.items()):
            target = dst_dir / fname
            if not target.is_file():
                mismatches.append(f"Falta archivo: {target.name}")
                continue
            actual_content = target.read_text(encoding="utf-8")
            if actual_content != expected_content:
                mismatches.append(f"Contenido distinto en {target.name}")
        for legacy in LEGACY_TABLE_FILES:
            if (dst_dir / legacy).exists():
                mismatches.append(f"Archivo obsoleto presente: {legacy}")
        if mismatches:
            for item in mismatches:
                print(item)
            print("NO COINCIDE")
            return 1
        print("REPRODUCIDO")
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    for legacy in LEGACY_TABLE_FILES:
        (dst_dir / legacy).unlink(missing_ok=True)
    for fname, content in sorted(outputs.items()):
        _write_json_atomic(content, dst_dir / fname)
    print(f"Generados {len(outputs)} archivos LaTeX en {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_tables.py")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(summary_path=args.summary, out_dir=args.out_dir, verify=args.verificar)


if __name__ == "__main__":
    sys.exit(main())
