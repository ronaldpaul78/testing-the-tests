"""CLI para generar y verificar `paper/metrics_summary.json` y `paper/data/trial5_curves.csv`.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_metrics_summary.py
    .venv\\Scripts\\python paper\\scripts\\build_metrics_summary.py --verificar
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gold_quant_bot.experiments.holdout import DEFAULT_SEAL_PATH  # noqa: E402
from gold_quant_bot.experiments.run import DEFAULT_LOG_PATH  # noqa: E402
from gold_quant_bot.paper.metrics_summary import (  # noqa: E402
    CONTRACT_TOLERANCE,
    build_metrics_summary,
)
from paper.scripts.run_ablation import (  # noqa: E402
    EXCLUDED_VERIFY_META_KEYS,
    _assert_no_local_paths,
    _git_commit_if_clean,
    _runtime_environment,
    _sanitize_value,
    _values_match,
    _write_json_atomic,
)

DEFAULT_XAU_15M = Path("data_store/XAU_USD_15m.parquet")
DEFAULT_XAU_1H = Path("data_store/XAU_USD_1h.parquet")
DEFAULT_XAU_1D = Path("data_store/XAU_USD_1d.parquet")
DEFAULT_OUT_PATH = Path("paper/metrics_summary.json")
DEFAULT_CURVES_OUT = Path("paper/data/trial5_curves.csv")


def compare_metrics_summary_json(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    tolerance: float = CONTRACT_TOLERANCE,
) -> tuple[bool, list[str]]:
    """Compara dos `metrics_summary.json` ignorando únicamente metadatos efímeros."""
    diffs: list[str] = []
    if set(expected) != set(actual):
        diffs.append(f"Claves raíz distintas: {sorted(expected)} != {sorted(actual)}")
        return False, diffs

    exp_meta, act_meta = expected["meta"], actual["meta"]
    if set(exp_meta) != set(act_meta):
        diffs.append("Claves de `meta` distintas")
        return False, diffs
    for key in sorted(exp_meta):
        if key in EXCLUDED_VERIFY_META_KEYS:
            continue
        if not _values_match(exp_meta[key], act_meta[key], tolerance=tolerance):
            diffs.append(f"meta.{key}: esperado={exp_meta[key]!r}, obtenido={act_meta[key]!r}")

    for section in sorted(k for k in expected if k != "meta"):
        if not _values_match(expected[section], actual[section], tolerance=tolerance):
            diffs.append(f"Diferencias en sección `{section}`")
    return len(diffs) == 0, diffs


def compare_curves_csv(
    existing_path: Path,
    actual_df: pd.DataFrame,
    *,
    tolerance: float = CONTRACT_TOLERANCE,
) -> tuple[bool, list[str]]:
    """Compara el CSV de curvas existente con el recién generado."""
    if not existing_path.is_file():
        return False, [f"Falta archivo de curvas: {existing_path}"]
    exp_df = pd.read_csv(existing_path, index_col="timestamp_utc")
    exp_df.index = pd.DatetimeIndex(exp_df.index, tz="UTC")
    if list(exp_df.columns) != list(actual_df.columns):
        return False, [
            f"Columnas distintas en curvas: {list(exp_df.columns)} != {list(actual_df.columns)}"
        ]
    if not exp_df.index.equals(actual_df.index):
        return False, ["Índice UTC distinto en curvas del ensayo 5"]
    if not np.allclose(
        exp_df.to_numpy(dtype=float),
        actual_df.to_numpy(dtype=float),
        rtol=tolerance,
        atol=tolerance,
    ):
        return False, ["Valores de las curvas difieren fuera de tolerancia"]
    return True, []


def run_cli(
    *,
    xau_15m: Path = DEFAULT_XAU_15M,
    xau_1h: Path = DEFAULT_XAU_1H,
    xau_1d: Path = DEFAULT_XAU_1D,
    log_path: Path = DEFAULT_LOG_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    curves_out: Path = DEFAULT_CURVES_OUT,
    ablation_path: Path = Path("paper/data/ablation_results.json"),
    noise_path: Path = Path("paper/data/ablation_noise_floor.json"),
    mutation_path: Path = Path("paper/data/mutation_results.json"),
    cfd_csv_path: Path = Path("experiments/auditoria_multiactivo_mt5.csv"),
    etf_csv_path: Path = Path("experiments/auditoria_etfs.csv"),
    etf_corr_path: Path = Path("experiments/auditoria_etfs_correlaciones.csv"),
    etf_gran_path: Path = Path("experiments/auditoria_etfs_granularidad.csv"),
    etf_manifest_path: Path = Path("experiments/auditoria_etfs_manifest.json"),
    verify: bool = False,
    tolerance: float = CONTRACT_TOLERANCE,
    repo_root: Path | None = None,
    trial5_runner: Callable[[], Mapping[str, Any]] | None = None,
    trial5_curves_fn: Callable[[], pd.DataFrame] | None = None,
) -> int:
    """Genera `paper/metrics_summary.json` + `trial5_curves.csv` o los verifica."""
    root = (repo_root or REPO_ROOT).resolve()
    git_commit = _git_commit_if_clean(root, require_clean=not verify)

    t0 = time.perf_counter()
    payload, curves_df = build_metrics_summary(
        repo_root=root,
        xau_15m_path=xau_15m,
        xau_1h_path=xau_1h,
        xau_1d_path=xau_1d,
        log_path=log_path,
        seal_path=seal_path,
        ablation_path=ablation_path,
        noise_path=noise_path,
        mutation_path=mutation_path,
        cfd_csv_path=cfd_csv_path,
        etf_csv_path=etf_csv_path,
        etf_corr_path=etf_corr_path,
        etf_gran_path=etf_gran_path,
        etf_manifest_path=etf_manifest_path,
        trial5_runner=trial5_runner,
        trial5_curves_fn=trial5_curves_fn,
        tolerance=tolerance,
    )
    wall_time_s = round(time.perf_counter() - t0, 3)

    env = _runtime_environment()
    payload["meta"].update(
        {
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "git_commit": git_commit,
            "versions": env["versions"],
            "blas": env["blas"],
            "wall_time_s": wall_time_s,
        }
    )
    clean_payload = _sanitize_value(payload)

    out_resolved = out_path if out_path.is_absolute() else root / out_path
    curves_resolved = curves_out if curves_out.is_absolute() else root / curves_out

    if verify:
        if not out_resolved.is_file():
            print(f"NO COINCIDE: falta {out_resolved}")
            return 1
        existing = json.loads(out_resolved.read_text(encoding="utf-8"))
        matched_json, json_diffs = compare_metrics_summary_json(
            existing, clean_payload, tolerance=tolerance
        )
        matched_csv, csv_diffs = compare_curves_csv(
            curves_resolved, curves_df, tolerance=tolerance
        )
        if not matched_json or not matched_csv:
            for item in [*json_diffs, *csv_diffs]:
                print(item)
            print("NO COINCIDE")
            return 1
        print("REPRODUCIDO")
        return 0

    rendered = json.dumps(clean_payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _assert_no_local_paths(rendered)
    _write_json_atomic(rendered, out_resolved)

    csv_text = curves_df.to_csv(index=True, lineterminator="\n")
    _assert_no_local_paths(csv_text)
    curves_resolved.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(csv_text, curves_resolved)
    print(f"Resumen de métricas completado en {wall_time_s:.2f} s -> {out_path} y {curves_out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_metrics_summary.py")
    parser.add_argument("--xau-15m", type=Path, default=DEFAULT_XAU_15M)
    parser.add_argument("--xau-1h", type=Path, default=DEFAULT_XAU_1H)
    parser.add_argument("--xau-1d", type=Path, default=DEFAULT_XAU_1D)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--seal", type=Path, default=DEFAULT_SEAL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--curves-out", type=Path, default=DEFAULT_CURVES_OUT)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--tolerance", type=float, default=CONTRACT_TOLERANCE)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(
        xau_15m=args.xau_15m,
        xau_1h=args.xau_1h,
        xau_1d=args.xau_1d,
        log_path=args.log,
        seal_path=args.seal,
        out_path=args.out,
        curves_out=args.curves_out,
        verify=args.verificar,
        tolerance=args.tolerance,
    )


if __name__ == "__main__":
    sys.exit(main())
