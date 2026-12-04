"""CLI del estudio de ablación de sesgos (Bloque 1 del artículo científico).

Uso:
    .venv\\Scripts\\python paper\\scripts\\run_ablation.py --xau data_store\\XAU_USD_1h.parquet
    ... añadiendo `--verificar` para contrastar sin escribir el JSON.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hmmlearn
import lightgbm
import numpy as np
import pandas as pd
import sklearn

from gold_quant_bot.data.fetcher import load_ohlcv
from gold_quant_bot.experiments.holdout import DEFAULT_SEAL_PATH, research_slice, seal_holdout
from gold_quant_bot.experiments.run import DEFAULT_LOG_PATH, ExperimentConfig, read_log
from gold_quant_bot.paper.ablation import (
    LEVER_ORDER,
    run_ablation_study,
    verify_r6_reproduction,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_PATH = Path("paper/data/ablation_results.json")
SCHEMA_VERSION = "1.0"
REFERENCE_TRIAL = 4
EXCLUDED_VERIFY_META_KEYS = frozenset({"generated_at", "wall_time_s", "git_commit"})

REFERENCE_LOG_KEYS = (
    "n_events",
    "n_trades",
    "sharpe_per_period",
    "sharpe_annualized",
    "sortino_annualized",
    "profit_factor",
    "max_drawdown",
    "win_rate",
    "psr",
    "dsr",
    "baseline_sharpe_annualized",
    "baseline_max_drawdown",
    "baseline_n_trades",
    "oos_start",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return None if not math.isfinite(fval) else fval
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _assert_no_local_paths(json_text: str) -> None:
    lower = json_text.lower()
    markers = ["c:\\", "c:/", "users"]
    user = getpass.getuser().strip()
    if len(user) >= 3:
        markers.append(user.lower())
    for marker in markers:
        if marker in lower:
            raise ValueError(f"El JSON contiene una ruta o identificador local prohibido: {marker}")


def _relative_data_file(data_path: Path, repo_root: Path) -> str:
    resolved_data = data_path.resolve()
    resolved_root = repo_root.resolve()
    try:
        return resolved_data.relative_to(resolved_root).as_posix()
    except ValueError:
        return resolved_data.name


def _runtime_environment() -> dict[str, Any]:
    show_cfg = np.show_config(mode="dicts")
    blas_raw = show_cfg.get("Build Dependencies", {}).get("blas", {})
    blas = {
        "name": str(blas_raw.get("name", "unknown")),
        "version": str(blas_raw.get("version", "unknown")),
    }
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lightgbm.__version__,
        "hmmlearn": hmmlearn.__version__,
        "scikit_learn": sklearn.__version__,
    }
    return {"versions": versions, "blas": blas}


def _git_commit_if_clean(repo_root: Path, *, require_clean: bool) -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()
    if require_clean:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        if dirty:
            raise RuntimeError(
                "El árbol Git debe estar limpio para generar ablation_results.json "
                "(haz commit antes o usa --verificar)"
            )
    return commit


def _reference_metrics_dict(logged_row: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in REFERENCE_LOG_KEYS:
        val = logged_row[key]
        if key in ("n_events", "n_trades", "baseline_n_trades"):
            out[key] = int(val)
        elif key == "oos_start":
            out[key] = pd.Timestamp(str(val)).tz_convert("UTC").isoformat()
        else:
            out[key] = float(val)
    return out


def _values_match(a: Any, b: Any, *, tolerance: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= tolerance * max(1.0, abs(fa))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a) != set(b):
            return False
        return all(_values_match(a[k], b[k], tolerance=tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _values_match(x, y, tolerance=tolerance) for x, y in zip(a, b, strict=True)
        )
    return bool(a == b)


def compare_ablation_json(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    tolerance: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Compara el JSON generado contra uno guardado ignorando metadatos efímeros."""
    diffs: list[str] = []
    if set(expected) != set(actual):
        diffs.append(f"Claves raíz distintas: {sorted(expected)} != {sorted(actual)}")
        return False, diffs

    exp_meta = expected["meta"]
    act_meta = actual["meta"]
    if set(exp_meta) != set(act_meta):
        diffs.append("Claves de `meta` distintas")
        return False, diffs
    for key in sorted(exp_meta):
        if key in EXCLUDED_VERIFY_META_KEYS:
            continue
        if not _values_match(exp_meta[key], act_meta[key], tolerance=tolerance):
            diffs.append(f"meta.{key}: esperado={exp_meta[key]!r}, obtenido={act_meta[key]!r}")

    exp_rows = expected["rows"]
    act_rows = actual["rows"]
    if len(exp_rows) != len(act_rows):
        diffs.append(f"Número de filas distinto: {len(exp_rows)} != {len(act_rows)}")
        return False, diffs
    for erow, arow in zip(exp_rows, act_rows, strict=True):
        if set(erow) != set(arow):
            diffs.append(f"Fila {erow.get('id')}: claves distintas")
            continue
        for key in sorted(erow):
            if not _values_match(erow[key], arow[key], tolerance=tolerance):
                diffs.append(
                    f"row[{erow.get('id')}].{key}: esperado={erow[key]!r}, obtenido={arow[key]!r}"
                )
    return len(diffs) == 0, diffs


def _write_json_atomic(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_path.parent, prefix=".ablation.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_cli(
    xau_path: Path,
    *,
    log_path: Path = DEFAULT_LOG_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
    verify: bool = False,
    tolerance: float = 1e-9,
    repo_root: Path | None = None,
) -> int:
    """Ejecuta el estudio de ablación o verifica un JSON existente contra él."""
    root = repo_root or REPO_ROOT
    git_commit = _git_commit_if_clean(root, require_clean=not verify)

    log_sha_before = _sha256_file(log_path)
    log_df = read_log(log_path)
    ref_matches = log_df.loc[log_df["n_trials"] == REFERENCE_TRIAL]
    if len(ref_matches) != 1:
        raise ValueError(f"El log no contiene exactamente un ensayo n.º {REFERENCE_TRIAL}")
    logged_row = ref_matches.iloc[0]
    config = ExperimentConfig.from_json(str(logged_row["config"]))

    ohlc_full = load_ohlcv(xau_path)
    data_sha = _sha256_file(xau_path)
    seal = seal_holdout(ohlc_full.index, seal_path=seal_path)
    ohlc = research_slice(ohlc_full, seal)

    t0 = time.perf_counter()
    rows = run_ablation_study(ohlc, config, seal=seal, log=log_df, reference_trial=REFERENCE_TRIAL)
    wall_time_s = round(time.perf_counter() - t0, 3)

    log_sha_after = _sha256_file(log_path)
    if log_sha_before != log_sha_after:
        raise RuntimeError("El SHA-256 de experiments/log.csv cambió durante la ejecución")

    r6_candidates = [r for r in rows if r["id"] == "R6"]
    if len(r6_candidates) != 1:
        raise RuntimeError("Falta la fila R6 en los resultados de ablación")
    ok_r6, r6_mismatches = verify_r6_reproduction(r6_candidates[0], logged_row, tolerance=tolerance)
    if not ok_r6:
        msg = "; ".join(r6_mismatches)
        raise RuntimeError(f"Contrato de reproducción de R6 incumplido: {msg}")

    env = _runtime_environment()
    payload = _sanitize_value(
        {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "git_commit": git_commit,
                "data_file": _relative_data_file(xau_path, root),
                "data_sha256": data_sha,
                "n_bars": len(ohlc),
                "data_start": ohlc.index.min().isoformat(),
                "data_end": ohlc.index.max().isoformat(),
                "seal_holdout_start": seal.holdout_start.isoformat(),
                "seal_sealed_at": seal.sealed_at.isoformat(),
                "log_sha256_before": log_sha_before,
                "log_sha256_after": log_sha_after,
                "reference_trial": REFERENCE_TRIAL,
                "reference_metrics": _reference_metrics_dict(logged_row),
                "versions": env["versions"],
                "blas": env["blas"],
                "wall_time_s": wall_time_s,
                "lever_order": list(LEVER_ORDER),
            },
            "rows": rows,
        }
    )

    if verify:
        if not out_path.exists():
            print(f"NO COINCIDE: falta {out_path}")
            return 1
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        matched, diffs = compare_ablation_json(existing, payload, tolerance=tolerance)
        if not matched:
            for item in diffs:
                print(item)
            print("NO COINCIDE")
            return 1
        print("REPRODUCIDO")
        return 0

    rendered = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _assert_no_local_paths(rendered)
    _write_json_atomic(rendered, out_path)
    print(f"Ablación completada en {wall_time_s:.2f} s -> {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/run_ablation.py")
    parser.add_argument("--xau", type=Path, required=True, help="Parquet/CSV de XAU_USD")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--seal", type=Path, default=DEFAULT_SEAL_PATH)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(
        args.xau,
        log_path=args.log,
        out_path=args.out,
        seal_path=args.seal,
        verify=args.verificar,
        tolerance=args.tolerance,
    )


if __name__ == "__main__":
    sys.exit(main())
