"""CLI de la referencia de ruido por semillas de la ablación (Bloque 1c).

Caracterización estadística del ensayo 4 ya registrado (`s = 0..19`). No es un
ensayo nuevo, no escribe en `experiments/log.csv` y no selecciona semillas.

Uso:
    .venv\\Scripts\\python paper\\scripts\\run_ablation_noise.py --xau ... --jobs 4
    ... añadiendo `--verificar --jobs 6` para contrastar reproducibilidad sin escribir.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gold_quant_bot.data.fetcher import load_ohlcv  # noqa: E402
from gold_quant_bot.experiments.holdout import (  # noqa: E402
    DEFAULT_SEAL_PATH,
    research_slice,
    seal_holdout,
)
from gold_quant_bot.experiments.run import (  # noqa: E402
    DEFAULT_LOG_PATH,
    ExperimentConfig,
    read_log,
)
from gold_quant_bot.paper.ablation import LEVER_ORDER, verify_r6_reproduction  # noqa: E402
from gold_quant_bot.paper.noise_floor import (  # noqa: E402
    BONFERRONI_TESTS,
    DECISION_RULE_TEXT,
    DEFAULT_SEEDS,
    QUANTILE_METHOD,
    run_noise_floor_study,
    summarize_noise_floor,
)
from paper.scripts.run_ablation import (  # noqa: E402
    DEFAULT_OUT_PATH as DEFAULT_BLOCK1_PATH,
)
from paper.scripts.run_ablation import (  # noqa: E402
    EXCLUDED_VERIFY_META_KEYS,
    REFERENCE_TRIAL,
    SCHEMA_VERSION,
    _assert_no_local_paths,
    _git_commit_if_clean,
    _reference_metrics_dict,
    _relative_data_file,
    _runtime_environment,
    _sanitize_value,
    _sha256_file,
    _values_match,
    _write_json_atomic,
    compare_ablation_json,
)

DEFAULT_OUT_PATH = Path("paper/data/ablation_noise_floor.json")
NOISE_FLOOR_NOTE = (
    "Characterisation of already-registered trial 4 and of the frozen ablation rows. "
    "Not a new trial; no seed is selected."
)


def _strip_seed_field(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "seed"}


def verify_seed_zero_against_block1(
    seed0_rows: Sequence[Mapping[str, Any]],
    block1_json: Mapping[str, Any],
    current_meta: Mapping[str, Any],
    *,
    tolerance: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Comprueba que `seed = 0` coincide exactamente con `paper/data/ablation_results.json`."""
    expected_meta_keys = set(block1_json["meta"])
    block1_shaped_meta = {k: current_meta[k] for k in expected_meta_keys if k in current_meta}
    cleaned_rows = [_strip_seed_field(r) for r in seed0_rows]
    candidate = _sanitize_value({"meta": block1_shaped_meta, "rows": cleaned_rows})
    return compare_ablation_json(block1_json, candidate, tolerance=tolerance)


def compare_noise_floor_json(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    tolerance: float = 1e-9,
) -> tuple[bool, list[str]]:
    """Compara el JSON de ruido completo ignorando metadatos efímeros."""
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

    for section in ("runs", "summary", "r6_distribution"):
        if not _values_match(expected[section], actual[section], tolerance=tolerance):
            diffs.append(f"Diferencias en sección `{section}`")
    return len(diffs) == 0, diffs


def run_cli(
    xau_path: Path,
    *,
    ablation_path: Path = DEFAULT_BLOCK1_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    seal_path: Path = DEFAULT_SEAL_PATH,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    jobs: int = 1,
    verify: bool = False,
    tolerance: float = 1e-9,
    repo_root: Path | None = None,
) -> int:
    """Ejecuta el estudio de referencia de ruido por semillas o verifica un JSON existente."""
    if not ablation_path.exists():
        raise FileNotFoundError(f"Falta el JSON del Bloque 1: {ablation_path}")

    root = repo_root or REPO_ROOT
    git_commit = _git_commit_if_clean(root, require_clean=not verify)

    log_sha_before = _sha256_file(log_path)
    log_df = read_log(log_path)
    ref_matches = log_df.loc[log_df["n_trials"] == REFERENCE_TRIAL]
    if len(ref_matches) != 1:
        raise ValueError(f"El log no contiene exactamente un ensayo n.º {REFERENCE_TRIAL}")
    logged_row = ref_matches.iloc[0]
    config = ExperimentConfig.from_json(str(logged_row["config"]))

    block1_sha256 = _sha256_file(ablation_path)
    block1_json = json.loads(ablation_path.read_text(encoding="utf-8"))

    ohlc_full = load_ohlcv(xau_path)
    data_sha = _sha256_file(xau_path)
    seal = seal_holdout(ohlc_full.index, seal_path=seal_path)
    ohlc = research_slice(ohlc_full, seal)

    t0 = time.perf_counter()
    runs = run_noise_floor_study(
        ohlc,
        config,
        seal=seal,
        log=log_df,
        seeds=seeds,
        reference_trial=REFERENCE_TRIAL,
        jobs=jobs,
    )
    wall_time_s = round(time.perf_counter() - t0, 3)

    log_sha_after = _sha256_file(log_path)
    if log_sha_before != log_sha_after:
        raise RuntimeError("El SHA-256 de experiments/log.csv cambió durante la ejecución")

    seed_list = sorted(int(s) for s in seeds)
    anchor_seed = 0 if 0 in seed_list else seed_list[0]
    seed0_rows = [r for r in runs if int(r["seed"]) == anchor_seed]
    r6_seed0 = [r for r in seed0_rows if r["id"] == "R6"]
    if len(r6_seed0) != 1:
        raise RuntimeError("Falta la fila R6 de la semilla base")
    ok_r6, r6_mismatches = verify_r6_reproduction(r6_seed0[0], logged_row, tolerance=tolerance)
    if not ok_r6:
        raise RuntimeError(f"Contrato de reproducción de R6 incumplido: {'; '.join(r6_mismatches)}")

    env = _runtime_environment()
    generated_at = pd.Timestamp.now(tz="UTC").isoformat()
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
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
        "seeds": seed_list,
        "decision_rule": DECISION_RULE_TEXT,
        "bonferroni_tests": BONFERRONI_TESTS,
        "quantile_method": QUANTILE_METHOD,
        "ablation_results_sha256": block1_sha256,
        "note": NOISE_FLOOR_NOTE,
    }

    if 0 in seed_list:
        ok_b1, b1_diffs = verify_seed_zero_against_block1(
            seed0_rows, block1_json, meta, tolerance=tolerance
        )
        if not ok_b1:
            raise RuntimeError(
                f"Inconsistencia con el Bloque 1 en semilla 0: {'; '.join(b1_diffs[:5])}"
            )

    block1_r6 = next((r for r in block1_json["rows"] if r["id"] == "R6"), None)
    reg_auc = None if block1_r6 is None else float(block1_r6["auc_oos"])
    summary, r6_distribution = summarize_noise_floor(
        runs,
        seeds=seed_list,
        registered_sharpe=float(logged_row["sharpe_annualized"]),
        registered_auc=reg_auc,
    )

    payload = _sanitize_value(
        {
            "meta": meta,
            "runs": runs,
            "summary": summary,
            "r6_distribution": r6_distribution,
        }
    )

    if verify:
        if not out_path.exists():
            print(f"NO COINCIDE: falta {out_path}")
            return 1
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        matched, diffs = compare_noise_floor_json(existing, payload, tolerance=tolerance)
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
    print(f"Referencia de ruido completada en {wall_time_s:.2f} s -> {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/run_ablation_noise.py")
    parser.add_argument("--xau", type=Path, required=True, help="Parquet/CSV de XAU_USD")
    parser.add_argument("--ablation", type=Path, default=DEFAULT_BLOCK1_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--seal", type=Path, default=DEFAULT_SEAL_PATH)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(
        args.xau,
        ablation_path=args.ablation,
        log_path=args.log,
        out_path=args.out,
        seal_path=args.seal,
        jobs=args.jobs,
        verify=args.verificar,
        tolerance=args.tolerance,
    )


if __name__ == "__main__":
    sys.exit(main())
