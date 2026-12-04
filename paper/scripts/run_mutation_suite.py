"""CLI para ejecutar y verificar la suite de mutaciones del artículo (Bloque 2).

Uso:
    .venv\\Scripts\\python paper\\scripts\\run_mutation_suite.py --jobs 4
    .venv\\Scripts\\python paper\\scripts\\run_mutation_suite.py --only cv.sin_purga
    .venv\\Scripts\\python paper\\scripts\\run_mutation_suite.py --jobs 4 --verificar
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
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gold_quant_bot.paper.mutation_suite import (  # noqa: E402
    MUTANT_TIMEOUT_SECONDS,
    run_mutation_suite,
)
from paper.scripts.run_ablation import (  # noqa: E402
    EXCLUDED_VERIFY_META_KEYS,
    SCHEMA_VERSION,
    _assert_no_local_paths,
    _git_commit_if_clean,
    _relative_data_file,
    _runtime_environment,
    _sanitize_value,
    _sha256_file,
    _values_match,
    _write_json_atomic,
)

DEFAULT_CATALOGUE_PATH = Path("paper/mutations/catalogue.json")
DEFAULT_OUT_PATH = Path("paper/data/mutation_results.json")


def _strip_ephemeral_mutant_fields(mutant_row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mutant_row.items() if k != "duration_s"}


def compare_mutation_json(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Compara el JSON de mutaciones verificando meta, estados y pruebas fallidas."""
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
        if not _values_match(exp_meta[key], act_meta[key], tolerance=0.0):
            diffs.append(f"meta.{key}: esperado={exp_meta[key]!r}, obtenido={act_meta[key]!r}")

    exp_muts, act_muts = expected["mutants"], actual["mutants"]
    if len(exp_muts) != len(act_muts):
        diffs.append(f"Número de mutantes distinto: {len(exp_muts)} != {len(act_muts)}")
        return False, diffs
    for em, am in zip(exp_muts, act_muts, strict=True):
        clean_e = _strip_ephemeral_mutant_fields(em)
        clean_a = _strip_ephemeral_mutant_fields(am)
        if clean_e != clean_a:
            diffs.append(f"mutant[{em.get('id')}]: esperado={clean_e!r}, obtenido={clean_a!r}")

    if not _values_match(expected["summary"], actual["summary"], tolerance=0.0):
        diffs.append("Diferencias en `summary`")

    return len(diffs) == 0, diffs


def run_cli(
    *,
    catalogue_path: Path = DEFAULT_CATALOGUE_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    jobs: int = 1,
    only: Sequence[str] | None = None,
    verify: bool = False,
    timeout_s: float = MUTANT_TIMEOUT_SECONDS,
    repo_root: Path | None = None,
    python_executable: str | Path = sys.executable,
    skip_baseline: bool = False,
) -> int:
    """Ejecuta la suite de mutaciones o contrasta reproducibilidad sin escribir."""
    root = (repo_root or REPO_ROOT).resolve()
    cat_path = catalogue_path if catalogue_path.is_absolute() else root / catalogue_path
    out_resolved = out_path if out_path.is_absolute() else root / out_path
    if not cat_path.is_file():
        raise FileNotFoundError(f"Falta catálogo de mutaciones: {cat_path}")

    git_commit = _git_commit_if_clean(root, require_clean=not verify)
    catalogue_sha256 = _sha256_file(cat_path)

    t0 = time.perf_counter()
    suite_res = run_mutation_suite(
        root,
        cat_path,
        jobs=jobs,
        only=only,
        python_executable=python_executable,
        timeout_s=timeout_s,
        skip_baseline=skip_baseline,
    )
    wall_time_s = round(time.perf_counter() - t0, 3)

    env = _runtime_environment()
    versions = dict(env["versions"])
    versions["pytest"] = pytest.__version__
    cat_meta = suite_res["catalogue_meta"]

    payload = _sanitize_value(
        {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "git_commit": git_commit,
                "catalogue_file": _relative_data_file(cat_path, root),
                "catalogue_sha256": catalogue_sha256,
                "catalogue_schema_version": cat_meta["catalogue_schema_version"],
                "n_mutants": len(suite_res["mutants"]),
                "only": cat_meta["only"],
                "versions": versions,
                "blas": env["blas"],
                "wall_time_s": wall_time_s,
            },
            "mutants": suite_res["mutants"],
            "summary": suite_res["summary"],
        }
    )

    if verify:
        if not out_resolved.exists():
            print(f"NO COINCIDE: falta {out_resolved}")
            return 1
        existing = json.loads(out_resolved.read_text(encoding="utf-8"))
        matched, diffs = compare_mutation_json(existing, payload)
        if not matched:
            for item in diffs:
                print(item)
            print("NO COINCIDE")
            return 1
        print("REPRODUCIDO")
        return 0

    rendered = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _assert_no_local_paths(rendered)
    _write_json_atomic(rendered, out_resolved)
    totals = suite_res["summary"]["totals"]
    print(
        f"Mutaciones completadas en {wall_time_s:.2f} s "
        f"({totals['killed']} killed, {totals['survived']} survived, "
        f"{totals['equivalent']} equivalent, {totals['not_applicable']} n/a) -> {out_path}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/run_mutation_suite.py")
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--timeout", type=float, default=MUTANT_TIMEOUT_SECONDS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_cli(
        catalogue_path=args.catalogue,
        out_path=args.out,
        jobs=args.jobs,
        only=args.only,
        verify=args.verificar,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    sys.exit(main())
