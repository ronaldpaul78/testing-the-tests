"""Suite reproducible de pruebas de mutación sobre el catálogo del artículo (Bloque 2).

Cada mutante se aplica en una copia temporal aislada del repositorio sin
``data_store/``, ``.venv/`` ni ``experiments/holdout/``; el árbol de trabajo
nunca se modifica. Antes de evaluar mutantes se comprueba la guarda de
importación (``gold_quant_bot.__file__`` dentro de la copia) y que todas las
pruebas de la línea base pasen sin mutaciones.
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REQUIRED_ISOLATED_DIRS: tuple[str, ...] = ("gold_quant_bot",)
OPTIONAL_ISOLATED_DIRS: tuple[str, ...] = ("tests", "paper", "experiments")
OPTIONAL_ISOLATED_FILES: tuple[str, ...] = ("pyproject.toml", "conftest.py")
FORBIDDEN_ISOLATED_SUBPATHS: tuple[tuple[str, ...], ...] = (
    ("data_store",),
    (".venv",),
    ("experiments", "holdout"),
)
MUTANT_TIMEOUT_SECONDS: float = 1800.0
ALL_STATUSES: tuple[str, ...] = (
    "killed",
    "survived",
    "equivalent_confirmed",
    "not_applicable",
    "timeout",
    "error",
)

_WORKER_CTX: dict[str, Any] = {}


class PatternNotApplicableError(ValueError):
    """El patrón ``old`` no aparece exactamente una vez en el módulo objetivo."""


@dataclasses.dataclass(frozen=True)
class ReplacementSpec:
    """Sustitución textual exacta dentro de un módulo."""

    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class MutantSpec:
    """Entrada del catálogo de mutaciones."""

    id: str
    module: str
    safeguard: str
    threat: str
    tests: tuple[str, ...]
    replacements: tuple[ReplacementSpec, ...]
    origin: str
    recorded: str
    expected: str
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class MutantOutcome:
    """Resultado de evaluar un mutante en copia aislada."""

    id: str
    module: str
    safeguard: str
    threat: str
    origin: str
    expected: str
    status: str
    first_failed_test: str | None
    duration_s: float
    exit_code: int | None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "module": self.module,
            "safeguard": self.safeguard,
            "threat": self.threat,
            "origin": self.origin,
            "expected": self.expected,
            "status": self.status,
            "first_failed_test": self.first_failed_test,
            "duration_s": self.duration_s,
            "exit_code": self.exit_code,
        }
        if self.note is not None:
            payload["note"] = self.note
        return payload


def normalize_newlines(text: str) -> str:
    """Normaliza saltos de línea a ``\\n`` antes de buscar o aplicar patrones."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_catalogue(path: Path) -> tuple[dict[str, Any], tuple[MutantSpec, ...]]:
    """Carga y valida el catálogo JSON de mutaciones sin modificarlo."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    mutants: list[MutantSpec] = []
    seen_ids: set[str] = set()
    for item in raw["mutants"]:
        mid = str(item["id"])
        if mid in seen_ids:
            raise ValueError(f"Mutante duplicado en el catálogo: {mid}")
        seen_ids.add(mid)
        reps = tuple(
            ReplacementSpec(old=str(rep["old"]), new=str(rep["new"]))
            for rep in item["replacements"]
        )
        if not reps:
            raise ValueError(f"Mutante sin reemplazos: {mid}")
        tests = tuple(str(t) for t in item["tests"])
        if not tests:
            raise ValueError(f"Mutante sin pruebas asignadas: {mid}")
        mutants.append(
            MutantSpec(
                id=mid,
                module=str(item["module"]),
                safeguard=str(item["safeguard"]),
                threat=str(item["threat"]),
                tests=tests,
                replacements=reps,
                origin=str(item["origin"]),
                recorded=str(item["recorded"]),
                expected=str(item["expected"]),
                note=None if item.get("note") is None else str(item["note"]),
            )
        )
    meta = {
        "catalogue_schema_version": str(raw.get("schema_version", "unknown")),
        "n_mutants": len(mutants),
    }
    return meta, tuple(mutants)


def apply_replacements(source: str, replacements: Sequence[ReplacementSpec]) -> str:
    """Normaliza a ``\\n`` y exige que cada ``old`` aparezca exactamente una vez."""
    normalized = normalize_newlines(source)
    for rep in replacements:
        old_norm = normalize_newlines(rep.old)
        new_norm = normalize_newlines(rep.new)
        count = normalized.count(old_norm)
        if count != 1:
            raise PatternNotApplicableError(
                f"Se esperaba 1 ocurrencia de patrón y se encontraron {count}: {old_norm!r}"
            )
        normalized = normalized.replace(old_norm, new_norm, 1)
    return normalized


def _ignore_for_isolated_dir(src_root: Path) -> Callable[[str, list[str]], set[str]]:
    experiments_dir = (src_root / "experiments").resolve()
    base_ignored = {"__pycache__", ".pytest_cache"}

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored = {n for n in names if n in base_ignored or n.endswith((".pyc", ".pyo"))}
        if Path(dirpath).resolve() == experiments_dir and "holdout" in names:
            ignored.add("holdout")
        return ignored

    return _ignore


def build_isolated_repo(src_root: Path, dst_root: Path) -> Path:
    """Construye una copia temporal aislada sin ``data_store/``, ``.venv/`` ni ``holdout/``."""
    src = Path(src_root).resolve()
    dst = Path(dst_root).resolve()
    for req in REQUIRED_ISOLATED_DIRS:
        if not (src / req).exists():
            raise FileNotFoundError(f"Falta directorio obligatorio {req!r} en {src}")

    dst.mkdir(parents=True, exist_ok=True)
    ignore_fn = _ignore_for_isolated_dir(src)
    for dirname in (*REQUIRED_ISOLATED_DIRS, *OPTIONAL_ISOLATED_DIRS):
        src_dir = src / dirname
        if src_dir.exists():
            shutil.copytree(src_dir, dst / dirname, ignore=ignore_fn, dirs_exist_ok=True)
    for filename in OPTIONAL_ISOLATED_FILES:
        src_file = src / filename
        if src_file.is_file():
            shutil.copy2(src_file, dst / filename)

    for parts in FORBIDDEN_ISOLATED_SUBPATHS:
        if (dst.joinpath(*parts)).exists():
            raise RuntimeError(f"La copia aislada contiene una ruta prohibida: {'/'.join(parts)}")
    return dst


def _isolated_env(copy_root: Path, override_env: Mapping[str, str] | None = None) -> dict[str, str]:
    if override_env is not None:
        return {str(k): str(v) for k, v in override_env.items()}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(copy_root).resolve())
    return env


def check_import_guard(
    copy_root: Path,
    *,
    python_executable: str | Path = sys.executable,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Comprueba en subproceso dentro de ``copy_root`` que ``gold_quant_bot`` viene de la copia."""
    root_resolved = Path(copy_root).resolve()
    proc_env = _isolated_env(root_resolved, env)
    proc = subprocess.run(
        [
            str(python_executable),
            "-c",
            "import gold_quant_bot, pathlib; "
            "print(pathlib.Path(gold_quant_bot.__file__).resolve())",
        ],
        cwd=root_resolved,
        env=proc_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Guarda de importación falló al importar gold_quant_bot "
            f"(code={proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Guarda de importación no produjo la ruta de gold_quant_bot.__file__")
    imported_path = Path(lines[-1]).resolve()
    if not imported_path.is_relative_to(root_resolved):
        raise RuntimeError(
            f"Guarda de importación violada: gold_quant_bot se importó desde {imported_path} "
            f"(fuera de {root_resolved})"
        )
    return imported_path


def parse_first_failed_nodeid(stdout: str, stderr: str = "") -> str | None:
    """Extrae el nodeid de la primera prueba fallida en salida de ``pytest -x -q``."""
    combined = f"{stdout}\n{stderr}"
    for line in combined.splitlines():
        stripped = line.strip()
        for prefix in ("FAILED ", "ERROR "):
            if stripped.startswith(prefix):
                body = stripped[len(prefix) :]
                return body.split(" - ", 1)[0].strip()
    return None


def _decode_stream(raw: str | bytes | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


def run_pytest_in_copy(
    copy_root: Path,
    test_files: Sequence[str],
    *,
    python_executable: str | Path = sys.executable,
    timeout_s: float = MUTANT_TIMEOUT_SECONDS,
) -> tuple[int | None, str, str, float, bool]:
    """Ejecuta ``pytest -x -q -p no:cacheprovider`` dentro de la copia aislada."""
    root_resolved = Path(copy_root).resolve()
    env = _isolated_env(root_resolved)
    cmd = [
        str(python_executable),
        "-m",
        "pytest",
        "-x",
        "-q",
        "-p",
        "no:cacheprovider",
        *test_files,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=root_resolved,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, proc.stderr, round(time.perf_counter() - t0, 3), False
    except subprocess.TimeoutExpired as exc:
        return (
            None,
            _decode_stream(exc.stdout),
            _decode_stream(exc.stderr),
            round(time.perf_counter() - t0, 3),
            True,
        )


def _baseline_worker(test_file: str) -> tuple[str, dict[str, Any]]:
    ctx = _WORKER_CTX
    return test_file, _verify_single_baseline_file(
        ctx["repo_root"],
        test_file,
        python_executable=ctx["python_executable"],
        timeout_s=ctx["timeout_s"],
    )


def _verify_single_baseline_file(
    repo_root: Path,
    test_file: str,
    *,
    python_executable: str | Path,
    timeout_s: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="gold_mut_base_") as tmpdir:
        copy_root = build_isolated_repo(repo_root, Path(tmpdir) / "repo")
        check_import_guard(copy_root, python_executable=python_executable)
        code, stdout, stderr, duration_s, timed_out = run_pytest_in_copy(
            copy_root,
            [test_file],
            python_executable=python_executable,
            timeout_s=timeout_s,
        )
    if timed_out or code != 0:
        first_fail = parse_first_failed_nodeid(stdout, stderr)
        raise RuntimeError(
            f"Línea base fallida en {test_file} (code={code}, timeout={timed_out}, "
            f"fail={first_fail}): {(stdout + stderr).strip()[-400:]}"
        )
    return {"test_file": test_file, "passed": True, "duration_s": duration_s}


def verify_baseline(
    repo_root: Path,
    test_files: Sequence[str],
    *,
    jobs: int = 1,
    python_executable: str | Path = sys.executable,
    timeout_s: float = MUTANT_TIMEOUT_SECONDS,
) -> dict[str, dict[str, Any]]:
    """Comprueba la guarda de importación y que cada archivo de ``tests`` pasa sin mutar."""
    unique_files = list(dict.fromkeys(test_files))
    with tempfile.TemporaryDirectory(prefix="gold_mut_guard_") as tmpdir:
        guard_copy = build_isolated_repo(repo_root, Path(tmpdir) / "repo")
        check_import_guard(guard_copy, python_executable=python_executable)

    results: dict[str, dict[str, Any]] = {}
    if jobs <= 1 or len(unique_files) <= 1:
        for test_file in unique_files:
            results[test_file] = _verify_single_baseline_file(
                repo_root,
                test_file,
                python_executable=python_executable,
                timeout_s=timeout_s,
            )
    else:
        max_workers = min(jobs, len(unique_files))
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(repo_root, str(python_executable), float(timeout_s)),
        ) as executor:
            for test_file, info in executor.map(_baseline_worker, unique_files):
                results[test_file] = info
    return results


def evaluate_mutant(
    repo_root: Path,
    mutant: MutantSpec,
    *,
    python_executable: str | Path = sys.executable,
    timeout_s: float = MUTANT_TIMEOUT_SECONDS,
) -> MutantOutcome:
    """Evalúa un único mutante dentro de una copia temporal aislada."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"gold_mut_{mutant.id.replace('.', '_')}_") as tmpdir:
        copy_root = build_isolated_repo(repo_root, Path(tmpdir) / "repo")
        check_import_guard(copy_root, python_executable=python_executable)
        target_path = copy_root / mutant.module
        if not target_path.is_file():
            return MutantOutcome(
                id=mutant.id,
                module=mutant.module,
                safeguard=mutant.safeguard,
                threat=mutant.threat,
                origin=mutant.origin,
                expected=mutant.expected,
                status="not_applicable",
                first_failed_test=None,
                duration_s=round(time.perf_counter() - t0, 3),
                exit_code=None,
                note=mutant.note,
            )

        raw_text = target_path.read_text(encoding="utf-8")
        try:
            mutated = apply_replacements(raw_text, mutant.replacements)
        except PatternNotApplicableError:
            return MutantOutcome(
                id=mutant.id,
                module=mutant.module,
                safeguard=mutant.safeguard,
                threat=mutant.threat,
                origin=mutant.origin,
                expected=mutant.expected,
                status="not_applicable",
                first_failed_test=None,
                duration_s=round(time.perf_counter() - t0, 3),
                exit_code=None,
                note=mutant.note,
            )

        target_path.write_text(mutated, encoding="utf-8", newline="\n")
        code, stdout, stderr, _run_s, timed_out = run_pytest_in_copy(
            copy_root,
            mutant.tests,
            python_executable=python_executable,
            timeout_s=timeout_s,
        )

    total_s = round(time.perf_counter() - t0, 3)
    first_fail = parse_first_failed_nodeid(stdout, stderr)
    if timed_out:
        status = "timeout"
    elif code == 1:
        status = "killed"
    elif code == 0:
        status = "equivalent_confirmed" if mutant.expected == "equivalent" else "survived"
        first_fail = None
    else:
        status = "error"

    return MutantOutcome(
        id=mutant.id,
        module=mutant.module,
        safeguard=mutant.safeguard,
        threat=mutant.threat,
        origin=mutant.origin,
        expected=mutant.expected,
        status=status,
        first_failed_test=first_fail,
        duration_s=total_s,
        exit_code=code,
        note=mutant.note,
    )


def _init_worker(repo_root: Path, python_executable: str, timeout_s: float) -> None:
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "repo_root": repo_root,
            "python_executable": python_executable,
            "timeout_s": timeout_s,
        }
    )


def _run_mutant_worker(mutant: MutantSpec) -> tuple[str, MutantOutcome]:
    ctx = _WORKER_CTX
    outcome = evaluate_mutant(
        ctx["repo_root"],
        mutant,
        python_executable=ctx["python_executable"],
        timeout_s=ctx["timeout_s"],
    )
    return mutant.id, outcome


def _empty_bucket() -> dict[str, int]:
    return {
        "total": 0,
        "killed": 0,
        "survived": 0,
        "equivalent": 0,
        "not_applicable": 0,
        "timeout": 0,
        "error": 0,
    }


def _bump_bucket(bucket: dict[str, int], status: str) -> None:
    bucket["total"] += 1
    if status == "equivalent_confirmed":
        bucket["equivalent"] += 1
    elif status in bucket:
        bucket[status] += 1
    else:
        bucket["error"] += 1


def aggregate_outcomes(outcomes: Sequence[MutantOutcome]) -> dict[str, Any]:
    """Calcula agregados globales y por módulo, salvaguarda y origen."""
    totals = _empty_bucket()
    by_module: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_origin: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_safeguard_counts: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    sg_modules: dict[str, list[str]] = defaultdict(list)
    sg_threats: dict[str, list[str]] = defaultdict(list)

    for out in outcomes:
        _bump_bucket(totals, out.status)
        _bump_bucket(by_module[out.module], out.status)
        _bump_bucket(by_origin[out.origin], out.status)
        _bump_bucket(by_safeguard_counts[out.safeguard], out.status)
        if out.module not in sg_modules[out.safeguard]:
            sg_modules[out.safeguard].append(out.module)
        if out.threat not in sg_threats[out.safeguard]:
            sg_threats[out.safeguard].append(out.threat)

    by_safeguard: dict[str, dict[str, Any]] = {}
    for safeguard, counts in by_safeguard_counts.items():
        by_safeguard[safeguard] = {
            **counts,
            "non_equivalent_total": counts["total"] - counts["equivalent"],
            "modules": sorted(sg_modules[safeguard]),
            "threats": sg_threats[safeguard],
        }

    return {
        "totals": totals,
        "by_module": dict(by_module),
        "by_safeguard": by_safeguard,
        "by_origin": dict(by_origin),
    }


def run_mutation_suite(
    repo_root: Path,
    catalogue_path: Path,
    *,
    jobs: int = 1,
    only: Sequence[str] | None = None,
    python_executable: str | Path = sys.executable,
    timeout_s: float = MUTANT_TIMEOUT_SECONDS,
    skip_baseline: bool = False,
) -> dict[str, Any]:
    """Ejecuta la suite de mutaciones en copias aisladas manteniendo el orden del catálogo."""
    if jobs < 1:
        raise ValueError("jobs debe ser >= 1")
    root = Path(repo_root).resolve()
    cat_meta, all_mutants = load_catalogue(catalogue_path)

    if only:
        only_set = set(only)
        known_ids = {m.id for m in all_mutants}
        unknown = sorted(only_set - known_ids)
        if unknown:
            raise ValueError(f"Mutantes desconocidos en --only: {unknown}")
        selected = tuple(m for m in all_mutants if m.id in only_set)
    else:
        selected = all_mutants

    if not skip_baseline:
        baseline_tests = [t for m in selected for t in m.tests]
        verify_baseline(
            root,
            baseline_tests,
            jobs=jobs,
            python_executable=python_executable,
            timeout_s=timeout_s,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="gold_mut_guard_") as tmpdir:
            guard_copy = build_isolated_repo(root, Path(tmpdir) / "repo")
            check_import_guard(guard_copy, python_executable=python_executable)

    by_id: dict[str, MutantOutcome] = {}
    if jobs == 1 or len(selected) <= 1:
        for mutant in selected:
            by_id[mutant.id] = evaluate_mutant(
                root,
                mutant,
                python_executable=python_executable,
                timeout_s=timeout_s,
            )
    else:
        max_workers = min(jobs, len(selected))
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(root, str(python_executable), float(timeout_s)),
        ) as executor:
            for mid, outcome in executor.map(_run_mutant_worker, selected):
                by_id[mid] = outcome

    ordered_outcomes = [by_id[m.id] for m in selected]
    return {
        "catalogue_meta": {
            **cat_meta,
            "only": list(only) if only else None,
        },
        "mutants": [out.to_dict() for out in ordered_outcomes],
        "summary": aggregate_outcomes(ordered_outcomes),
    }
