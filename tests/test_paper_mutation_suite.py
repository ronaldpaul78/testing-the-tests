"""Pruebas de la suite de mutaciones del artículo (Parte A del Bloque 2)."""

from __future__ import annotations

import getpass
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from gold_quant_bot.paper import mutation_suite as mut_mod
from gold_quant_bot.paper.mutation_suite import (
    MutantSpec,
    ReplacementSpec,
    build_isolated_repo,
    check_import_guard,
    evaluate_mutant,
    run_mutation_suite,
)
from paper.scripts import run_mutation_suite as cli_mut

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_toy_repo(
    root: Path,
    *,
    broken_baseline: bool = False,
) -> tuple[Path, Path]:
    """Crea un repositorio de juguete con 4 mutantes y finales de línea CRLF/LF mixtos."""
    pkg = root / "gold_quant_bot" / "toy"
    pkg.mkdir(parents=True)
    (root / "gold_quant_bot" / "__init__.py").write_bytes(b'"""Toy pkg."""\r\n')
    (pkg / "__init__.py").write_bytes(b"")

    calc_src = (
        "def safe_add(a: int, b: int) -> int:\r\n"
        "    if a > 0:\r\n"
        "        return a + b\r\n"
        "    return b\r\n"
        "\r\n"
        "def untested_helper(x: int) -> int:\r\n"
        "    return x * 2\r\n"
    )
    (pkg / "calc.py").write_bytes(calc_src.encode("utf-8"))

    equiv_src = (
        "def non_neg_check(x: int) -> int:\n"
        "    if x >= 0:\n"
        "        return x\n"
        "    return 0\n"
    )
    (pkg / "equiv.py").write_bytes(equiv_src.encode("utf-8"))

    tests_dir = root / "tests"
    tests_dir.mkdir()
    baseline_assert = (
        "assert safe_add(2, 3) == 999\n" if broken_baseline else "assert safe_add(2, 3) == 5\n"
    )
    test_src = (
        "from gold_quant_bot.toy.calc import safe_add\n"
        "from gold_quant_bot.toy.equiv import non_neg_check\n\n\n"
        "def test_add_detected() -> None:\n"
        f"    {baseline_assert}"
        "    assert safe_add(0, 4) == 4\n\n\n"
        "def test_equiv() -> None:\n"
        "    assert non_neg_check(0) == 0\n"
        "    assert non_neg_check(5) == 5\n"
        "    assert non_neg_check(-3) == 0\n"
    )
    (tests_dir / "test_toy.py").write_bytes(test_src.encode("utf-8"))

    # Directorios prohibidos que no deben copiarse a la copia aislada.
    (root / "data_store").mkdir()
    (root / "data_store" / "secret.parquet").write_bytes(b"NO_COPIAR")
    (root / ".venv").mkdir()
    (root / ".venv" / "marker.txt").write_bytes(b"NO_COPIAR")
    (root / "experiments" / "holdout").mkdir(parents=True)
    (root / "experiments" / "holdout" / "SEAL.json").write_bytes(b'{"holdout_start": "2025"}')

    (root / "pyproject.toml").write_bytes(b'[project]\nname = "toy"\n')

    catalogue = {
        "schema_version": "1.0",
        "mutants": [
            {
                "id": "toy.killed",
                "module": "gold_quant_bot/toy/calc.py",
                "safeguard": "sg_math",
                "threat": "wrong sum",
                "tests": ["tests/test_toy.py"],
                "replacements": [
                    {
                        "old": "    if a > 0:\n        return a + b",
                        "new": "    if a > 0:\n        return a - b",
                    }
                ],
                "origin": "historical",
                "recorded": "2026-11-30",
                "expected": "killed",
            },
            {
                "id": "toy.survived",
                "module": "gold_quant_bot/toy/calc.py",
                "safeguard": "sg_extra",
                "threat": "untested helper",
                "tests": ["tests/test_toy.py"],
                "replacements": [{"old": "    return x * 2", "new": "    return x * 3"}],
                "origin": "paper",
                "recorded": "2026-11-30",
                "expected": "killed",
            },
            {
                "id": "toy.not_applicable",
                "module": "gold_quant_bot/toy/calc.py",
                "safeguard": "sg_math",
                "threat": "missing pattern",
                "tests": ["tests/test_toy.py"],
                "replacements": [{"old": "PATTERN_DOES_NOT_EXIST", "new": "PASS"}],
                "origin": "review",
                "recorded": "2026-11-30",
                "expected": "killed",
            },
            {
                "id": "toy.equivalent",
                "module": "gold_quant_bot/toy/equiv.py",
                "safeguard": "sg_equiv",
                "threat": "strict >0 branch",
                "tests": ["tests/test_toy.py"],
                "replacements": [{"old": "    if x >= 0:", "new": "    if x > 0:"}],
                "origin": "historical",
                "recorded": "2026-11-30",
                "expected": "equivalent",
            },
        ],
    }
    (root / "paper" / "mutations").mkdir(parents=True)
    cat_path = root / "paper" / "mutations" / "catalogue.json"
    cat_path.write_text(json.dumps(catalogue, indent=2), encoding="utf-8")
    return root, cat_path


# --- 1. Paquete de juguete (4 estados) e integridad byte a byte ----------------


def test_toy_repo_four_mutant_states_and_originals_untouched_byte_for_byte(tmp_path: Path) -> None:
    """Comprueba 4 estados sin tocar originales ni copiar directorios prohibidos."""
    toy_root, cat_path = _make_toy_repo(tmp_path / "toy")

    tracked_files = [
        toy_root / "gold_quant_bot" / "__init__.py",
        toy_root / "gold_quant_bot" / "toy" / "calc.py",
        toy_root / "gold_quant_bot" / "toy" / "equiv.py",
        toy_root / "tests" / "test_toy.py",
        cat_path,
    ]
    before_bytes = {p: p.read_bytes() for p in tracked_files}

    # Verifica que build_isolated_repo excluye data_store, .venv y experiments/holdout.
    isolated = build_isolated_repo(toy_root, tmp_path / "check_iso")
    assert not (isolated / "data_store").exists()
    assert not (isolated / ".venv").exists()
    assert not (isolated / "experiments" / "holdout").exists()
    assert (isolated / "gold_quant_bot" / "toy" / "calc.py").is_file()

    result = run_mutation_suite(
        toy_root, cat_path, jobs=1, python_executable=sys.executable
    )
    by_id = {m["id"]: m for m in result["mutants"]}

    assert by_id["toy.killed"]["status"] == "killed"
    assert by_id["toy.killed"]["first_failed_test"] == "tests/test_toy.py::test_add_detected"
    assert by_id["toy.survived"]["status"] == "survived"
    assert by_id["toy.survived"]["first_failed_test"] is None
    assert by_id["toy.not_applicable"]["status"] == "not_applicable"
    assert by_id["toy.not_applicable"]["first_failed_test"] is None
    assert by_id["toy.equivalent"]["status"] == "equivalent_confirmed"
    assert by_id["toy.equivalent"]["first_failed_test"] is None

    totals = result["summary"]["totals"]
    assert totals == {
        "total": 4,
        "killed": 1,
        "survived": 1,
        "equivalent": 1,
        "not_applicable": 1,
        "timeout": 0,
        "error": 0,
    }

    # Identidad byte a byte de los originales (finales CRLF/LF preservados intactos).
    for path, expected_raw in before_bytes.items():
        assert path.read_bytes() == expected_raw


# --- 2. Guarda de importación aborta si se importa el original ------------------


def test_import_guard_aborts_if_imported_outside_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si `gold_quant_bot.__file__` sale de la copia, guarda y suite abortan."""
    empty_copy = tmp_path / "copy_without_pkg"
    empty_copy.mkdir()
    # Sin `copy_without_pkg/gold_quant_bot`, el editable install de .venv resuelve al repo real.
    with pytest.raises(RuntimeError, match="Guarda de importación"):
        check_import_guard(empty_copy, python_executable=sys.executable)

    toy_root, cat_path = _make_toy_repo(tmp_path / "toy_guard")
    real_build = mut_mod.build_isolated_repo

    def poisoned_build(src_root: Path, dst_root: Path) -> Path:
        copy = real_build(src_root, dst_root)
        # Elimina la copia del paquete para forzar importación desde el editable install real.
        shutil.rmtree(copy / "gold_quant_bot")
        return copy

    monkeypatch.setattr(mut_mod, "build_isolated_repo", poisoned_build)
    with pytest.raises(RuntimeError, match="Guarda de importación"):
        run_mutation_suite(toy_root, cat_path, jobs=1, only=["toy.killed"], skip_baseline=True)


# --- 3. Línea base fallida aborta la suite ---------------------------------------


def test_broken_baseline_aborts_suite(tmp_path: Path) -> None:
    """Si la línea base falla sin mutar, `run_mutation_suite` aborta antes de evaluar mutantes."""
    toy_root, cat_path = _make_toy_repo(tmp_path / "toy_broken", broken_baseline=True)
    with pytest.raises(RuntimeError, match="Línea base fallida"):
        run_mutation_suite(toy_root, cat_path, jobs=1, python_executable=sys.executable)


# --- 4. Determinismo con --jobs 1 y --jobs 2 -------------------------------------


def test_parallel_jobs_1_matches_jobs_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--jobs 1` y `--jobs 2` producen resultados idénticos (salvo campos efímeros)."""
    toy_root, cat_path = _make_toy_repo(tmp_path / "toy_par")
    monkeypatch.setattr(cli_mut, "_git_commit_if_clean", lambda _r, require_clean: "a" * 40)

    out1 = tmp_path / "mut_j1.json"
    out2 = tmp_path / "mut_j2.json"
    exit1 = cli_mut.run_cli(
        catalogue_path=cat_path,
        out_path=out1,
        jobs=1,
        repo_root=toy_root,
        python_executable=sys.executable,
    )
    exit2 = cli_mut.run_cli(
        catalogue_path=cat_path,
        out_path=out2,
        jobs=2,
        repo_root=toy_root,
        python_executable=sys.executable,
    )
    assert exit1 == 0 and exit2 == 0
    j1 = json.loads(out1.read_text(encoding="utf-8"))
    j2 = json.loads(out2.read_text(encoding="utf-8"))
    matched, diffs = cli_mut.compare_mutation_json(j1, j2)
    assert matched, diffs


# --- 5. Esquema, estados error/timeout y --verificar ------------------------------


def test_schema_no_local_paths_verify_cli_and_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Esquema completo, sin rutas locales/NaN, estados `error`/`timeout` y `--verificar`."""
    toy_root, cat_path = _make_toy_repo(tmp_path / "toy_cli")
    monkeypatch.setattr(cli_mut, "_git_commit_if_clean", lambda _r, require_clean: "b" * 40)
    monkeypatch.setattr(cli_mut, "REPO_ROOT", toy_root)
    out_path = tmp_path / "mutation_results.json"

    exit_gen = cli_mut.main(
        [
            "--catalogue",
            str(cat_path),
            "--out",
            str(out_path),
            "--jobs",
            "1",
        ]
    )
    assert exit_gen == 0

    raw_text = out_path.read_text(encoding="utf-8")
    assert "c:\\" not in raw_text.lower() and "c:/" not in raw_text.lower()
    assert "users" not in raw_text.lower()
    user = getpass.getuser().strip()
    if len(user) >= 3:
        assert user.lower() not in raw_text.lower()

    parsed: dict[str, Any] = json.loads(raw_text)
    json.dumps(parsed, allow_nan=False)
    assert set(parsed) == {"meta", "mutants", "summary"}
    assert set(parsed["summary"]) == {"totals", "by_module", "by_safeguard", "by_origin"}
    assert parsed["meta"]["n_mutants"] == 4

    capsys.readouterr()
    exit_ok = cli_mut.run_cli(
        catalogue_path=cat_path,
        out_path=out_path,
        jobs=1,
        verify=True,
        repo_root=toy_root,
        python_executable=sys.executable,
    )
    assert exit_ok == 0
    assert "REPRODUCIDO" in capsys.readouterr().out

    # Alterar un estado -> NO COINCIDE y conserva el archivo intacto.
    parsed["mutants"][1]["status"] = "killed"
    tampered = json.dumps(parsed, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_path.write_text(tampered, encoding="utf-8")
    exit_bad = cli_mut.run_cli(
        catalogue_path=cat_path,
        out_path=out_path,
        jobs=1,
        verify=True,
        repo_root=toy_root,
        python_executable=sys.executable,
    )
    assert exit_bad == 1
    assert "NO COINCIDE" in capsys.readouterr().out
    assert out_path.read_text(encoding="utf-8") == tampered

    # Mutante con error de sintaxis -> status == "error" (pytest exit code >= 2).
    bad_syntax = MutantSpec(
        id="toy.syntax_err",
        module="gold_quant_bot/toy/calc.py",
        safeguard="sg_math",
        threat="syntax break",
        tests=("tests/test_toy.py",),
        replacements=(ReplacementSpec(old="    if a > 0:", new="    if a > 0"),),
        origin="paper",
        recorded="2026-11-30",
        expected="killed",
    )
    err_out = evaluate_mutant(toy_root, bad_syntax, python_executable=sys.executable)
    assert err_out.status == "error"

    sleep_mut = MutantSpec(
        id="toy.timeout",
        module="gold_quant_bot/toy/calc.py",
        safeguard="sg_math",
        threat="hang",
        tests=("tests/test_toy.py",),
        replacements=(
            ReplacementSpec(
                old="    if a > 0:",
                new="    import time; time.sleep(2.0)\n    if a > 0:",
            ),
        ),
        origin="paper",
        recorded="2026-11-30",
        expected="killed",
    )
    to_out = evaluate_mutant(
        toy_root, sleep_mut, python_executable=sys.executable, timeout_s=0.2
    )
    assert to_out.status == "timeout"

