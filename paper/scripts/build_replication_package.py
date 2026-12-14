"""Construye la carpeta `replication_package/` que se publicará en GitHub y la escanea.

Copia una lista explícita de rutas (código, pruebas, scripts, registro de ensayos, auditorías
y artefactos del artículo), excluye datos de mercado, secretos, el sello del hold-out y los
documentos internos de trabajo, escribe `MANIFEST.sha256` y falla si encuentra:

- rutas absolutas de un equipo concreto (`C:\\Users\\<nombre>`, `/home/<nombre>`, …);
- direcciones de correo, cadenas con forma de clave o token, identificadores de cuenta;
- archivos de datos de mercado o de sello (`.parquet`, `SEAL.json`, …) o archivos `.env`.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_replication_package.py [--out replication_package]
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE: tuple[str, ...] = (
    "gold_quant_bot",
    "tests",
    "experiments",
    "paper",
    "prompts",
    "pyproject.toml",
    "SPEC.md",
    "AGENTS.md",
    ".gitignore",
    "LICENSE",
    "CITATION.cff",
)
EXCLUDE_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "holdout",
    "data_store",
    ".venv",
    "gold_quant_bot.egg-info",
}
# SEAL.json: sello del hold-out; cover_letter.tex: correspondencia privada con la revista.
EXCLUDE_FILES = {"SEAL.json", "cover_letter.tex"}
FORBIDDEN_SUFFIXES = {".parquet", ".feather", ".h5", ".hdf5", ".pkl", ".pickle", ".db", ".sqlite"}
BINARY_SUFFIXES = {".png", ".pdf"}
README_SOURCE = ROOT / "paper" / "REPLICATION_README.md"
CATALOGUE = Path("paper/mutations/catalogue.json")

# Correos que se publican a propósito: el de las coautorías de commits y los de los autores
# del artículo (aparecen en el manuscrito).
ALLOWED_EMAILS = {
    "noreply@anthropic.com",
    "rsantamarias@egresados.unp.edu.pe",
    "ycastillom@egresados.unp.edu.pe",
}
# Números de cuenta ficticios usados por las pruebas del adaptador (no son cuentas reales).
ALLOWED_ACCOUNT_IDS = {"101-004-1234567-001", "101-999-0000000-001", "001-004-7654321-001"}
SECRET_KEY = re.compile(r"(TOKEN|ACCOUNT|KEY|SECRET|PASSWORD|CHAT_ID)", re.I)
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ruta de Windows con usuario", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+")),
    ("ruta de usuario Unix", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("correo", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("clave de Google", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("clave tipo sk-", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("token de GitHub", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}")),
    ("cuenta OANDA", re.compile(r"\b\d{3}-\d{3}-\d{7,8}-\d{3}\b")),
)


def _local_markers() -> list[str]:
    """Nombre de usuario de esta máquina (si es suficientemente específico)."""
    user = getpass.getuser().strip()
    return [user] if len(user) >= 4 else []


def iter_sources(root: Path) -> Iterable[Path]:
    for entry in INCLUDE:
        src = root / entry
        if src.is_file():
            yield src
        elif src.is_dir():
            for path in sorted(src.rglob("*")):
                rel_parts = path.relative_to(root).parts
                if any(part in EXCLUDE_DIRS for part in rel_parts) or not path.is_file():
                    continue
                if path.name in EXCLUDE_FILES or path.suffix == ".pyc":
                    continue
                yield path


def scan_text(rel: str, text: str, markers: Sequence[str]) -> list[str]:
    findings = []
    for label, pattern in PATTERNS:
        for m in pattern.finditer(text):
            if label == "correo" and m.group(0).lower() in ALLOWED_EMAILS:
                continue
            if label == "cuenta OANDA" and m.group(0) in ALLOWED_ACCOUNT_IDS:
                continue
            findings.append(f"{rel}: {label}: {m.group(0)[:60]}")
    lowered = text.lower()
    for marker in markers:
        if marker.lower() in lowered:
            findings.append(f"{rel}: nombre de usuario local")
    return findings


def scan_env_template(rel: str, text: str) -> list[str]:
    """La plantilla solo se admite si todo campo de tipo clave, token o cuenta está vacío."""
    findings = []
    for line in text.splitlines():
        m = re.match(r"\s*([A-Z_]+)\s*=\s*(.*)$", line)
        if m and SECRET_KEY.search(m.group(1)) and m.group(2).strip():
            findings.append(f"{rel}: valor en un campo secreto ({m.group(1)})")
    return findings


def scan_file(path: Path, rel: str, markers: Sequence[str]) -> list[str]:
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name in EXCLUDE_FILES:
        return [f"{rel}: archivo de datos o sello no distribuible"]
    if path.name == ".env.example":
        return scan_env_template(rel, path.read_text(encoding="utf-8"))
    if path.name.startswith(".env"):
        return [f"{rel}: archivo de secretos"]
    data = path.read_bytes()
    text = (
        data.decode("latin-1")
        if path.suffix.lower() in BINARY_SUFFIXES
        else data.decode("utf-8", errors="replace")
    )
    return scan_text(rel, text, markers)


def safeguards_markdown(catalogue: dict) -> str:
    """Módulos que implementa cada salvaguarda, derivados del catálogo de mutantes."""
    from gold_quant_bot.paper.labels import safeguard_label

    modules: dict[str, set[str]] = {}
    for mutant in catalogue["mutants"]:
        modules.setdefault(mutant["safeguard"], set()).add(mutant["module"])
    lines = [
        "# Safeguards and the modules that implement them",
        "",
        "Generated from `paper/mutations/catalogue.json` by"
        " `paper/scripts/build_replication_package.py`",
        "(Table 1 of the paper reports the mutation-testing results for each safeguard).",
        "",
        "| Safeguard | Modules |",
        "|---|---|",
    ]
    for sg in sorted(modules, key=safeguard_label):
        paths = ", ".join(f"`{m}`" for m in sorted(modules[sg]))
        lines.append(f"| {safeguard_label(sg)} | {paths} |")
    return "\n".join(lines) + "\n"


KEEP_IN_OUTPUT = {".git"}
# Notas que el paquete antepone a un archivo copiado (el original queda íntegro debajo).
PACKAGE_NOTES: dict[str, str] = {
    "AGENTS.md": (
        "> **Nota del paquete de replicación:** Este archivo se conserva tal como se utilizó en el"
        " repositorio de desarrollo. Por ello mantiene referencias a archivos internos omitidos"
        " (`CLAUDE.md`, `GEMINI.md`, `PROGRESS.md`) y a componentes operativos ajenos al artículo"
        " (monitoreo, notificaciones y Docker). Todos los planes, hipótesis y cambios generados por"
        " los agentes estuvieron sujetos a la revisión y aprobación explícita de los autores.\n\n"
    ),
}


def clear_output(out: Path) -> None:
    """Borra el contenido de `out` salvo `KEEP_IN_OUTPUT` (el repositorio git publicado)."""
    out.mkdir(parents=True, exist_ok=True)
    for child in out.iterdir():
        if child.name in KEEP_IN_OUTPUT:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def build(root: Path, out: Path) -> tuple[list[str], list[str]]:
    """Copia y escanea. Devuelve (archivos copiados, hallazgos).

    Vacía `out` antes de copiar, pero conserva `out/.git`: la carpeta es también el repositorio
    publicado en GitHub y su historial no se borra al regenerar el paquete.
    """
    clear_output(out)
    markers = _local_markers()
    copied: list[str] = []
    findings: list[str] = []
    for src in iter_sources(root):
        rel = src.relative_to(root).as_posix()
        findings.extend(scan_file(src, rel, markers))
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if rel in PACKAGE_NOTES:
            dst.write_bytes(PACKAGE_NOTES[rel].encode("utf-8") + src.read_bytes())
        copied.append(rel)
    catalogue_path = root / CATALOGUE
    if catalogue_path.exists():
        catalogue = json.loads(catalogue_path.read_text(encoding="utf-8"))
        (out / "SAFEGUARDS.md").write_text(
            safeguards_markdown(catalogue), encoding="utf-8", newline="\n"
        )
        copied.append("SAFEGUARDS.md")
    if README_SOURCE.exists():
        shutil.copy2(README_SOURCE, out / "README.md")
        copied.append("README.md")
        findings.extend(scan_file(out / "README.md", "README.md", markers))
    lines = []
    for rel in sorted(copied):
        digest = hashlib.sha256((out / rel).read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return copied, findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_replication_package.py")
    parser.add_argument("--out", type=Path, default=ROOT / "replication_package")
    args = parser.parse_args(list(argv) if argv is not None else None)
    copied, findings = build(ROOT, args.out)
    for f in findings:
        print("HALLAZGO:", f)
    if findings:
        clear_output(args.out)
        print(f"{len(findings)} hallazgos: no se deja ningún paquete (se conserva .git)")
        return 1
    print(f"{len(copied)} archivos -> {args.out.name}/ (MANIFEST.sha256 incluido)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
