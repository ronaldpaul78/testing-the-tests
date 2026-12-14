"""Comprobaciones estáticas de `paper/main.tex` (sin compilar LaTeX).

Reglas del artículo y de la guía de *Computational Management Science*:
1. Resumen de 150 a 250 palabras y de 4 a 6 palabras clave.
2. Ninguna cifra escrita a mano en el texto: todo número sale de una macro generada
   (`tables/macros.tex`). Solo se admiten las cadenas de `ALLOWED_DIGIT_TOKENS`, que son
   parte del diseño del estudio (no resultados) y están justificadas una a una.
3. Ningún `\\pending{...}` (cifra a la que aún le falta macro).
4. Toda clave citada existe en `references.bib`; se informa de las entradas no citadas.
5. Toda macro de resultados usada en el texto está definida en `tables/macros.tex`.

Uso: `.venv\\Scripts\\python paper\\scripts\\check_manuscript.py [--final]`.
Sin `--final`, los `\\pending` y las entradas no citadas son avisos; con `--final`, errores.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

PAPER = Path("paper")
# Cadenas con cifras que describen el diseño, no resultados (cada una justificada):
ALLOWED_DIGIT_TOKENS = (
    "15-minute",  # temporalidad de los ensayos 1-3 (diseño)
    "5--95",  # rango de cuantiles mostrado en la figura de ruido (diseño de la figura)
    "C52",  # códigos JEL
    "C53",
    "G11",
    "G17",
    "SHA-256",  # nombre del algoritmo de huella
    "MetaTrader~5",  # nombre del producto
    "5 al 95",  # versión en español del rango de cuantiles
)
# Identificadores (no resultados): número de ensayo y filas de la ablación (R0-R6).
# Identificadores (no resultados) en inglés y en español (main_esp.tex).
ALLOWED_DIGIT_PATTERNS = (
    r"\b[Tt]rials?\s+\d(?:\s+(?:to|and)\s+\d)?\b",
    r"\b[Ee]nsayos?\s+\d(?:\s+(?:a|y)\s+\d)?\b",
    r"\bR\d\b",
    r"\bv\d+\.\d+\b",  # etiqueta del release archivado en Zenodo (v1.0)
)


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def braced_argument(tex: str, command: str) -> str | None:
    """Contenido entre llaves del primer `\\command{...}` (con llaves anidadas)."""
    start = tex.find("\\" + command + "{")
    if start < 0:
        return None
    i = start + len(command) + 2
    depth = 1
    out = []
    while i < len(tex) and depth:
        ch = tex[i]
        depth += ch == "{"
        depth -= ch == "}"
        if depth:
            out.append(ch)
        i += 1
    return "".join(out)


def words(text: str) -> int:
    text = re.sub(r"\\[A-Za-z]+\{\}", " X ", text)  # macros cuentan como una palabra
    text = re.sub(r"\$[^$]*\$", " X ", text)
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-.]*", text))


def body_text(tex: str) -> str:
    """Texto del cuerpo sin comentarios, preámbulo, comandos estructurales ni matemáticas."""
    tex = strip_comments(tex)
    abstract = braced_argument(tex, "abstract") or ""
    tex = abstract + " " + tex.split("\\maketitle", 1)[-1]
    for cmd in (
        "label",
        "ref",
        "citep",
        "citet",
        "cite",
        "input",
        "includegraphics",
        "figureorplaceholder",
        "fittable",
        "widetable",
        "bibliography",
        "pacs",
        "email",
        "affil",
        "author",
        "pending",
        "url",  # enlaces al repositorio y DOI: identificadores, no resultados
    ):
        tex = re.sub(r"\\" + cmd + r"\*?(\[[^\]]*\])*\{[^{}]*\}(\{[^{}]*\})?", " ", tex)
    tex = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?|\\end\{[^}]*\}", " ", tex)
    tex = re.sub(r"\$[^$]*\$", " ", tex)
    return tex


def check(tex: str, bib: str, macros: str, *, final: bool) -> Report:
    rep = Report()
    abstract = braced_argument(tex, "abstract") or ""
    n = words(strip_comments(abstract))
    if not 150 <= n <= 250:
        rep.errors.append(f"Resumen de {n} palabras (debe tener 150-250)")
    keywords = braced_argument(tex, "keywords") or ""
    k = len([w for w in keywords.split(",") if w.strip()])
    if not 4 <= k <= 6:
        rep.errors.append(f"{k} palabras clave (deben ser 4-6)")

    body = body_text(tex)
    for token in ALLOWED_DIGIT_TOKENS:
        body = body.replace(token, " ")
    for pattern in ALLOWED_DIGIT_PATTERNS:
        body = re.sub(pattern, " ", body)
    for m in re.finditer(r"\d", body):
        ctx = body[max(0, m.start() - 30) : m.end() + 30].replace("\n", " ")
        rep.errors.append(f"Cifra escrita a mano: ...{ctx}...")
        break_after = 20
        if len(rep.errors) > break_after:
            break

    pending = re.findall(r"\\pending\{([^}]*)\}", strip_comments(tex))
    for p in pending:
        (rep.errors if final else rep.warnings).append(f"Cifra pendiente de macro: {p}")

    cited: set[str] = set()
    for group in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", strip_comments(tex)):
        cited.update(k.strip() for k in group.split(","))
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for key in sorted(cited - bib_keys):
        rep.errors.append(f"Cita sin entrada en references.bib: {key}")
    for key in sorted(bib_keys - cited):
        (rep.errors if final else rep.warnings).append(f"Entrada no citada: {key}")

    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros))
    defined |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", tex))
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)\{\}", strip_comments(tex)))
    for name in sorted(used - defined):
        rep.errors.append(f"Macro usada y no definida: \\{name}")
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/check_manuscript.py")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--tex", default="main.tex", help="Archivo dentro de paper/")
    args = parser.parse_args(list(argv) if argv is not None else None)
    tex = (PAPER / args.tex).read_text(encoding="utf-8")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    macros = "\n".join(
        (PAPER / "tables" / name).read_text(encoding="utf-8")
        for name in ("macros.tex", "macros_text.tex")
    )
    rep = check(tex, bib, macros, final=args.final)
    for w in rep.warnings:
        print("AVISO:", w)
    for e in rep.errors:
        print("ERROR:", e)
    print("OK" if not rep.errors else f"{len(rep.errors)} errores")
    return 0 if not rep.errors else 1


if __name__ == "__main__":
    sys.exit(main())
