"""Genera `paper/references.bib` desde Crossref / Open Library / actas y lo verifica.

Uso:
    .venv\\Scripts\\python paper\\scripts\\build_references.py
    .venv\\Scripts\\python paper\\scripts\\build_references.py --verificar

Escribe además `paper/data/references_check.json` con el resultado de cada comprobación.
`--verificar` regenera en memoria, exige que el `.bib` sea idéntico y que todas las
comprobaciones pasen; no escribe nada. Sale con código 1 si algo falla.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gold_quant_bot.paper.references import REFERENCES, build_bibliography, http_get

BIB_PATH = Path("paper/references.bib")
CHECK_PATH = Path("paper/data/references_check.json")


def cached_fetch() -> object:
    cache: dict[str, bytes] = {}

    def fetch(url: str) -> bytes:
        if url not in cache:
            cache[url] = http_get(url)
        return cache[url]

    return fetch


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python paper/scripts/build_references.py")
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    text, results = build_bibliography(REFERENCES, cached_fetch())  # type: ignore[arg-type]
    failed = [r for r in results if not r.ok]
    for r in failed:
        print(f"FALLA {r.key} ({r.method}): {r.detail}")
    if args.verificar:
        stored = BIB_PATH.read_text(encoding="utf-8") if BIB_PATH.exists() else ""
        same = stored.replace("\r\n", "\n") == text  # Git puede convertir a CRLF
        if not same:
            print("El .bib regenerado difiere del guardado")
        ok = same and not failed
        print("REPRODUCIDO" if ok else "NO COINCIDE")
        return 0 if ok else 1
    if failed:
        print("No se escribe nada: hay referencias que no se verifican")
        return 1
    BIB_PATH.write_text(text, encoding="utf-8", newline="\n")
    CHECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_references": len(results),
        "results": [
            {"key": r.key, "method": r.method, "ok": r.ok, "detail": r.detail, "source": r.source}
            for r in results
        ],
    }
    CHECK_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(results)} referencias verificadas -> {BIB_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
