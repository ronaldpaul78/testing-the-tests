"""Bibliografía del artículo generada y verificada contra fuentes externas.

Ninguna referencia se escribe a mano: cada entrada de `paper/references.bib` se construye
a partir de los metadatos de Crossref (por DOI). Las pocas obras sin DOI se verifican por
otra vía declarada: ISBN en Open Library (libros) o el título exacto en la página oficial
de las actas (NeurIPS). El módulo no envía ningún dato personal: solo DOI, ISBN o URL
públicos, con un User-Agent genérico.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

USER_AGENT = "paper-reference-check/1.0 (research; no contact)"
CROSSREF_WORK = "https://api.crossref.org/works/{doi}"
OPENLIBRARY_ISBN = "https://openlibrary.org/isbn/{isbn}.json"
TITLE_MIN_RATIO = 0.92

Fetcher = Callable[[str], bytes]


def http_get(url: str) -> bytes:
    """GET con User-Agent genérico (sin datos personales) y tiempo límite."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return bytes(resp.read())


@dataclass(frozen=True)
class RefSpec:
    """Una referencia: clave BibTeX y cómo se obtiene/verifica.

    `doi`: metadatos de Crossref. Sin DOI: `manual` con los campos y `isbn` (Open Library)
    o `url` (el título exacto debe aparecer en la página).
    """

    key: str
    doi: str | None = None
    isbn: str | None = None
    url: str | None = None
    manual: Mapping[str, str] = field(default_factory=dict)
    entry_type: str | None = None


# Lista única de referencias del artículo (PLAN_PAPER.md §6). DOI comprobados en Crossref.
REFERENCES: tuple[RefSpec, ...] = (
    RefSpec("bailey_dsr", doi="10.3905/jpm.2014.40.5.094"),
    RefSpec("bailey_sref", doi="10.21314/jor.2012.255"),
    RefSpec("bailey_pseudo", doi="10.1090/noti1105"),
    RefSpec("bailey_pbo", doi="10.21314/jcf.2016.322"),
    RefSpec("harvey_cross", doi="10.1093/rfs/hhv059"),
    RefSpec("harvey_backtesting", doi="10.3905/jpm.2015.42.1.013"),
    RefSpec("harvey_presidential", doi="10.1111/jofi.12530"),
    RefSpec("white_reality", doi="10.1111/1468-0262.00152"),
    RefSpec("hansen_spa", doi="10.1198/073500105000000063"),
    RefSpec("sullivan_snooping", doi="10.1111/0022-1082.00163"),
    RefSpec("lo_sharpe", doi="10.2469/faj.v58.n4.2453"),
    RefSpec(
        "lopezdeprado_afml",
        isbn="9781119482086",
        entry_type="book",
        manual={
            "author": "L{\\'o}pez de Prado, Marcos",
            "title": "Advances in Financial Machine Learning",
            "publisher": "Wiley",
            "address": "Hoboken, NJ",
            "year": "2018",
            "isbn": "978-1-119-48208-6",
        },
    ),
    RefSpec("bergmeir_cv", doi="10.1016/j.ins.2011.12.028"),
    RefSpec("arlot_cv", doi="10.1214/09-ss054"),
    RefSpec("kaufman_leakage", doi="10.1145/2382577.2382579"),
    RefSpec("kapoor_leakage", doi="10.1016/j.patter.2023.100804"),
    RefSpec("kalman_filter", doi="10.1115/1.3662552"),
    RefSpec("rauch_smoother", doi="10.2514/3.3166"),
    RefSpec("rabiner_hmm", doi="10.1109/5.18626"),
    RefSpec("hamilton_regime", doi="10.2307/1912559"),
    RefSpec("page_cusum", doi="10.1093/biomet/41.1-2.100"),
    RefSpec("hurst_storage", doi="10.1061/taceat.0006518"),
    RefSpec("lo_varianceratio", doi="10.1093/rfs/1.1.41"),
    RefSpec("moskowitz_tsmom", doi="10.1016/j.jfineco.2011.11.003"),
    RefSpec("hurst_trend", doi="10.3905/jpm.2017.44.1.015"),
    RefSpec("demiguel_naive", doi="10.1093/rfs/hhm075"),
    RefSpec("barber_hazardous", doi="10.1111/0022-1082.00226"),
    RefSpec(
        "ke_lightgbm",
        url="https://papers.nips.cc/paper_files/paper/2017/hash/"
        "6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
        entry_type="inproceedings",
        manual={
            "author": "Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and "
            "Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan",
            "title": "{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree",
            "booktitle": "Advances in Neural Information Processing Systems 30",
            "year": "2017",
        },
    ),
    # Preprint de arXiv (su DOI es de DataCite, no de Crossref): se verifica en la página de arXiv.
    RefSpec(
        "chan_quantcortex",
        url="https://arxiv.org/abs/2611.39297",
        entry_type="misc",
        manual={
            "author": "Chan, Jimmy and Lee, Kevin",
            "title": "{QuantCortex}: Auditing Financial ML Backtests with Evaluation Contracts "
            "and Executable Checks",
            "year": "2026",
            "doi": "10.48550/arXiv.2611.39297",
            "note": "arXiv preprint arXiv:2611.39297",
        },
    ),
    RefSpec("harris_numpy", doi="10.1038/s41586-020-2649-2"),
    RefSpec("goldberg_floating", doi="10.1145/103162.103163"),
    RefSpec("demmel_summation", doi="10.1109/tc.2014.2345391"),
    RefSpec("jia_mutation", doi="10.1109/tse.2010.62"),
    RefSpec("corazza_trading", doi="10.1007/s10287-024-00506-1"),
    RefSpec("wang_strategyportfolios", doi="10.1007/s10287-023-00497-5"),
    RefSpec("brabazon_evolving", doi="10.1007/s10287-004-0018-5"),
)

_LATEX_ACCENTS = {"'": "́", "`": "̀", '"': "̈", "^": "̂", "~": "̃", "c": "̧"}
_UNICODE_TO_LATEX = {
    "…": "\\ldots{}",
    "–": "--",
    "—": "---",
    "‐": "-",
    "‑": "-",
    "‘": "`",
    "’": "'",
    "“": "``",
    "”": "''",
    " ": " ",
}
_ENTRY_TYPES = {
    "journal-article": "article",
    "proceedings-article": "inproceedings",
    "book": "book",
    "book-chapter": "incollection",
}


def latex_to_text(value: str) -> str:
    """Convierte acentos LaTeX simples (``{\\'o}``, ``\\"u``) a Unicode y quita llaves."""

    def accent(match: re.Match[str]) -> str:
        return unicodedata.normalize("NFC", match.group(2) + _LATEX_ACCENTS[match.group(1)])

    out = re.sub(r"\{?\\([`'\"^~c])\{?([A-Za-z])\}?\}?", accent, value)
    out = out.replace("\\ldots{}", "…").replace("\\&", "&")
    return out.replace("{", "").replace("}", "")


def normalize(text: str) -> str:
    """Minúsculas, sin acentos, sin etiquetas HTML ni puntuación; espacios simples."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", latex_to_text(text)))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def similarity(a: str, b: str) -> float:
    """Proporción de coincidencia de dos títulos normalizados (difflib)."""
    from difflib import SequenceMatcher

    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def to_latex(text: str) -> str:
    """Texto de Crossref a LaTeX seguro: sin HTML, entidades resueltas y caracteres especiales."""
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\s+", " ", text).strip()
    for src, dst in _UNICODE_TO_LATEX.items():
        text = text.replace(src, dst)
    return re.sub(r"(?<!\\)([&%#_$])", r"\\\1", text)


def _years(message: Mapping[str, Any]) -> set[int]:
    years: set[int] = set()
    for key in ("issued", "published-print", "published-online", "published"):
        parts = (message.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            years.add(int(parts[0][0]))
    return years


def _year(message: Mapping[str, Any]) -> int:
    for key in ("published-print", "issued", "published-online"):
        parts = (message.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    raise ValueError("Crossref no da año")


def crossref_message(doi: str, fetch: Fetcher = http_get) -> dict[str, Any]:
    """Metadatos de Crossref de un DOI (`message`)."""
    payload = json.loads(fetch(CROSSREF_WORK.format(doi=doi)))
    message = payload["message"]
    if str(message.get("DOI", "")).lower() != doi.lower():
        raise ValueError(f"Crossref devolvió otro DOI para {doi}")
    return dict(message)


def bib_fields_from_crossref(message: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """Tipo de entrada y campos BibTeX a partir de un registro de Crossref."""
    entry_type = _ENTRY_TYPES.get(str(message.get("type")), "misc")
    authors = []
    for a in message.get("author", []):
        family = to_latex(str(a.get("family", "")).strip())
        given = to_latex(str(a.get("given", "")).strip())
        if family.isupper() and len(family) > 1:
            family = family.title()
        if given.isupper() and len(given.replace('.', '').replace(' ', '')) > 1:
            given = given.title()
        authors.append(f"{family}, {given}" if given else family)
    title = to_latex((message.get("title") or [""])[0])
    if title.isupper():
        title = title.title()
    fields: dict[str, str] = {
        "author": " and ".join(authors),
        "title": "{" + title + "}",
        "year": str(_year(message)),
        "doi": str(message["DOI"]).lower(),
    }
    container = to_latex((message.get("container-title") or [""])[0])
    if container:
        fields["journal" if entry_type == "article" else "booktitle"] = container
    for src, dst in (("volume", "volume"), ("issue", "number"), ("page", "pages")):
        value = message.get(src)
        if value and str(value).strip().lower() != "none":
            fields[dst] = str(value).replace("-", "--") if dst == "pages" else str(value)
    publisher = message.get("publisher")
    if entry_type in ("book", "incollection") and publisher:
        fields["publisher"] = to_latex(str(publisher))
    return entry_type, fields


def render_entry(key: str, entry_type: str, fields: Mapping[str, str]) -> str:
    """Una entrada BibTeX con campos en orden fijo (salida determinista)."""
    order = ("author", "title", "journal", "booktitle", "year", "volume", "number", "pages",
             "publisher", "address", "isbn", "doi", "url", "note")
    lines = [f"@{entry_type}{{{key},"]
    for name in order:
        if fields.get(name):
            lines.append(f"  {name} = {{{fields[name]}}},")
    lines.append("}")
    return "\n".join(lines)


@dataclass(frozen=True)
class CheckResult:
    key: str
    method: str
    ok: bool
    detail: str
    source: dict[str, Any]


def _first_family(author_field: str) -> str:
    first = author_field.split(" and ")[0]
    return normalize(first.split(",")[0])


def verify_spec(
    spec: RefSpec, fields: Mapping[str, str], fetch: Fetcher = http_get
) -> CheckResult:
    """Comprueba título, primer autor y año de una entrada contra su fuente externa."""
    title = fields.get("title", "")
    if spec.doi:
        msg = crossref_message(spec.doi, fetch)
        src_title = (msg.get("title") or [""])[0]
        src_family = normalize(str((msg.get("author") or [{}])[0].get("family", "")))
        problems = []
        ratio = similarity(title, src_title)
        if ratio < TITLE_MIN_RATIO:
            problems.append(f"título {ratio:.3f}")
        if _first_family(fields.get("author", "")) != src_family:
            problems.append("primer autor")
        if int(fields.get("year", "0")) not in _years(msg):
            problems.append("año")
        source = {"doi": spec.doi, "title": src_title, "years": sorted(_years(msg))}
        return CheckResult(spec.key, "crossref", not problems, "; ".join(problems) or "ok", source)
    if spec.isbn:
        book = json.loads(fetch(OPENLIBRARY_ISBN.format(isbn=spec.isbn)))
        problems = []
        if similarity(title, str(book.get("title", ""))) < TITLE_MIN_RATIO:
            problems.append("título")
        if fields.get("year", "") not in str(book.get("publish_date", "")):
            problems.append("año")
        source = {
            "isbn": spec.isbn,
            "title": book.get("title"),
            "publish_date": book.get("publish_date"),
        }
        detail = "; ".join(problems) or "ok"
        return CheckResult(spec.key, "openlibrary", not problems, detail, source)
    if spec.url:
        page = html.unescape(fetch(spec.url).decode("utf-8", "replace"))
        found = normalize(title) in normalize(page)
        source = {"url": spec.url, "title_found": found}
        return CheckResult(spec.key, "url", found, "ok" if found else "título ausente", source)
    return CheckResult(spec.key, "none", False, "sin DOI, ISBN ni URL", {})


def build_bibliography(
    specs: Sequence[RefSpec] = REFERENCES, fetch: Fetcher = http_get
) -> tuple[str, list[CheckResult]]:
    """Genera el texto de `references.bib` y verifica cada entrada. Orden = orden de `specs`."""
    keys = [s.key for s in specs]
    if len(keys) != len(set(keys)):
        raise ValueError("Claves de referencia duplicadas")
    entries: list[str] = []
    results: list[CheckResult] = []
    for spec in specs:
        if spec.doi:
            entry_type, fields = bib_fields_from_crossref(crossref_message(spec.doi, fetch))
        else:
            entry_type = spec.entry_type or "misc"
            fields = dict(spec.manual)
            if spec.url:
                fields["url"] = spec.url
        result = verify_spec(spec, fields, fetch)
        results.append(result)
        entries.append(render_entry(spec.key, entry_type, fields))
    header = (
        "% Auto-generated by paper/scripts/build_references.py from Crossref metadata\n"
        "% (DOI), Open Library (ISBN) or the official proceedings page (URL).\n"
        "% Do not edit by hand.\n\n"
    )
    return header + "\n\n".join(entries) + "\n", results
