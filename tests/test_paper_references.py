"""Bibliografía del artículo: generación y verificación sin red (respuestas simuladas)."""

from __future__ import annotations

import json

import pytest

from gold_quant_bot.paper.references import (
    REFERENCES,
    RefSpec,
    bib_fields_from_crossref,
    build_bibliography,
    latex_to_text,
    normalize,
    render_entry,
    to_latex,
    verify_spec,
)

DOI = "10.1000/test.1"
MESSAGE = {
    "DOI": DOI,
    "type": "journal-article",
    "title": ["The <i>Deflated</i> Sharpe Ratio &amp; Friends"],
    "author": [
        {"family": "LÓPEZ DE PRADO", "given": "MARCOS"},
        {"family": "Bailey", "given": "D."},
    ],
    "container-title": ["Journal of Tests"],
    "issued": {"date-parts": [[2013, 12]]},
    "published-print": {"date-parts": [[2014]]},
    "volume": "40",
    "issue": "5",
    "page": "94-107",
}


def fake_fetch(responses: dict[str, object]) -> object:
    def fetch(url: str) -> bytes:
        for fragment, body in responses.items():
            if fragment in url:
                return body if isinstance(body, bytes) else json.dumps(body).encode()
        raise AssertionError(f"URL inesperada: {url}")

    return fetch


def test_latex_and_normalization_roundtrip() -> None:
    assert latex_to_text("L{\\'o}pez de Prado") == "López de Prado"
    assert normalize("L{\\'o}pez  de PRADO") == normalize("López de Prado") == "lopez de prado"
    assert to_latex("A & B – C_1 …") == "A \\& B -- C\\_1 \\ldots{}"


def test_crossref_fields_are_cleaned_and_use_print_year() -> None:
    entry_type, fields = bib_fields_from_crossref(MESSAGE)
    assert entry_type == "article"
    assert fields["title"] == "{The Deflated Sharpe Ratio \\& Friends}"
    assert fields["author"] == "López De Prado, Marcos and Bailey, D."
    assert fields["year"] == "2014"
    assert fields["pages"] == "94--107"
    assert fields["number"] == "5"
    text = render_entry("k", entry_type, fields)
    assert text.startswith("@article{k,") and text.endswith("}")


def test_verify_accepts_match_and_rejects_title_author_year() -> None:
    fetch = fake_fetch({DOI: {"message": MESSAGE}})
    spec = RefSpec("k", doi=DOI)
    _, fields = bib_fields_from_crossref(MESSAGE)
    assert verify_spec(spec, fields, fetch).ok  # type: ignore[arg-type]
    for change in (
        {"title": "{A Completely Different Paper}"},
        {"author": "Smith, John and Bailey, D."},
        {"year": "1999"},
    ):
        bad = verify_spec(spec, {**fields, **change}, fetch)  # type: ignore[arg-type]
        assert not bad.ok


def test_isbn_and_url_verification() -> None:
    book = RefSpec("b", isbn="123", manual={"title": "My Book", "year": "2018", "author": "A, B"})
    good_src = fake_fetch({"123": {"title": "My book", "publish_date": "2018"}})
    ok = verify_spec(book, book.manual, good_src)  # type: ignore[arg-type]
    assert ok.ok
    bad_src = fake_fetch({"123": {"title": "Other", "publish_date": "2018"}})
    wrong = verify_spec(book, book.manual, bad_src)  # type: ignore[arg-type]
    assert not wrong.ok
    page = RefSpec("p", url="https://example.org/p", manual={"title": "{LightGBM}: Fast Trees"})
    html = b"<html><h4>LightGBM: Fast Trees</h4></html>"
    assert verify_spec(page, page.manual, fake_fetch({"example.org": html})).ok  # type: ignore[arg-type]
    assert not verify_spec(page, page.manual, fake_fetch({"example.org": b"<html>x</html>"})).ok  # type: ignore[arg-type]


def test_crossref_must_return_the_requested_doi() -> None:
    fetch = fake_fetch({DOI: {"message": {**MESSAGE, "DOI": "10.1000/other"}}})
    with pytest.raises(ValueError):
        build_bibliography([RefSpec("k", doi=DOI)], fetch)  # type: ignore[arg-type]


def test_build_is_deterministic_and_rejects_duplicate_keys() -> None:
    fetch = fake_fetch({DOI: {"message": MESSAGE}})
    a, res_a = build_bibliography([RefSpec("k", doi=DOI)], fetch)  # type: ignore[arg-type]
    b, _ = build_bibliography([RefSpec("k", doi=DOI)], fetch)  # type: ignore[arg-type]
    assert a == b and all(r.ok for r in res_a)
    with pytest.raises(ValueError):
        build_bibliography([RefSpec("k", doi=DOI), RefSpec("k", doi=DOI)], fetch)  # type: ignore[arg-type]


def test_reference_list_has_unique_keys_and_a_source_each() -> None:
    keys = [r.key for r in REFERENCES]
    assert len(keys) == len(set(keys))
    for ref in REFERENCES:
        assert ref.doi or ref.isbn or ref.url, ref.key
        if not ref.doi:
            assert {"title", "year", "author"} <= set(ref.manual), ref.key
