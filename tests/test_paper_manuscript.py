"""Comprobador estático del manuscrito: cifras a mano, resumen, citas y macros."""

from __future__ import annotations

from pathlib import Path

import pytest

from paper.scripts.check_manuscript import check

BIB = "@article{a_key,\n  title = {{T}},\n}\n"
MACROS = "\\newcommand{\\TrialFourSharpe}{0.116}\n"
ABSTRACT = " ".join(["word"] * 160)


def doc(body: str, abstract: str = ABSTRACT, keywords: str = "a, b, c, d") -> str:
    return (
        "\\documentclass{sn-jnl}\n\\begin{document}\n"
        f"\\abstract{{{abstract}}}\n\\keywords{{{keywords}}}\n\\maketitle\n{body}\n"
        "\\end{document}\n"
    )


def test_clean_document_passes() -> None:
    rep = check(
        doc("Sharpe of \\TrialFourSharpe{} in trial 4 \\citep{a_key}."), BIB, MACROS, final=True
    )
    assert rep.errors == []


def test_hand_written_number_is_an_error() -> None:
    rep = check(doc("The Sharpe ratio was 0.116 \\citep{a_key}."), BIB, MACROS, final=False)
    assert any("Cifra escrita a mano" in e for e in rep.errors)


def test_abstract_and_keyword_limits() -> None:
    short = check(doc("x \\citep{a_key}", abstract="too short"), BIB, MACROS, final=False)
    assert any("Resumen" in e for e in short.errors)
    many = check(doc("x \\citep{a_key}", keywords="a, b, c, d, e, f, g"), BIB, MACROS, final=False)
    assert any("palabras clave" in e for e in many.errors)


def test_pending_and_uncited_are_warnings_until_final() -> None:
    body = "Value \\pending{trial2_cost}."
    draft = check(doc(body), BIB, MACROS, final=False)
    assert draft.errors == [] and len(draft.warnings) == 2
    final = check(doc(body), BIB, MACROS, final=True)
    assert len(final.errors) == 2


def test_missing_citation_and_undefined_macro() -> None:
    rep = check(doc("See \\citet{nope} and \\TrialNineSharpe{}."), BIB, MACROS, final=False)
    assert any("nope" in e for e in rep.errors)
    assert any("TrialNineSharpe" in e for e in rep.errors)


@pytest.mark.parametrize("name", ["main.tex", "main_esp.tex"])
def test_real_manuscript_has_no_errors_in_final_mode(name: str) -> None:
    root = Path("paper")
    if not (root / name).exists():
        pytest.skip("El manuscrito no forma parte del repositorio publicado")
    rep = check(
        (root / name).read_text(encoding="utf-8"),
        (root / "references.bib").read_text(encoding="utf-8"),
        (root / "tables" / "macros.tex").read_text(encoding="utf-8")
        + (root / "tables" / "macros_text.tex").read_text(encoding="utf-8"),
        final=True,
    )
    assert rep.errors == []
