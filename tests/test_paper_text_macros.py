"""Macros de texto del manuscrito: origen, formato y verificación contra la fuente."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from paper.scripts.build_text_macros import SPEC, build, integer, num, render

SUMMARY = Path("paper/metrics_summary.json")
LOG = Path("experiments/log.csv")
pytestmark = pytest.mark.skipif(
    not SUMMARY.exists() or not LOG.exists(), reason="Requiere metrics_summary.json y log.csv"
)


def test_number_formatting_uses_typographic_minus() -> None:
    assert num(-5.22, 2) == "$-$5.22"
    assert num(-0.0001, 2) == "0.00"
    assert num(0.1161157, 3) == "0.116"
    assert integer(29.6) == "30"


def test_every_macro_has_a_documented_source_and_valid_name() -> None:
    for name, (source, _) in SPEC.items():
        assert re.fullmatch(r"[A-Za-z]+", name)
        assert source.strip()


def test_values_match_the_sources() -> None:
    ms = json.loads(SUMMARY.read_text(encoding="utf-8"))
    log = pd.read_csv(LOG)
    macros = build(ms, log)
    config4 = json.loads(log.loc[log["n_trials"] == 4, "config"].iloc[0])
    assert macros["WfSplits"] == str(config4["n_splits"])
    assert macros["GapDays"] == integer(
        ms["data_audit"]["xau"]["1h"]["longest_hole"]["duration_days"]
    )
    distinguishable = sum(
        1
        for r in ms["noise_floor"]["summary"].values()
        if r["sharpe_annualized"]["distinguishable"] is True
    )
    assert macros["NoiseDistinguishableSharpe"] == str(distinguishable)
    years = ms["trial5"]["scenarios"]["base"]["years"]
    assert macros["TrialFivePositiveYears"] == str(sum(1 for y in years if y["estrategia"] > 0))


def test_generated_file_is_up_to_date_and_unique() -> None:
    ms = json.loads(SUMMARY.read_text(encoding="utf-8"))
    text = render(build(ms, pd.read_csv(LOG)))
    stored = Path("paper/tables/macros_text.tex").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert stored == text
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text)
    other = re.findall(
        r"\\newcommand\{\\([A-Za-z]+)\}",
        Path("paper/tables/macros.tex").read_text(encoding="utf-8"),
    )
    assert len(names) == len(set(names))
    assert not set(names) & set(other), "Una macro de texto repite una macro del Bloque 2"
