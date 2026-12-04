"""Retorno total hacia delante y lectura verificada de la caché de Yahoo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.data.total_return import total_return_index
from gold_quant_bot.data.yahoo_chart import load_cached_payload, parse_chart


def idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-02 14:30", periods=n, freq="B", tz="UTC")


def test_dividend_is_added_on_its_ex_date() -> None:
    i = idx(4)
    close = pd.Series([100.0, 101.0, 99.0, 99.0], index=i)
    dist = pd.Series([0.0, 0.0, 2.0, 0.0], index=i)  # el precio cae en la fecha ex
    tr = total_return_index(close, dist)
    np.testing.assert_allclose(tr.to_numpy(), [1.0, 1.01, 1.01 * (101 / 101), 1.01])


def test_missing_closes_are_skipped() -> None:
    i = idx(4)
    tr = total_return_index(pd.Series([100.0, np.nan, 110.0, 121.0], index=i))
    assert np.isnan(tr.iloc[1])
    np.testing.assert_allclose(tr.dropna().to_numpy(), [1.0, 1.1, 1.21])


def test_truncation_is_exact() -> None:
    rng = np.random.default_rng(0)
    i = idx(400)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=i)
    dist = pd.Series(np.where(np.arange(400) % 21 == 5, 0.3, 0.0), index=i)
    full = total_return_index(close, dist)
    for k in (1, 50, 399):
        pd.testing.assert_series_equal(
            total_return_index(close.iloc[:k], dist.iloc[:k]), full.iloc[:k], check_exact=True
        )


def test_index_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        total_return_index(pd.Series([1.0], index=idx(1)), pd.Series([0.0], index=idx(2)[1:]))


def payload(timestamps: list[int], dividends: dict[str, dict]) -> dict:
    n = len(timestamps)
    return {
        "chart": {
            "result": [
                {
                    "timestamp": timestamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0] * n,
                                "high": [101.0] * n,
                                "low": [99.0] * n,
                                "close": [100.0] * n,
                                "volume": [1] * n,
                            }
                        ],
                        "adjclose": [{"adjclose": [99.0] * n}],
                    },
                    "events": {"dividends": dividends},
                }
            ]
        }
    }


def test_parse_maps_dividends_to_sessions() -> None:
    ts = [1704205800, 1704292200, 1704378600]  # 2, 3 y 4 de enero de 2024, 09:30 NY
    p = payload(ts, {"x": {"amount": 0.5, "date": 1704292200}})
    bars, dist = parse_chart(p)
    assert bars.index[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC")
    assert dist.tolist() == [0.0, 0.5, 0.0]


def test_parse_rejects_dividend_outside_sessions() -> None:
    p = payload([1704205800], {"x": {"amount": 0.5, "date": 1704378600}})
    with pytest.raises(ValueError, match="fuera"):
        parse_chart(p)


def test_cached_payload_hash_is_verified(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    content = json.dumps(payload([1704205800], {})).encode()
    (raw / "yahoo_X.json").write_bytes(content)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"yahoo_X": {"sha256": hashlib.sha256(content).hexdigest()}}))
    assert "chart" in load_cached_payload("yahoo_X", raw, manifest)
    (raw / "yahoo_X.json").write_bytes(content + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_cached_payload("yahoo_X", raw, manifest)
