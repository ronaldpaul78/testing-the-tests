"""Pruebas del cargador Parquet/CSV (`gold_quant_bot.data.fetcher`).

Los archivos en ``tests/fixtures/`` contienen velas sintéticas de ejemplo para
verificar el parseo de formatos Dukascopy y genérico OHLCV y las validaciones
anti-leakage (UTC estricto, orden, sin duplicados y sin velas futuras).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gold_quant_bot.data.fetcher import (
    load_csv,
    load_ohlcv,
    load_parquet,
    save_parquet,
    validate_ohlcv,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
DUKASCOPY_FIXTURE = FIXTURES_DIR / "xauusd_dukascopy_sample.csv"
GENERIC_FIXTURE = FIXTURES_DIR / "xauusd_generic_sample.csv"


def test_load_dukascopy_fixture_csv() -> None:
    df = load_ohlcv(DUKASCOPY_FIXTURE)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing
    assert not df.index.has_duplicates
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 10
    # 01.03.2024 debe interpretarse como 1 de marzo (día/mes/año), no 3 de enero.
    assert df.index[0] == pd.Timestamp("2024-03-01 00:00:00", tz="UTC")
    assert df.index[-1] == pd.Timestamp("2024-03-01 02:15:00", tz="UTC")


def test_dukascopy_and_generic_fixtures_match_exactly() -> None:
    duka = load_csv(DUKASCOPY_FIXTURE, source_format="dukascopy")
    generic = load_csv(GENERIC_FIXTURE, source_format="generic")
    pd.testing.assert_frame_equal(duka, generic, check_exact=True)


def test_dukascopy_semicolon_and_gmt_suffix(tmp_path: Path) -> None:
    csv_path = tmp_path / "duka_semi.csv"
    csv_path.write_text(
        "Gmt time;Open;High;Low;Close;Volume\n"
        "01.03.2024 00:15:00.000 GMT;2044.95;2045.80;2044.40;2045.30;98.0\n"
        "01.03.2024 00:00:00.000 GMT;2044.10;2045.25;2043.80;2044.95;120.5\n",
        encoding="utf-8",
    )
    df = load_ohlcv(csv_path)
    # También verifica que las filas desordenadas salen ordenadas.
    assert df.index.tolist() == [
        pd.Timestamp("2024-03-01 00:00:00", tz="UTC"),
        pd.Timestamp("2024-03-01 00:15:00", tz="UTC"),
    ]


def test_dukascopy_local_time_with_gmt_offset(tmp_path: Path) -> None:
    # Exportación "Local time": 09:00 en GMT-0500 (Nueva York, invierno) == 14:00 UTC,
    # y la fecha es día.mes.año (2 de enero, no 1 de febrero).
    csv_path = tmp_path / "duka_local.csv"
    csv_path.write_text(
        "Local time,Open,High,Low,Close,Volume\n"
        "02.01.2024 09:00:00.000 GMT-0500,2060.0,2061.0,2059.0,2060.5,10\n"
        "10.07.2024 09:00:00.000 GMT-0400,2370.0,2372.0,2369.0,2371.5,12\n"
        "10.07.2024 17:00:00.000 GMT+0300,2371.0,2372.0,2370.0,2371.5,8\n",
        encoding="utf-8",
    )
    df = load_ohlcv(csv_path)
    assert df.index.tolist() == [
        pd.Timestamp("2024-01-02 14:00:00", tz="UTC"),
        pd.Timestamp("2024-07-10 13:00:00", tz="UTC"),
        pd.Timestamp("2024-07-10 14:00:00", tz="UTC"),
    ]


def test_generic_naive_timestamp_rejected_without_source_tz(tmp_path: Path) -> None:
    csv_path = tmp_path / "naive.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close\n"
        "2024-03-01 10:00:00,2040.0,2041.0,2039.5,2040.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zona horaria"):
        load_ohlcv(csv_path)


def test_generic_naive_timestamp_converted_with_source_tz(tmp_path: Path) -> None:
    csv_path = tmp_path / "ny_local.csv"
    # 2024-07-10 está en EDT (UTC-4): 10:00 NY == 14:00 UTC.
    csv_path.write_text(
        "timestamp,open,high,low,close\n"
        "2024-07-10 10:00:00,2370.0,2372.0,2369.0,2371.5\n",
        encoding="utf-8",
    )
    df = load_ohlcv(csv_path, source_tz="America/New_York")
    assert df.index[0] == pd.Timestamp("2024-07-10 14:00:00", tz="UTC")


def test_generic_mixed_offset_iso_timestamps(tmp_path: Path) -> None:
    csv_path = tmp_path / "offsets.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close\n"
        "2024-01-10T10:00:00-05:00,2030.0,2031.0,2029.5,2030.5\n"
        "2024-07-10T10:00:00-04:00,2370.0,2372.0,2369.0,2371.5\n",
        encoding="utf-8",
    )
    df = load_ohlcv(csv_path)
    assert df.index.tolist() == [
        pd.Timestamp("2024-01-10 15:00:00", tz="UTC"),
        pd.Timestamp("2024-07-10 14:00:00", tz="UTC"),
    ]


def test_duplicate_timestamps_raise(tmp_path: Path) -> None:
    csv_path = tmp_path / "dups.csv"
    csv_path.write_text(
        "timestamp_utc,open,high,low,close\n"
        "2024-03-01T00:00:00Z,2044.1,2045.2,2043.8,2044.9\n"
        "2024-03-01T00:00:00Z,2044.1,2045.2,2043.8,2044.9\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicadas"):
        load_ohlcv(csv_path)


def test_future_candles_rejected_with_as_of_and_now(tmp_path: Path) -> None:
    # Caso 1: posterior a un `as_of` explícito.
    cutoff = pd.Timestamp("2024-03-01 01:00:00", tz="UTC")
    with pytest.raises(ValueError, match="futuras"):
        load_ohlcv(GENERIC_FIXTURE, as_of=cutoff)

    # Caso 2: posterior a la hora actual por defecto (año 2099).
    csv_path = tmp_path / "future.csv"
    csv_path.write_text(
        "timestamp_utc,open,high,low,close\n"
        "2099-01-01T00:00:00Z,2500.0,2501.0,2499.0,2500.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="futuras"):
        load_ohlcv(csv_path)


def test_invalid_ohlcv_values_rejected() -> None:
    idx = pd.date_range("2024-03-01", periods=2, freq="15min", tz="UTC")
    bad_high = pd.DataFrame(
        {
            "open": [2000.0, 2001.0],
            "high": [1999.0, 2002.0],
            "low": [1998.0, 2000.0],
            "close": [2000.5, 2001.5],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="incoherentes"):
        validate_ohlcv(bad_high)

    non_positive = pd.DataFrame(
        {
            "open": [0.0, 2001.0],
            "high": [2000.0, 2002.0],
            "low": [0.0, 2000.0],
            "close": [2000.5, 2001.5],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="positivos"):
        validate_ohlcv(non_positive)

    neg_vol = pd.DataFrame(
        {
            "open": [2000.0, 2001.0],
            "high": [2001.0, 2002.0],
            "low": [1999.0, 2000.0],
            "close": [2000.5, 2001.5],
            "volume": [10.0, -1.0],
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="volumen"):
        validate_ohlcv(neg_vol)


def test_parquet_roundtrip_and_naive_index_handling(tmp_path: Path) -> None:
    expected = load_ohlcv(GENERIC_FIXTURE)
    pq_path = tmp_path / "xau_15m.parquet"
    save_parquet(expected, pq_path)

    loaded = load_ohlcv(pq_path)
    pd.testing.assert_frame_equal(loaded, expected, check_exact=True)

    # Parquet con índice naive debe rechazarse sin `source_tz` y aceptarse con `source_tz`.
    naive_df = expected.copy()
    naive_df.index = naive_df.index.tz_localize(None)
    naive_pq = tmp_path / "naive.parquet"
    naive_df.to_parquet(naive_pq, index=True)

    with pytest.raises(ValueError, match="zona horaria"):
        load_parquet(naive_pq)

    recovered = load_parquet(naive_pq, source_tz="UTC")
    pd.testing.assert_frame_equal(recovered, expected, check_exact=True)

    # Parquet con columna temporal explícita en lugar de DatetimeIndex.
    col_df = expected.reset_index().rename(columns={"timestamp": "timestamp_utc"})
    col_pq = tmp_path / "col.parquet"
    col_df.to_parquet(col_pq, index=False)
    recovered_col = load_parquet(col_pq)
    pd.testing.assert_frame_equal(recovered_col, expected, check_exact=True)


def test_missing_file_and_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ohlcv(tmp_path / "no_existe.csv")

    bad_ext = tmp_path / "data.json"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Extensión"):
        load_ohlcv(bad_ext)
