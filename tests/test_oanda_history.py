"""Pruebas del descargador histórico OANDA (`oanda_history.py` y `download.py`).

Todas las pruebas unitarias usan velas sintéticas y una sesión HTTP falsa en
memoria (sin red ni esperas reales). La prueba de integración real solo se ejecuta
cuando `OANDA_INTEGRATION=1` está definido en el entorno.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from gold_quant_bot.config.settings import LIVE_CONFIRM_PHRASE, Settings
from gold_quant_bot.data.download import build_parser
from gold_quant_bot.data.download import main as cli_main
from gold_quant_bot.data.fetcher import load_parquet
from gold_quant_bot.data.oanda_history import (
    DXY_INSTRUMENTS,
    OPTIONAL_AUX_INSTRUMENTS,
    DownloadResult,
    OandaClientError,
    OandaHistoryClient,
    OandaServerError,
    format_rfc3339,
    parse_candles,
)

SECRET_TOKEN = "super-secret-oanda-token-999"


def make_oanda_candle(
    ts: pd.Timestamp,
    *,
    bid_ohlc: tuple[float, float, float, float] = (2040.0, 2041.0, 2039.5, 2040.5),
    spread: float = 0.4,
    volume: int = 100,
    complete: bool = True,
    rfc3339_str: str | None = None,
) -> dict[str, Any]:
    bo, bh, bl, bc = bid_ohlc
    return {
        "complete": complete,
        "volume": volume,
        "time": rfc3339_str if rfc3339_str is not None else format_rfc3339(ts),
        "bid": {
            "o": f"{bo:.5f}",
            "h": f"{bh:.5f}",
            "l": f"{bl:.5f}",
            "c": f"{bc:.5f}",
        },
        "ask": {
            "o": f"{bo + spread:.5f}",
            "h": f"{bh + spread:.5f}",
            "l": f"{bl + spread:.5f}",
            "c": f"{bc + spread:.5f}",
        },
    }


@dataclass
class FakeResponse:
    status_code: int
    payload: Any = None
    headers: Mapping[str, str] | None = None
    text: str = ""

    def __post_init__(self) -> None:
        if self.headers is None:
            self.headers = {}

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    """Sesión HTTP en memoria que registra llamadas y devuelve respuestas en cola."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        params: Mapping[str, str | int],
        timeout: float,
    ) -> FakeResponse:
        call = {
            "url": url,
            "headers": dict(headers),
            "params": dict(params),
            "timeout": timeout,
        }
        self.calls.append(call)
        return self._handler(call)


def make_settings(*, token: str = SECRET_TOKEN, paper: bool = True) -> Settings:
    if paper:
        return Settings(_env_file=None, oanda_api_token=token, paper_trading=True)
    return Settings(
        _env_file=None,
        oanda_api_token=token,
        paper_trading=False,
        live_trading_confirm=LIVE_CONFIRM_PHRASE,
    )


def test_pagination_three_pages_no_gaps_no_duplicates() -> None:
    times = pd.date_range("2024-03-01 00:00", periods=7, freq="15min", tz="UTC")
    all_candles = [
        make_oanda_candle(ts, bid_ohlc=(2040.0 + i, 2041.0 + i, 2039.5 + i, 2040.5 + i))
        for i, ts in enumerate(times)
    ]

    # Servidor falso por páginas de 3 velas usando `from` + `count`.
    def handler(call: dict[str, Any]) -> FakeResponse:
        assert "to" not in call["params"]
        assert call["timeout"] > 0
        from_ts = pd.Timestamp(call["params"]["from"])
        count = int(call["params"]["count"])
        sliced = [c for c in all_candles if pd.Timestamp(c["time"]) >= from_ts][:count]
        return FakeResponse(200, {"candles": sliced})

    session = FakeSession(handler)
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        page_size=3,
    )

    df = client.fetch_candles("XAU_USD", "15m", times[0], times[-1] + pd.Timedelta(minutes=15))
    assert len(session.calls) == 3
    assert len(df) == 7
    assert df.index.equals(times)
    assert df.index.is_monotonic_increasing
    assert not df.index.has_duplicates


def test_end_boundary_is_half_open_exclusive() -> None:
    times = pd.date_range("2024-03-01 00:00", periods=4, freq="15min", tz="UTC")
    candles = [make_oanda_candle(ts) for ts in times]
    end_ts = times[3]  # 00:45 — la vela que abre exactamente en `end` debe quedar fuera.

    session = FakeSession(lambda _call: FakeResponse(200, {"candles": candles}))
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )

    df = client.fetch_candles("XAU_USD", "15m", times[0], end_ts)
    assert len(df) == 3
    assert end_ts not in df.index
    assert df.index.tolist() == times[:3].tolist()


def test_pagination_stops_if_server_repeats_previous_boundary_candle() -> None:
    times = pd.date_range("2024-03-01 00:00", periods=2, freq="15min", tz="UTC")
    page_counter = {"n": 0}

    def handler(_call: dict[str, Any]) -> FakeResponse:
        page_counter["n"] += 1
        if page_counter["n"] == 1:
            return FakeResponse(200, {"candles": [make_oanda_candle(t) for t in times]})
        # Simula servidor devolviendo solo la última vela repetida de la página 1.
        return FakeResponse(200, {"candles": [make_oanda_candle(times[-1])]})

    session = FakeSession(handler)
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        page_size=2,
    )
    df = client.fetch_candles(
        "XAU_USD",
        "15m",
        times[0],
        pd.Timestamp("2024-03-01 02:00", tz="UTC"),
    )
    assert len(session.calls) == 2
    assert df.index.tolist() == times.tolist()


def test_weekend_gap_terminates_when_server_returns_candle_at_or_after_end() -> None:
    saturday = pd.Timestamp("2024-03-02 00:00", tz="UTC")
    sunday = pd.Timestamp("2024-03-03 12:00", tz="UTC")
    monday_open = pd.Timestamp("2024-03-04 00:00", tz="UTC")
    session = FakeSession(
        lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(monday_open)]})
    )
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-05 00:00", tz="UTC"),
    )
    df = client.fetch_candles("XAU_USD", "15m", saturday, sunday)
    assert len(session.calls) == 1
    assert df.empty


def test_incomplete_candles_in_middle_and_end_are_discarded() -> None:
    times = pd.date_range("2024-03-01 00:00", periods=4, freq="15min", tz="UTC")
    payload = {
        "candles": [
            make_oanda_candle(times[0], complete=True),
            make_oanda_candle(times[1], complete=False),  # en medio
            make_oanda_candle(times[2], complete=True),
            make_oanda_candle(times[3], complete=False),  # al final
        ]
    }
    df = parse_candles(payload, as_of=pd.Timestamp("2024-03-02 00:00", tz="UTC"))
    assert df.index.tolist() == [times[0], times[2]]


def test_rfc3339_nanoseconds_parsed_strictly_in_utc() -> None:
    payload = {
        "candles": [
            make_oanda_candle(
                pd.Timestamp("2024-03-01 00:15:00", tz="UTC"),
                rfc3339_str="2024-03-01T00:15:00.000000000Z",
            ),
            make_oanda_candle(
                pd.Timestamp("2024-03-01 00:30:00", tz="UTC"),
                rfc3339_str="2024-03-01T00:30:00.123456789Z",
            ),
        ]
    }
    df = parse_candles(payload, as_of=pd.Timestamp("2024-03-02 00:00", tz="UTC"))
    assert str(df.index.tz) == "UTC"
    assert df.index[0] == pd.Timestamp("2024-03-01 00:15:00", tz="UTC")
    assert df.index[1] == pd.Timestamp("2024-03-01T00:30:00.123456789Z")
    assert df.index[1].microsecond == 123456
    assert df.index[1].nanosecond == 789
    assert format_rfc3339(df.index[1]) == "2024-03-01T00:30:00.123456789Z"


def test_mid_bid_ask_and_spread_calculation() -> None:
    ts = pd.Timestamp("2024-03-01 00:00:00", tz="UTC")
    payload = {
        "candles": [
            make_oanda_candle(
                ts,
                bid_ohlc=(2000.0, 2005.0, 1998.0, 2002.0),
                spread=0.6,
                volume=321,
                complete=True,
            )
        ]
    }
    df = parse_candles(payload, as_of=pd.Timestamp("2024-03-02 00:00", tz="UTC"))
    row = df.iloc[0]
    assert row["open"] == pytest.approx(2000.3)
    assert row["high"] == pytest.approx(2005.3)
    assert row["low"] == pytest.approx(1998.3)
    assert row["close"] == pytest.approx(2002.3)
    assert row["bid_close"] == pytest.approx(2002.0)
    assert row["ask_close"] == pytest.approx(2002.6)
    assert row["spread_close"] == pytest.approx(0.6)
    assert row["volume"] == pytest.approx(321.0)


def test_429_respects_retry_after_and_succeeds() -> None:
    ts = pd.Timestamp("2024-03-01 00:00:00", tz="UTC")
    responses = iter(
        [
            FakeResponse(429, headers={"Retry-After": "3.5"}, text="rate limited"),
            FakeResponse(200, {"candles": [make_oanda_candle(ts)]}),
        ]
    )
    sleeps: list[float] = []
    client = OandaHistoryClient(
        make_settings(),
        session=FakeSession(lambda _c: next(responses)),
        sleep_fn=sleeps.append,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        max_retries=2,
    )
    df = client.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(minutes=15))
    assert sleeps == [3.5]
    assert len(df) == 1


def test_500_exhausts_retries_with_exponential_backoff() -> None:
    ts = pd.Timestamp("2024-03-01 00:00:00", tz="UTC")
    sleeps: list[float] = []
    session = FakeSession(lambda _c: FakeResponse(500, text="internal server error"))
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        sleep_fn=sleeps.append,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        max_retries=3,
        base_backoff=0.5,
        max_backoff=1.5,
    )
    with pytest.raises(OandaServerError, match="500"):
        client.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(minutes=15))
    assert len(session.calls) == 4
    assert sleeps == [0.5, 1.0, 1.5]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_4xx_fails_immediately_and_never_leaks_token(status_code: int) -> None:
    ts = pd.Timestamp("2024-03-01 00:00:00", tz="UTC")
    sleeps: list[float] = []
    # Incluso si el cuerpo devolviera el token por error, debe redactarse.
    session = FakeSession(
        lambda _c: FakeResponse(
            status_code,
            {"errorMessage": f"Rejected bearer {SECRET_TOKEN}"},
        )
    )
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        sleep_fn=sleeps.append,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        max_retries=3,
    )
    assert SECRET_TOKEN not in repr(client)
    with pytest.raises(OandaClientError) as exc_info:
        client.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(minutes=15))
    assert len(session.calls) == 1
    assert sleeps == []
    assert str(status_code) in str(exc_info.value)
    assert SECRET_TOKEN not in str(exc_info.value)


def test_incremental_download_resumes_from_last_candle_and_deduplicates(tmp_path: Path) -> None:
    times = pd.date_range("2024-03-01 00:00", periods=4, freq="15min", tz="UTC")
    # Paso 1: descarga inicial de las 2 primeras velas.
    s1 = FakeSession(
        lambda _c: FakeResponse(
            200,
            {"candles": [make_oanda_candle(times[0]), make_oanda_candle(times[1], volume=100)]},
        )
    )
    c1 = OandaHistoryClient(
        make_settings(),
        session=s1,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    res1 = c1.sync_to_parquet("XAU_USD", "15m", times[0], times[2], data_dir=tmp_path)
    assert res1 == DownloadResult(
        instrument="XAU_USD",
        granularity="15m",
        path=tmp_path / "XAU_USD_15m.parquet",
        new_rows=2,
        total_rows=2,
    )

    # Paso 2: actualización incremental pide desde `times[1]` y actualiza esa frontera.
    s2 = FakeSession(
        lambda _c: FakeResponse(
            200,
            {
                "candles": [
                    make_oanda_candle(times[1], volume=222),
                    make_oanda_candle(times[2], volume=333),
                    make_oanda_candle(times[3], volume=444),
                ]
            },
        )
    )
    c2 = OandaHistoryClient(
        make_settings(),
        session=s2,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    res2 = c2.sync_to_parquet(
        "XAU_USD",
        "15m",
        times[0],
        times[3] + pd.Timedelta(minutes=15),
        data_dir=tmp_path,
    )
    assert s2.calls[0]["params"]["from"] == format_rfc3339(times[1])
    assert res2 == DownloadResult(
        instrument="XAU_USD",
        granularity="15m",
        path=tmp_path / "XAU_USD_15m.parquet",
        new_rows=2,
        total_rows=4,
    )

    final_df = load_parquet(tmp_path / "XAU_USD_15m.parquet")
    assert len(final_df) == 4
    assert not final_df.index.has_duplicates
    # Conserva el dato nuevo de la vela frontera (`volume=222`).
    assert final_df.loc[times[1], "volume"] == pytest.approx(222.0)


def test_incremental_download_with_no_new_candles_does_not_rewrite_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = pd.date_range("2024-03-01 00:00", periods=2, freq="15min", tz="UTC")
    c1 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(
            lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(t) for t in times]})
        ),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    first = c1.sync_to_parquet(
        "XAU_USD",
        "15m",
        times[0],
        times[1] + pd.Timedelta(minutes=15),
        data_dir=tmp_path,
    )
    assert first.path is not None
    original_bytes = first.path.read_bytes()

    # Si intentara escribir, fallaría la prueba.
    def forbid_write(*_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("No debía reescribirse el Parquet cuando no hay velas nuevas")

    monkeypatch.setattr("gold_quant_bot.data.oanda_history.write_parquet_atomic", forbid_write)

    # Servidor devuelve solo la última vela ya existente (sin velas nuevas > times[1]).
    c2 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(
            lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(times[1])]})
        ),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    res = c2.sync_to_parquet(
        "XAU_USD",
        "15m",
        times[0],
        pd.Timestamp("2024-03-01 03:00", tz="UTC"),
        data_dir=tmp_path,
    )
    assert res == DownloadResult(
        instrument="XAU_USD",
        granularity="15m",
        path=first.path,
        new_rows=0,
        total_rows=2,
    )
    assert first.path.read_bytes() == original_bytes


def test_empty_range_without_prior_parquet_creates_no_file_and_cli_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Fin de semana sin velas: OANDA devuelve lista vacía.
    session = FakeSession(lambda _c: FakeResponse(200, {"candles": []}))
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-04 00:00", tz="UTC"),
    )
    result = client.sync_to_parquet(
        "XAU_USD",
        "15m",
        pd.Timestamp("2024-03-02 00:00", tz="UTC"),
        pd.Timestamp("2024-03-03 00:00", tz="UTC"),
        data_dir=tmp_path,
    )
    assert result == DownloadResult(
        instrument="XAU_USD",
        granularity="15m",
        path=None,
        new_rows=0,
        total_rows=0,
    )
    assert not (tmp_path / "XAU_USD_15m.parquet").exists()

    exit_code = cli_main(
        [
            "--instruments",
            "XAU_USD",
            "--granularity",
            "15m",
            "--start",
            "2024-03-02",
            "--end",
            "2024-03-03",
            "--data-dir",
            str(tmp_path),
        ],
        client=client,
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "AVISO" in captured.err
    assert not (tmp_path / "XAU_USD_15m.parquet").exists()


def test_atomic_write_preserves_previous_parquet_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = pd.date_range("2024-03-01 00:00", periods=2, freq="15min", tz="UTC")
    c1 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(
            lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(t) for t in times]})
        ),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    res1 = c1.sync_to_parquet(
        "XAU_USD",
        "1h",
        times[0],
        times[1] + pd.Timedelta(hours=1),
        data_dir=tmp_path,
    )
    assert res1.path == tmp_path / "XAU_USD_1h.parquet"
    original_bytes = res1.path.read_bytes()

    def failing_save(*_args: Any, **_kwargs: Any) -> Path:
        raise OSError("disco lleno simulado")

    monkeypatch.setattr("gold_quant_bot.data.oanda_history.save_parquet", failing_save)

    t_next = times[1] + pd.Timedelta(hours=1)
    c2 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(
            lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(t_next)]})
        ),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    with pytest.raises(OSError, match="disco lleno"):
        c2.sync_to_parquet(
            "XAU_USD",
            "1h",
            times[0],
            t_next + pd.Timedelta(hours=1),
            data_dir=tmp_path,
        )

    assert res1.path.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["XAU_USD_1h.parquet"]


def test_invalid_granularity_and_empty_token_fail_before_any_request() -> None:
    ts = pd.Timestamp("2024-03-01 00:00", tz="UTC")
    session = FakeSession(lambda _c: FakeResponse(200, {"candles": []}))

    client_ok = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="Granularidad"):
        client_ok.fetch_candles("XAU_USD", "5m", ts, ts + pd.Timedelta(hours=1))
    assert session.calls == []

    client_no_token = OandaHistoryClient(
        make_settings(token=""),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="OANDA_API_TOKEN"):
        client_no_token.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(hours=1))
    assert session.calls == []


def test_base_url_follows_paper_trading_setting() -> None:
    ts = pd.Timestamp("2024-03-01 00:00", tz="UTC")
    practice_session = FakeSession(
        lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(ts)]})
    )
    live_session = FakeSession(
        lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(ts)]})
    )

    practice_client = OandaHistoryClient(
        make_settings(paper=True),
        session=practice_session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    live_client = OandaHistoryClient(
        make_settings(paper=False),
        session=live_session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )

    assert practice_client.base_url == "https://api-fxpractice.oanda.com"
    assert live_client.base_url == "https://api-fxtrade.oanda.com"

    practice_client.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(minutes=15))
    live_client.fetch_candles("XAU_USD", "15m", ts, ts + pd.Timedelta(minutes=15))
    assert practice_session.calls[0]["url"].startswith("https://api-fxpractice.oanda.com/")
    assert live_session.calls[0]["url"].startswith("https://api-fxtrade.oanda.com/")


def test_cli_downloads_xau_dxy_and_us10y_and_documents_utc(tmp_path: Path) -> None:
    help_text = build_parser().format_help()
    assert "UTC" in help_text

    ts = pd.Timestamp("2024-03-01 00:00", tz="UTC")
    instruments = ["XAU_USD", *DXY_INSTRUMENTS, *OPTIONAL_AUX_INSTRUMENTS]

    session = FakeSession(lambda _c: FakeResponse(200, {"candles": [make_oanda_candle(ts)]}))
    client = OandaHistoryClient(
        make_settings(),
        session=session,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )

    code = cli_main(
        [
            "--instruments",
            ",".join(instruments),
            "--granularity",
            "15m",
            "--start",
            "2024-03-01",
            "--end",
            "2024-03-01T01:00:00",
            "--data-dir",
            str(tmp_path),
        ],
        client=client,
    )
    assert code == 0
    for inst in instruments:
        assert (tmp_path / f"{inst}_15m.parquet").is_file()


def test_cli_continues_after_instrument_failure_and_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ts = pd.Timestamp("2024-03-01 00:00", tz="UTC")

    def handler(call: dict[str, Any]) -> FakeResponse:
        if "/EUR_USD/" in call["url"]:
            return FakeResponse(404, {"errorMessage": "Invalid instrument"})
        return FakeResponse(200, {"candles": [make_oanda_candle(ts)]})

    client = OandaHistoryClient(
        make_settings(),
        session=FakeSession(handler),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )

    code = cli_main(
        [
            "--instruments",
            "XAU_USD,EUR_USD,USD_JPY",
            "--granularity",
            "15m",
            "--start",
            "2024-03-01",
            "--end",
            "2024-03-01T01:00:00",
            "--data-dir",
            str(tmp_path),
        ],
        client=client,
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "EUR_USD" in captured.err
    assert (tmp_path / "XAU_USD_15m.parquet").is_file()
    assert not (tmp_path / "EUR_USD_15m.parquet").exists()
    assert (tmp_path / "USD_JPY_15m.parquet").is_file()


def test_sync_to_parquet_backfills_when_start_is_before_existing_first_candle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Parquet previo empieza en marzo (2 velas); luego se pide desde febrero.
    feb_times = pd.date_range("2024-02-29 23:30", periods=2, freq="15min", tz="UTC")
    mar_times = pd.date_range("2024-03-01 00:00", periods=2, freq="15min", tz="UTC")
    all_times = feb_times.append(mar_times)

    mar_candles = [make_oanda_candle(t, volume=100 + i) for i, t in enumerate(mar_times)]
    c1 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(lambda _c: FakeResponse(200, {"candles": mar_candles})),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    c1.sync_to_parquet(
        "XAU_USD",
        "15m",
        mar_times[0],
        mar_times[-1] + pd.Timedelta(minutes=15),
        data_dir=tmp_path,
    )

    def backfill_handler(call: dict[str, Any]) -> FakeResponse:
        assert call["params"]["from"] == format_rfc3339(feb_times[0])
        # Devuelve febrero + frontera marzo para comprobar deduplicación sin huecos.
        return FakeResponse(
            200,
            {
                "candles": [
                    make_oanda_candle(t, volume=200 + i)
                    for i, t in enumerate([*feb_times, mar_times[0]])
                ]
            },
        )

    s2 = FakeSession(backfill_handler)
    c2 = OandaHistoryClient(
        make_settings(),
        session=s2,
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    res2 = c2.sync_to_parquet(
        "XAU_USD",
        "15m",
        feb_times[0],
        mar_times[-1] + pd.Timedelta(minutes=15),
        data_dir=tmp_path,
    )
    assert len(s2.calls) == 1
    assert res2 == DownloadResult(
        instrument="XAU_USD",
        granularity="15m",
        path=tmp_path / "XAU_USD_15m.parquet",
        new_rows=2,
        total_rows=4,
    )
    final_df = load_parquet(tmp_path / "XAU_USD_15m.parquet")
    assert final_df.index.equals(all_times)
    assert not final_df.index.has_duplicates
    assert final_df.index.is_monotonic_increasing
    # La vela de frontera ya existente en marzo conserva sus valores.
    assert final_df.loc[mar_times[0], "volume"] == pytest.approx(100.0)

    # Si el backfill solicitado más atrás no devuelve velas, la CLI emite AVISO claro.
    c3 = OandaHistoryClient(
        make_settings(),
        session=FakeSession(lambda _c: FakeResponse(200, {"candles": []})),
        now_fn=lambda: pd.Timestamp("2024-03-02 00:00", tz="UTC"),
    )
    code = cli_main(
        [
            "--instruments",
            "XAU_USD",
            "--granularity",
            "15m",
            "--start",
            "2024-02-01",
            "--end",
            "2024-03-01T00:30:00",
            "--data-dir",
            str(tmp_path),
        ],
        client=c3,
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "AVISO" in captured.err
    assert "backfill no realizado" in captured.err


@pytest.mark.skipif(
    os.getenv("OANDA_INTEGRATION") != "1",
    reason="Prueba de integración OANDA real desactivada (exporta OANDA_INTEGRATION=1)",
)
def test_oanda_live_practice_integration(tmp_path: Path) -> None:
    settings = Settings()
    client = OandaHistoryClient(settings)
    end = pd.Timestamp.now(tz="UTC").floor("15min")
    start = end - pd.Timedelta(hours=6)
    res = client.sync_to_parquet("XAU_USD", "15m", start, end, data_dir=tmp_path)
    assert res.path is not None
    assert res.total_rows > 0
