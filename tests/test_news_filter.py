"""Pruebas del filtro de noticias macro (`gold_quant_bot.data.news_filter`).

Los fixtures `tests/fixtures/news_sample.csv` y `tests/fixtures/forexfactory_sample.json`,
así como los calendarios y series generados aquí con semilla fija, son sintéticos.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.data.news_filter import (
    GuardDecision,
    LiveNewsGuard,
    NewsCalendar,
    NewsEvent,
    NewsFeedError,
    NewsFilterConfig,
    bar_block_mask,
    fetch_forexfactory_calendar,
    is_blocked,
    load_calendar_csv,
    load_news_cache,
    parse_forexfactory_json,
    save_news_cache,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
NEWS_CSV_FIXTURE = FIXTURES_DIR / "news_sample.csv"
FF_JSON_FIXTURE = FIXTURES_DIR / "forexfactory_sample.json"


@dataclass
class FakeHttpResponse:
    status_code: int
    payload: Any
    text: str = ""

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeHttpSession:
    def __init__(self, response: FakeHttpResponse) -> None:
        self._response = response
        self.urls: list[str] = []

    def get(self, url: str, *, timeout: float) -> FakeHttpResponse:
        assert timeout > 0
        self.urls.append(url)
        return self._response


def test_exact_window_boundaries() -> None:
    ev_ts = pd.Timestamp("2024-03-01 13:30:00", tz="UTC")
    cal = NewsCalendar((NewsEvent(ev_ts, "NFP", "high", "USD", scheduled=True),))
    cfg = NewsFilterConfig()

    assert is_blocked(ev_ts - pd.Timedelta(minutes=30), cal, cfg) is True
    assert is_blocked(ev_ts - pd.Timedelta(minutes=30, seconds=1), cal, cfg) is False
    assert is_blocked(ev_ts + pd.Timedelta(minutes=30), cal, cfg) is True
    assert is_blocked(ev_ts + pd.Timedelta(minutes=30, seconds=1), cal, cfg) is False


def test_bar_block_mask_touching_last_instant_and_next_bar() -> None:
    # Ventana cerrada: [12:59:59, 13:59:59].
    # Vela [12:45, 13:00) solo toca la ventana en su último segundo (12:59:59) -> bloqueada.
    # Vela [14:00, 14:15) queda completamente después -> libre.
    ev_ts = pd.Timestamp("2024-03-01 13:29:59", tz="UTC")
    cal = NewsCalendar((NewsEvent(ev_ts, "CPI", "high", "USD", scheduled=True),))
    cfg = NewsFilterConfig()
    bar = pd.Timedelta(minutes=15)

    bars = pd.DatetimeIndex(
        [
            "2024-03-01 12:30:00",  # [12:30, 12:45) -> libre
            "2024-03-01 12:45:00",  # [12:45, 13:00) -> toca 12:59:59 -> bloqueada
            "2024-03-01 13:00:00",  # [13:00, 13:15) -> bloqueada
            "2024-03-01 13:45:00",  # [13:45, 14:00) -> bloqueada
            "2024-03-01 14:00:00",  # [14:00, 14:15) -> libre
        ],
        tz="UTC",
    )
    mask = bar_block_mask(bars, bar, cal, cfg)
    assert mask.tolist() == [False, True, True, True, False]

    # Borde exacto de vela semiabierta: ventana [13:00:00, 14:00:00].
    # [12:45, 13:00) NO contiene 13:00 -> libre; [14:00, 14:15) abre en 14:00 -> bloqueada;
    # [14:15, 14:30) -> libre.
    cal_exact = NewsCalendar(
        (NewsEvent(pd.Timestamp("2024-03-01 13:30:00", tz="UTC"), "NFP", "high", "USD"),)
    )
    bars_exact = pd.DatetimeIndex(
        [
            "2024-03-01 12:45:00",
            "2024-03-01 13:00:00",
            "2024-03-01 14:00:00",
            "2024-03-01 14:15:00",
        ],
        tz="UTC",
    )
    assert bar_block_mask(bars_exact, bar, cal_exact, cfg).tolist() == [False, True, True, False]


def test_unscheduled_event_never_blocks_before_occurrence() -> None:
    ev_ts = pd.Timestamp("2024-03-25 15:00:00", tz="UTC")
    cal = NewsCalendar(
        (NewsEvent(ev_ts, "Emergency Fed Rate Cut", "high", "USD", scheduled=False),)
    )
    cfg = NewsFilterConfig()

    # Instantes previos nunca se bloquean (anti-leakage).
    assert is_blocked(ev_ts - pd.Timedelta(minutes=30), cal, cfg) is False
    assert is_blocked(ev_ts - pd.Timedelta(seconds=1), cal, cfg) is False
    # En el evento y después dentro de [ev, ev + 30m] sí bloquea.
    assert is_blocked(ev_ts, cal, cfg) is True
    assert is_blocked(ev_ts + pd.Timedelta(minutes=30), cal, cfg) is True
    assert is_blocked(ev_ts + pd.Timedelta(minutes=30, seconds=1), cal, cfg) is False

    # También verificado en velas de 15 m: la vela anterior [14:45, 15:00) queda libre.
    bars = pd.DatetimeIndex(
        [
            "2024-03-25 14:30:00",
            "2024-03-25 14:45:00",
            "2024-03-25 15:00:00",
            "2024-03-25 15:15:00",
            "2024-03-25 15:30:00",
            "2024-03-25 15:45:00",
        ],
        tz="UTC",
    )
    mask = bar_block_mask(bars, pd.Timedelta(minutes=15), cal, cfg)
    assert mask.tolist() == [False, False, True, True, True, False]


def test_impact_and_currency_filters_on_sample_fixture() -> None:
    cal = load_calendar_csv(NEWS_CSV_FIXTURE)
    assert len(cal) == 6
    default_cfg = NewsFilterConfig()

    # NFP USD high -> bloqueado.
    assert is_blocked(pd.Timestamp("2024-03-01 13:30:00", tz="UTC"), cal, default_cfg) is True
    # Philly Fed USD medium -> NO bloquea por defecto.
    assert is_blocked(pd.Timestamp("2024-03-21 12:30:00", tz="UTC"), cal, default_cfg) is False
    # German ifo EUR high -> NO bloquea por defecto.
    assert is_blocked(pd.Timestamp("2024-03-22 09:00:00", tz="UTC"), cal, default_cfg) is False
    # Emergency Fed Rate Cut scheduled=false -> libre antes, bloqueado después.
    assert is_blocked(pd.Timestamp("2024-03-25 14:55:00", tz="UTC"), cal, default_cfg) is False
    assert is_blocked(pd.Timestamp("2024-03-25 15:10:00", tz="UTC"), cal, default_cfg) is True

    broad_cfg = NewsFilterConfig(
        impacts=frozenset({"high", "medium"}),
        currencies=frozenset({"USD", "EUR"}),
    )
    assert is_blocked(pd.Timestamp("2024-03-21 12:30:00", tz="UTC"), cal, broad_cfg) is True
    assert is_blocked(pd.Timestamp("2024-03-22 09:00:00", tz="UTC"), cal, broad_cfg) is True


def test_csv_ignores_actual_forecast_previous_columns(tmp_path: Path) -> None:
    base_cal = load_calendar_csv(NEWS_CSV_FIXTURE)
    lines = NEWS_CSV_FIXTURE.read_text(encoding="utf-8").splitlines()
    augmented = [f"{lines[0]},actual,forecast,previous"]
    for idx, line in enumerate(lines[1:], start=1):
        augmented.append(f"{line},{idx}.5%,{idx}.0%,{idx - 0.5}%")

    csv_with_values = tmp_path / "news_with_values.csv"
    csv_with_values.write_text("\n".join(augmented) + "\n", encoding="utf-8")

    cal_with_values = load_calendar_csv(csv_with_values)
    assert cal_with_values == base_cal

    bars = pd.date_range("2024-03-01", "2024-03-26", freq="15min", tz="UTC")
    cfg = NewsFilterConfig()
    pd.testing.assert_series_equal(
        bar_block_mask(bars, pd.Timedelta(minutes=15), cal_with_values, cfg),
        bar_block_mask(bars, pd.Timedelta(minutes=15), base_cal, cfg),
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("csv_body", "expected_row"),
    [
        (
            "timestamp_utc,event,impact,currency\n"
            "2024-03-01T13:30:00Z,NFP,high,USD\n"
            "2024-03-02T13:30:00Z,CPI,critical,USD\n",
            "fila 3",
        ),
        (
            "timestamp_utc,event,impact,currency\n"
            "2024-03-01T13:30:00Z,NFP,high,USD\n"
            "2024-03-02T13:30:00Z,CPI,high,US\n",
            "fila 3",
        ),
        (
            "timestamp_utc,event,impact,currency\n"
            ",NFP,high,USD\n",
            "fila 2",
        ),
        (
            "timestamp,event,impact,currency\n"
            "2024-03-01 13:30:00,NFP,high,USD\n",
            "fila 2",
        ),
        (
            "timestamp_utc,event,impact,currency,scheduled\n"
            "2024-03-01T13:30:00Z,NFP,high,USD,talvez\n",
            "fila 2",
        ),
        (
            "timestamp_utc,event,impact,currency\n"
            "2024-03-01T13:30:00Z,,high,USD\n",
            "fila 2",
        ),
    ],
)
def test_csv_load_errors_report_row_number(
    tmp_path: Path,
    csv_body: str,
    expected_row: str,
) -> None:
    bad_csv = tmp_path / "bad_news.csv"
    bad_csv.write_text(csv_body, encoding="utf-8")
    with pytest.raises(ValueError, match=expected_row):
        load_calendar_csv(bad_csv)


def test_vectorized_performance_200k_bars_2k_events() -> None:
    # Datos sintéticos con semilla fija para medir rendimiento O((N + M) log M).
    rng = np.random.default_rng(12345)
    n_bars = 200_000
    n_events = 2_000
    bars = pd.date_range("2018-01-01", periods=n_bars, freq="15min", tz="UTC")
    offsets_min = rng.integers(0, n_bars * 15, size=n_events)
    start_ts = bars[0]
    events = tuple(
        NewsEvent(
            timestamp=start_ts + pd.Timedelta(minutes=int(m)),
            event=f"Event_{i}",
            impact="high",
            currency="USD",
            scheduled=bool(i % 10 != 0),
        )
        for i, m in enumerate(offsets_min)
    )
    cal = NewsCalendar(events)
    cfg = NewsFilterConfig()

    t0 = time.perf_counter()
    mask = bar_block_mask(bars, pd.Timedelta(minutes=15), cal, cfg)
    elapsed = time.perf_counter() - t0

    assert len(mask) == n_bars
    assert mask.dtype == bool
    assert bool(mask.any())
    assert elapsed < 1.0, f"bar_block_mask tardó {elapsed:.3f}s (límite < 1.0s)"


def test_live_guard_states_1_to_4_and_no_alert_spam(tmp_path: Path) -> None:
    cache_path = tmp_path / "news_cache.json"
    ev_ts = pd.Timestamp("2024-03-01 13:30:00", tz="UTC")
    cal = NewsCalendar((NewsEvent(ev_ts, "NFP", "high", "USD"),))

    clock = {"now": pd.Timestamp("2024-03-01 12:00:00", tz="UTC")}
    feed_state: dict[str, Any] = {"ok": True, "cal": cal}
    alerts: list[str] = []

    def fetch_fn() -> NewsCalendar:
        if not feed_state["ok"]:
            raise NewsFeedError("timeout simulado")
        return feed_state["cal"]

    guard = LiveNewsGuard(
        config=NewsFilterConfig(),
        cache_path=cache_path,
        max_cache_age=pd.Timedelta(hours=24),
        fetch_fn=fetch_fn,
        now_fn=lambda: clock["now"],
        on_alert=alerts.append,
    )

    # Estado 1: Feed OK (fuera de ventana -> allowed=True, actualiza caché, sin alertas).
    d1 = guard.can_open_new_position()
    assert d1.allowed is True
    assert d1.source == "feed"
    assert cache_path.is_file()
    assert alerts == []

    # Estado 1 bloqueado dentro de ventana de noticia.
    clock["now"] = pd.Timestamp("2024-03-01 13:15:00", tz="UTC")
    d1_blocked = guard.can_open_new_position()
    assert d1_blocked.allowed is False
    assert d1_blocked.source == "feed"
    assert alerts == []

    # Estado 2: Feed falla y caché <= 24 h -> usa caché y emite UNA sola alerta.
    feed_state["ok"] = False
    clock["now"] = pd.Timestamp("2024-03-01 16:00:00", tz="UTC")
    d2_a = guard.can_open_new_position()
    assert d2_a.allowed is True
    assert d2_a.source == "cache"
    assert len(alerts) == 1

    # Llamadas repetidas en estado 2 NO disparan spam.
    clock["now"] = pd.Timestamp("2024-03-01 18:00:00", tz="UTC")
    d2_b = guard.can_open_new_position()
    assert d2_b.allowed is True
    assert d2_b.source == "cache"
    assert len(alerts) == 1

    # Estado 3: Feed falla y caché > 24 h -> fail-closed y nueva alerta de transición.
    clock["now"] = pd.Timestamp("2024-03-02 14:00:00", tz="UTC")
    d3_a = guard.can_open_new_position()
    assert d3_a.allowed is False
    assert d3_a.source == "none"
    assert len(alerts) == 2

    # Repetida en fail-closed NO repite alerta.
    d3_b = guard.can_open_new_position()
    assert d3_b.allowed is False
    assert len(alerts) == 2

    # Estado 4: Caché corrupta -> fail-closed, sin excepciones no capturadas.
    cache_path.write_text("{json corrupto", encoding="utf-8")
    guard_corrupt = LiveNewsGuard(
        cache_path=cache_path,
        fetch_fn=fetch_fn,
        now_fn=lambda: clock["now"],
        on_alert=alerts.append,
    )
    d4 = guard_corrupt.can_open_new_position()
    assert d4.allowed is False
    assert d4.source == "none"
    assert len(alerts) == 3

    # Caché inexistente con feed caído -> fail-closed.
    cache_path.unlink()
    d_missing = guard_corrupt.can_open_new_position()
    assert d_missing.allowed is False
    assert d_missing.source == "none"
    assert len(alerts) == 3  # mismo estado fail_closed, sin spam


def test_live_guard_future_cache_timestamp_fails_closed(tmp_path: Path) -> None:
    cache_path = tmp_path / "future_cache.json"
    ev = NewsEvent(pd.Timestamp("2024-03-01 13:30", tz="UTC"), "NFP", "high", "USD")
    cal = NewsCalendar((ev,))
    # Caché fechada en 15:00 mientras el reloj del servidor marca 14:00 (reloj desfasado).
    save_news_cache(cache_path, cal, fetched_at=pd.Timestamp("2024-03-01 15:00:00", tz="UTC"))

    alerts: list[str] = []
    guard = LiveNewsGuard(
        cache_path=cache_path,
        fetch_fn=lambda: (_ for _ in ()).throw(NewsFeedError("feed down")),
        now_fn=lambda: pd.Timestamp("2024-03-01 14:00:00", tz="UTC"),
        on_alert=alerts.append,
    )
    decision = guard.can_open_new_position()
    assert decision.allowed is False
    assert decision.source == "none"
    assert "futura" in decision.reason
    assert len(alerts) == 1


def test_forexfactory_empty_non_list_and_over_20_percent_errors_fail_without_overwriting_cache(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "ff_cache.json"
    prior_time = pd.Timestamp("2024-03-01 12:00:00", tz="UTC")
    prior_cal = NewsCalendar(
        (NewsEvent(pd.Timestamp("2024-03-01 13:30:00", tz="UTC"), "NFP", "high", "USD"),)
    )
    save_news_cache(cache_path, prior_cal, fetched_at=prior_time)
    original_cache = cache_path.read_bytes()

    bad_payloads: list[Any] = [
        [],  # HTTP 200 con lista vacía -> fallo
        {"unexpected": "object"},  # HTTP 200 con objeto no lista -> fallo
        [  # 2 de 5 inválidos (40 % > 20 %) -> fallo
            {
                "title": "CPI",
                "country": "USD",
                "date": "2024-03-01T08:30:00-05:00",
                "impact": "High",
            },
            {
                "title": "PPI",
                "country": "USD",
                "date": "2024-03-01T08:30:00-05:00",
                "impact": "Medium",
            },
            {
                "title": "Retail Sales",
                "country": "USD",
                "date": "2024-03-01T08:30:00-05:00",
                "impact": "Low",
            },
            {
                "title": "Broken Impact",
                "country": "USD",
                "date": "2024-03-01T08:30:00-05:00",
                "impact": "Extreme",
            },
            {
                "title": "Broken Date",
                "country": "USD",
                "date": "fecha-invalida",
                "impact": "High",
            },
        ],
    ]

    for payload in bad_payloads:
        alerts: list[str] = []
        session = FakeHttpSession(FakeHttpResponse(200, payload))
        guard = LiveNewsGuard(
            cache_path=cache_path,
            max_cache_age=pd.Timedelta(hours=24),
            fetch_fn=lambda s=session: fetch_forexfactory_calendar(
                "https://example.test/ff.json",
                session=s,
            ),
            now_fn=lambda: pd.Timestamp("2024-03-01 13:15:00", tz="UTC"),
            on_alert=alerts.append,
        )
        decision = guard.can_open_new_position()
        assert decision == GuardDecision(
            allowed=False,
            reason="bloqueado por noticia en caché",
            source="cache",
        )
        assert len(alerts) == 1
        assert cache_path.read_bytes() == original_cache


def test_forexfactory_week_without_usd_high_is_feed_ok_and_updates_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "ff_cache.json"
    payload = [
        {
            "title": "ECB Rate Decision",
            "country": "EUR",
            "date": "2024-07-18T08:15:00-04:00",
            "impact": "High",
            "forecast": "3.75%",
            "previous": "3.75%",
        },
        {
            "title": "Unemployment Claims",
            "country": "USD",
            "date": "2024-07-18T08:30:00-04:00",
            "impact": "Medium",
            "forecast": "230K",
            "previous": "222K",
        },
    ]
    alerts: list[str] = []
    session = FakeHttpSession(FakeHttpResponse(200, payload))
    guard = LiveNewsGuard(
        cache_path=cache_path,
        fetch_fn=lambda: fetch_forexfactory_calendar(
            "https://example.test/ff.json",
            session=session,
        ),
        now_fn=lambda: pd.Timestamp("2024-07-18 12:30:00", tz="UTC"),
        on_alert=alerts.append,
    )
    decision = guard.can_open_new_position()
    assert decision.allowed is True
    assert decision.source == "feed"
    assert alerts == []
    assert cache_path.is_file()
    _, cached = load_news_cache(cache_path)
    assert len(cached) == 2
    assert all(ev.scheduled is True for ev in cached)


def test_forexfactory_dst_offsets_holiday_and_unknown_impact_threshold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample_payload = json.loads(FF_JSON_FIXTURE.read_text(encoding="utf-8"))
    with caplog.at_level(logging.DEBUG, logger="gold_quant_bot.data.news_filter"):
        cal = parse_forexfactory_json(sample_payload)

    # NFP en invierno: 08:30-05:00 == 13:30 UTC.
    nfp = next(ev for ev in cal if ev.event == "Non-Farm Employment Change")
    assert nfp.timestamp == pd.Timestamp("2024-01-05 13:30:00", tz="UTC")
    assert nfp.scheduled is True
    assert nfp.all_day is False

    # CPI en verano: 08:30-04:00 == 12:30 UTC.
    cpi = next(ev for ev in cal if ev.event == "CPI m/m")
    assert cpi.timestamp == pd.Timestamp("2024-07-11 12:30:00", tz="UTC")
    assert cpi.scheduled is True

    # Bank Holiday se descartó sin bloquear ni contar como error; registrado en DEBUG.
    assert all(ev.event != "Bank Holiday" for ev in cal)
    assert any("holiday_non_economic=1" in rec.message for rec in caplog.records)

    # Non-Economic también se descarta sin contar hacia el 20 % (1 de 5 errores = 20 % -> pasa).
    mixed_20pct = [
        {"title": "NFP", "country": "USD", "date": "2024-01-05T08:30:00-05:00", "impact": "High"},
        {"title": "Holiday", "country": "USD", "date": "2024-01-01", "impact": "Holiday"},
        {"title": "Speeches", "country": "EUR", "date": "2024-01-02", "impact": "Non-Economic"},
        {"title": "CPI", "country": "USD", "date": "2024-01-11T08:30:00-05:00", "impact": "High"},
        {"title": "Bad", "country": "USD", "date": "2024-01-12T08:30:00-05:00", "impact": "Alien"},
    ]
    cal_ok = parse_forexfactory_json(mixed_20pct)
    assert len(cal_ok) == 2

    # 2 de 5 errores (incluyendo impacto desconocido) = 40 % > 20 % -> NewsFeedError.
    mixed_40pct = [
        *mixed_20pct[:3],
        {"title": "Bad1", "country": "USD", "date": "2024-01-11T08:30:00-05:00", "impact": "Alien"},
        {"title": "Bad2", "country": "USD", "date": "2024-01-12T08:30:00-05:00", "impact": "Bogus"},
    ]
    with pytest.raises(NewsFeedError, match="20%"):
        parse_forexfactory_json(mixed_40pct)


def test_forexfactory_all_day_tentative_usd_high_blocks_broker_trading_day() -> None:
    payload = [
        {
            "title": "Jackson Hole Symposium",
            "country": "USD",
            "date": "2024-07-11",
            "time": "All Day",
            "impact": "High",
        }
    ]
    cal = parse_forexfactory_json(payload)
    assert len(cal) == 1
    assert cal.events[0].all_day is True
    assert cal.events[0].scheduled is True
    cfg = NewsFilterConfig()

    # Verano (EDT = UTC-4): día de trading 2024-07-11 es [2024-07-10 21:00Z, 2024-07-11 21:00Z).
    assert is_blocked(pd.Timestamp("2024-07-10 20:59:00", tz="UTC"), cal, cfg) is False
    assert is_blocked(pd.Timestamp("2024-07-10 21:00:00", tz="UTC"), cal, cfg) is True
    assert is_blocked(pd.Timestamp("2024-07-11 20:59:00", tz="UTC"), cal, cfg) is True
    assert is_blocked(pd.Timestamp("2024-07-11 21:00:00", tz="UTC"), cal, cfg) is False

    bars = pd.DatetimeIndex(
        [
            "2024-07-10 20:45:00",  # [16:45, 17:00) NY -> libre
            "2024-07-10 21:00:00",  # [17:00, 17:15) NY -> bloqueada
            "2024-07-11 20:45:00",  # [16:45, 17:00) NY -> bloqueada
            "2024-07-11 21:00:00",  # [17:00, 17:15) NY -> libre
        ],
        tz="UTC",
    )
    assert bar_block_mask(bars, pd.Timedelta(minutes=15), cal, cfg).tolist() == [
        False,
        True,
        True,
        False,
    ]

    # Invierno (EST = UTC-5) con evento Tentative/fecha sin hora: 17:00 NY == 22:00 UTC.
    winter_payload = [
        {"title": "FOMC Press", "country": "USD", "date": "2024-01-10", "impact": "High"}
    ]
    winter_cal = parse_forexfactory_json(winter_payload)
    assert is_blocked(pd.Timestamp("2024-01-09 21:59:00", tz="UTC"), winter_cal, cfg) is False
    assert is_blocked(pd.Timestamp("2024-01-09 22:00:00", tz="UTC"), winter_cal, cfg) is True
    assert is_blocked(pd.Timestamp("2024-01-10 21:59:00", tz="UTC"), winter_cal, cfg) is True
    assert is_blocked(pd.Timestamp("2024-01-10 22:00:00", tz="UTC"), winter_cal, cfg) is False


def test_forexfactory_all_day_tentative_non_usd_or_non_high_are_discarded() -> None:
    payload = [
        {
            "title": "Eurogroup Meetings",
            "country": "EUR",
            "date": "2024-07-15",
            "time": "All Day",
            "impact": "High",
        },
        {
            "title": "Treasury Auction",
            "country": "USD",
            "date": "2024-07-16 Tentative",
            "impact": "Medium",
        },
        {
            "title": "Minor USD Date Only",
            "country": "USD",
            "date": "2024-07-17",
            "impact": "Low",
        },
    ]
    cal = parse_forexfactory_json(payload)
    assert len(cal) == 0


def test_settings_integration_for_news_filter(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        news_block_before_min=45,
        news_block_after_min=15,
        news_impacts="high,medium",
        news_currencies="USD,EUR",
        news_cache_max_age_hours=12,
        news_feed_url="https://example.test/ff.json",
    )
    cfg = NewsFilterConfig.from_settings(settings)
    assert cfg.block_before == pd.Timedelta(minutes=45)
    assert cfg.block_after == pd.Timedelta(minutes=15)
    assert cfg.impacts == frozenset({"high", "medium"})
    assert cfg.currencies == frozenset({"USD", "EUR"})

    guard = LiveNewsGuard.from_settings(
        settings,
        cache_path=tmp_path / "cache.json",
        fetch_fn=lambda: NewsCalendar(()),
        now_fn=lambda: pd.Timestamp("2024-03-01 12:00:00", tz="UTC"),
    )
    assert guard.can_open_new_position().allowed is True


def test_live_guard_unexpected_exceptions_never_allow_entry(tmp_path: Path) -> None:
    cache_path = tmp_path / "broken_cache.json"
    cache_path.write_text('{"fetched_at": "not-a-timestamp", "events": []}', encoding="utf-8")

    def crashing_fetch() -> NewsCalendar:
        raise RuntimeError("fallo inesperado en transporte")

    guard = LiveNewsGuard(
        cache_path=cache_path,
        fetch_fn=crashing_fetch,
        now_fn=lambda: pd.Timestamp("2024-03-01 12:00:00", tz="UTC"),
    )
    decision = guard.can_open_new_position()
    assert decision.allowed is False
    assert decision.source == "none"

    # También prueba deduplicación y ordenación en NewsCalendar.
    t1 = pd.Timestamp("2024-03-01 15:00:00", tz="UTC")
    t0 = pd.Timestamp("2024-03-01 13:30:00", tz="UTC")
    e1 = NewsEvent(t1, "FOMC", "high", "USD")
    e0 = NewsEvent(t0, "NFP", "high", "USD")
    cal = NewsCalendar((e1, e0, e1))
    assert cal.events == (e0, e1)


def test_live_guard_failures_after_fetch_are_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revisión: un fetch que devuelve basura o un fallo posterior nunca tumba el bot."""
    now = pd.Timestamp("2024-03-08 12:00:00", tz="UTC")
    bad_type = LiveNewsGuard(
        cache_path=tmp_path / "none.json",
        fetch_fn=lambda: None,  # type: ignore[arg-type,return-value]
        now_fn=lambda: now,
    )
    decision = bad_type.can_open_new_position()
    assert decision.allowed is False

    alerts: list[str] = []
    guard = LiveNewsGuard(
        cache_path=tmp_path / "ok.json",
        fetch_fn=lambda: NewsCalendar(()),
        now_fn=lambda: now,
        on_alert=alerts.append,
    )

    def exploding_is_blocked(*args: Any, **kwargs: Any) -> bool:
        raise ZeroDivisionError("bug interno")

    monkeypatch.setattr("gold_quant_bot.data.news_filter.is_blocked", exploding_is_blocked)
    decision = guard.can_open_new_position()
    assert decision.allowed is False
    assert decision.source == "none"
    assert len(alerts) == 1
