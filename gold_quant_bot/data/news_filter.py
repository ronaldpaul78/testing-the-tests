"""Calendario de noticias macro, filtro vectorizado sin look-ahead y modo vivo fail-closed.

Reglas clave (SPEC §3.5):
- Eventos programados (`scheduled=True`): ventana cerrada `[ev - before, ev + after]`.
- Eventos NO programados (`scheduled=False`): ventana cerrada `[ev, ev + after]`
  (nunca se bloquea antes del evento, evitando fuga de datos futuros).
- Las columnas/campos `actual`, `forecast` y `previous` se ignoran explícitamente.
- Eventos sin hora exacta (`All Day`, `Tentative` o fecha sin hora) de alto impacto en USD
  bloquean todo el día de trading del bróker usando `broker_trading_day` (17:00–17:00 NY);
  los restantes sin hora exacta se descartan.
- En modo vivo (`LiveNewsGuard`), un feed caído o inválido recurre a la caché local si no
  está vencida ni tiene marca futura; si falla, opera **fail-closed** (`allowed=False`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.features.sessions import NEW_YORK_TZ, broker_trading_day

ImpactLevel = Literal["high", "medium", "low"]
GuardSource = Literal["feed", "cache", "none"]

VALID_IMPACTS: frozenset[str] = frozenset({"high", "medium", "low"})
IGNORED_FEED_IMPACTS: frozenset[str] = frozenset({"holiday", "non-economic", "non economic"})
FORBIDDEN_VALUE_COLUMNS: frozenset[str] = frozenset({"actual", "forecast", "previous"})
MAX_FEED_ERROR_RATIO: float = 0.20

DEFAULT_BLOCK_BEFORE: pd.Timedelta = pd.Timedelta(minutes=30)
DEFAULT_BLOCK_AFTER: pd.Timedelta = pd.Timedelta(minutes=30)
DEFAULT_CACHE_MAX_AGE: pd.Timedelta = pd.Timedelta(hours=24)
DEFAULT_CACHE_PATH: Path = Path("data_store/news_cache.json")

_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ALL_DAY_TENTATIVE_RE = re.compile(r"\b(all\s*day|tentative)\b", re.IGNORECASE)
_TZ_OFFSET_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
_TRUE_STRINGS: frozenset[str] = frozenset({"true", "1", "yes", "si", "sí"})
_FALSE_STRINGS: frozenset[str] = frozenset({"false", "0", "no"})

logger = logging.getLogger(__name__)


class HttpResponseProtocol(Protocol):
    """Interfaz mínima de respuesta HTTP compatible con `requests.Response`."""

    status_code: int
    text: str

    def json(self) -> Any: ...


class HttpSessionProtocol(Protocol):
    """Interfaz mínima de sesión HTTP compatible con `requests.Session`."""

    def get(self, url: str, *, timeout: float) -> HttpResponseProtocol: ...


class NewsFeedError(RuntimeError):
    """Error al obtener o validar el feed remoto de noticias."""


class NewsCacheError(RuntimeError):
    """Error al leer o validar la caché local de noticias."""


def _require_utc(ts: pd.Timestamp, *, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if pd.isna(stamp):
        raise ValueError(f"`{name}` no puede ser NaT")
    if stamp.tzinfo is None:
        raise ValueError(f"`{name}` debe tener zona horaria explícita (UTC)")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True)
class NewsEvent:
    """Evento macroeconómico normalizado en UTC."""

    timestamp: pd.Timestamp
    event: str
    impact: ImpactLevel
    currency: str
    scheduled: bool = True
    all_day: bool = False

    def __post_init__(self) -> None:
        utc_ts = _require_utc(self.timestamp, name="timestamp")
        cleaned_event = self.event.strip()
        if not cleaned_event:
            raise ValueError("El nombre del evento no puede estar vacío")

        norm_impact = self.impact.strip().lower()
        if norm_impact not in VALID_IMPACTS:
            raise ValueError(f"Impacto desconocido: {self.impact!r}")

        norm_currency = self.currency.strip().upper()
        if not _CURRENCY_RE.match(norm_currency):
            raise ValueError(f"Moneda inválida (se espera ISO 3 letras): {self.currency!r}")

        object.__setattr__(self, "timestamp", utc_ts)
        object.__setattr__(self, "event", cleaned_event)
        object.__setattr__(self, "impact", norm_impact)
        object.__setattr__(self, "currency", norm_currency)
        object.__setattr__(self, "scheduled", bool(self.scheduled))
        object.__setattr__(self, "all_day", bool(self.all_day))


@dataclass(frozen=True)
class NewsCalendar:
    """Colección inmutable de eventos ordenada por tiempo y sin duplicados."""

    events: tuple[NewsEvent, ...] = ()

    def __post_init__(self) -> None:
        seen: set[tuple[pd.Timestamp, str, str]] = set()
        unique: list[NewsEvent] = []
        for ev in self.events:
            key = (ev.timestamp, ev.event, ev.currency)
            if key not in seen:
                seen.add(key)
                unique.append(ev)
        unique.sort(key=lambda e: (e.timestamp, e.currency, e.event))
        object.__setattr__(self, "events", tuple(unique))

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[NewsEvent]:
        return iter(self.events)


@dataclass(frozen=True)
class NewsFilterConfig:
    """Parámetros del filtro de noticias macro."""

    block_before: pd.Timedelta = DEFAULT_BLOCK_BEFORE
    block_after: pd.Timedelta = DEFAULT_BLOCK_AFTER
    impacts: frozenset[ImpactLevel] = frozenset({"high"})
    currencies: frozenset[str] = frozenset({"USD"})

    def __post_init__(self) -> None:
        before = pd.Timedelta(self.block_before)
        after = pd.Timedelta(self.block_after)
        if before < pd.Timedelta(0) or after < pd.Timedelta(0):
            raise ValueError("Las ventanas de bloqueo antes/después no pueden ser negativas")

        norm_impacts: set[ImpactLevel] = set()
        for imp in self.impacts:
            val = imp.strip().lower()
            if val not in VALID_IMPACTS:
                raise ValueError(f"Impacto inválido en configuración: {imp!r}")
            norm_impacts.add(val)  # type: ignore[arg-type]

        norm_currencies: set[str] = set()
        for cur in self.currencies:
            code = cur.strip().upper()
            if not _CURRENCY_RE.match(code):
                raise ValueError(f"Moneda inválida en configuración: {cur!r}")
            norm_currencies.add(code)

        object.__setattr__(self, "block_before", before)
        object.__setattr__(self, "block_after", after)
        object.__setattr__(self, "impacts", frozenset(norm_impacts))
        object.__setattr__(self, "currencies", frozenset(norm_currencies))

    @classmethod
    def from_settings(cls, settings: Settings) -> NewsFilterConfig:
        """Construye la configuración del filtro desde `Settings`."""
        impacts = frozenset(
            item.strip().lower()
            for item in settings.news_impacts.split(",")
            if item.strip()
        )
        currencies = frozenset(
            item.strip().upper()
            for item in settings.news_currencies.split(",")
            if item.strip()
        )
        if not impacts:
            raise ValueError("NEWS_IMPACTS debe incluir al menos un impacto válido")
        if not currencies:
            raise ValueError("NEWS_CURRENCIES debe incluir al menos una moneda válida")
        return cls(
            block_before=pd.Timedelta(minutes=settings.news_block_before_min),
            block_after=pd.Timedelta(minutes=settings.news_block_after_min),
            impacts=impacts,  # type: ignore[arg-type]
            currencies=currencies,
        )


@dataclass(frozen=True)
class GuardDecision:
    """Decisión de entrada nueva en modo vivo."""

    allowed: bool
    reason: str
    source: GuardSource


def _parse_csv_timestamp(
    raw: str,
    *,
    ts_col: str,
    source_tz: str | None,
    csv_line: int,
) -> pd.Timestamp:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"Error en fila {csv_line}: marca temporal nula o vacía")
    try:
        parsed = pd.Timestamp(cleaned)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Error en fila {csv_line}: marca temporal inválida {raw!r}"
        ) from exc
    if pd.isna(parsed):
        raise ValueError(f"Error en fila {csv_line}: marca temporal nula {raw!r}")

    if parsed.tzinfo is not None:
        return parsed.tz_convert("UTC")
    if source_tz is not None:
        return parsed.tz_localize(ZoneInfo(source_tz)).tz_convert("UTC")
    if ts_col == "timestamp_utc":
        return parsed.tz_localize("UTC")
    raise ValueError(
        f"Error en fila {csv_line}: marca temporal sin zona horaria en columna {ts_col!r}; "
        "usa 'timestamp_utc' o especifica `source_tz`"
    )


def _parse_csv_scheduled(raw: str, *, csv_line: int) -> bool:
    cleaned = raw.strip().lower()
    if cleaned == "" or cleaned in _TRUE_STRINGS:
        return True
    if cleaned in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"Error en fila {csv_line}: valor inválido en columna 'scheduled': {raw!r}"
    )


def load_calendar_csv(
    path: str | Path,
    *,
    source_tz: str | None = None,
) -> NewsCalendar:
    """Carga un CSV histórico de eventos macroeconómicos y devuelve un `NewsCalendar`.

    Columnas obligatorias: ``timestamp_utc, event, impact, currency`` (opcional: ``scheduled``).
    Las columnas ``actual``, ``forecast`` y ``previous`` se ignoran explícitamente para
    garantizar ausencia de fuga de datos.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo CSV del calendario: {file_path}")

    try:
        raw_df = pd.read_csv(
            file_path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"El archivo CSV del calendario está vacío: {file_path}") from exc

    normalized = [str(col).strip().lower() for col in raw_df.columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Existen columnas duplicadas al normalizar encabezados del CSV")
    raw_df.columns = normalized

    # Ignorar explícitamente campos con valores publicados/consenso (SPEC / regla anti-fuga).
    drop_cols = [col for col in raw_df.columns if col in FORBIDDEN_VALUE_COLUMNS]
    if drop_cols:
        raw_df = raw_df.drop(columns=drop_cols)

    ts_candidates = ("timestamp_utc", "timestamp", "datetime", "time", "date")
    ts_col = next((col for col in ts_candidates if col in raw_df.columns), None)
    if ts_col is None:
        raise ValueError(
            "Falta columna obligatoria 'timestamp_utc' en el CSV del calendario"
        )

    missing_base = [col for col in ("event", "impact", "currency") if col not in raw_df.columns]
    if missing_base:
        raise ValueError(f"Faltan columnas obligatorias en el CSV: {missing_base}")

    has_scheduled = "scheduled" in raw_df.columns
    events: list[NewsEvent] = []
    for row_idx in range(len(raw_df)):
        csv_line = row_idx + 2  # Línea 1 = encabezado; primera fila de datos = 2.
        row = raw_df.iloc[row_idx]

        ts_utc = _parse_csv_timestamp(
            str(row[ts_col]),
            ts_col=ts_col,
            source_tz=source_tz,
            csv_line=csv_line,
        )
        event_name = str(row["event"]).strip()
        if not event_name:
            raise ValueError(f"Error en fila {csv_line}: campo 'event' vacío")

        raw_impact = str(row["impact"]).strip().lower()
        if raw_impact not in VALID_IMPACTS:
            raise ValueError(
                f"Error en fila {csv_line}: impacto desconocido {row['impact']!r}"
            )

        raw_currency = str(row["currency"]).strip().upper()
        if not _CURRENCY_RE.match(raw_currency):
            raise ValueError(
                f"Error en fila {csv_line}: moneda inválida {row['currency']!r}"
            )

        scheduled = (
            _parse_csv_scheduled(str(row["scheduled"]), csv_line=csv_line)
            if has_scheduled
            else True
        )
        events.append(
            NewsEvent(
                timestamp=ts_utc,
                event=event_name,
                impact=raw_impact,  # type: ignore[arg-type]
                currency=raw_currency,
                scheduled=scheduled,
                all_day=False,
            )
        )

    return NewsCalendar(tuple(events))


def _active_events(
    calendar: NewsCalendar,
    cfg: NewsFilterConfig,
) -> tuple[list[NewsEvent], list[NewsEvent]]:
    timed: list[NewsEvent] = []
    all_day: list[NewsEvent] = []
    for ev in calendar:
        if ev.impact in cfg.impacts and ev.currency in cfg.currencies:
            if ev.all_day:
                all_day.append(ev)
            else:
                timed.append(ev)
    return timed, all_day


def _merged_windows_ns(
    events: Sequence[NewsEvent],
    cfg: NewsFilterConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if not events:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    before_ns = int(cfg.block_before.as_unit("ns").value)
    after_ns = int(cfg.block_after.as_unit("ns").value)

    intervals: list[tuple[int, int]] = []
    for ev in events:
        t_ns = int(ev.timestamp.as_unit("ns").value)
        start_ns = t_ns - before_ns if ev.scheduled else t_ns
        end_ns = t_ns + after_ns
        intervals.append((start_ns, end_ns))

    intervals.sort(key=lambda pair: pair[0])
    merged_starts: list[int] = [intervals[0][0]]
    merged_ends: list[int] = [intervals[0][1]]

    for start_ns, end_ns in intervals[1:]:
        if start_ns <= merged_ends[-1]:
            if end_ns > merged_ends[-1]:
                merged_ends[-1] = end_ns
        else:
            merged_starts.append(start_ns)
            merged_ends.append(end_ns)

    return np.asarray(merged_starts, dtype=np.int64), np.asarray(merged_ends, dtype=np.int64)


def is_blocked(
    ts: pd.Timestamp,
    calendar: NewsCalendar,
    cfg: NewsFilterConfig | None = None,
) -> bool:
    """Devuelve True si el instante `ts` cae dentro de una ventana de bloqueo."""
    config = cfg or NewsFilterConfig()
    ts_utc = _require_utc(ts, name="ts")
    timed, all_day = _active_events(calendar, config)

    if all_day:
        blocked_days = set(
            broker_trading_day(pd.DatetimeIndex([ev.timestamp for ev in all_day]))
        )
        ts_day = broker_trading_day(pd.DatetimeIndex([ts_utc]))[0]
        if ts_day in blocked_days:
            return True

    if not timed:
        return False

    starts_ns, ends_ns = _merged_windows_ns(timed, config)
    t_ns = int(ts_utc.as_unit("ns").value)
    pos = int(np.searchsorted(ends_ns, t_ns, side="left"))
    return pos < len(starts_ns) and bool(starts_ns[pos] <= t_ns <= ends_ns[pos])


def bar_block_mask(
    index: pd.DatetimeIndex,
    bar: pd.Timedelta,
    calendar: NewsCalendar,
    cfg: NewsFilterConfig | None = None,
) -> pd.Series:
    """Máscara booleana vectorizada para velas `[t, t + bar)`.

    Una vela que abre en `t` queda bloqueada si el intervalo semiabierto `[t, t + bar)`
    se solapa con alguna ventana cerrada `[ev - before, ev + after]` (o `[ev, ev + after]`
    cuando `scheduled=False`) o pertenece a un día de trading bloqueado (`all_day=True`).
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("`index` debe ser un DatetimeIndex")
    if index.tz is None:
        raise ValueError("`index` debe tener zona horaria explícita (UTC)")
    if index.isna().any():
        raise ValueError("`index` contiene marcas de tiempo NaT")

    bar_td = pd.Timedelta(bar)
    if bar_td <= pd.Timedelta(0):
        raise ValueError("`bar` debe ser estrictamente positivo")

    config = cfg or NewsFilterConfig()
    if len(index) == 0:
        return pd.Series([], index=index, dtype=bool, name="news_blocked")

    utc_index = index.tz_convert("UTC")
    timed, all_day = _active_events(calendar, config)
    blocked = np.zeros(len(utc_index), dtype=bool)

    if timed:
        starts_ns, ends_ns = _merged_windows_ns(timed, config)
        t_ns = utc_index.as_unit("ns").asi8
        bar_ns = int(bar_td.as_unit("ns").value)
        t_end_ns = t_ns + bar_ns

        pos = np.searchsorted(ends_ns, t_ns, side="left")
        in_bounds = pos < len(starts_ns)
        safe_pos = np.minimum(pos, len(starts_ns) - 1)
        blocked |= in_bounds & (starts_ns[safe_pos] < t_end_ns)

    if all_day:
        blocked_days = set(
            broker_trading_day(pd.DatetimeIndex([ev.timestamp for ev in all_day]))
        )
        open_days = broker_trading_day(utc_index)
        blocked |= np.asarray(open_days.isin(blocked_days), dtype=bool)
        last_instant = utc_index + (bar_td - pd.Timedelta(nanoseconds=1))
        end_days = broker_trading_day(last_instant)
        blocked |= np.asarray(end_days.isin(blocked_days), dtype=bool)

    return pd.Series(blocked, index=index, dtype=bool, name="news_blocked")


def _anchor_ny_date_to_utc(date_str: str) -> pd.Timestamp:
    naive = pd.Timestamp(date_str)
    if pd.isna(naive):
        raise ValueError(f"Fecha inválida: {date_str!r}")
    if naive.tzinfo is not None:
        return naive.tz_convert("UTC")
    # 12:00 America/New_York cae inequívocamente en ese día de trading (17:00-17:00 NY).
    ny_noon = naive.normalize() + pd.Timedelta(hours=12)
    return ny_noon.tz_localize(ZoneInfo(NEW_YORK_TZ)).tz_convert("UTC")


def _parse_forexfactory_date(
    raw_date: Any,
    raw_time: Any,
) -> tuple[pd.Timestamp, bool]:
    if not isinstance(raw_date, str) or not raw_date.strip():
        raise ValueError("Campo 'date' ausente o vacío")

    date_text = raw_date.strip()
    time_text = raw_time.strip() if isinstance(raw_time, str) else ""

    no_exact_time = False
    if time_text and _ALL_DAY_TENTATIVE_RE.search(time_text):
        no_exact_time = True
    if _ALL_DAY_TENTATIVE_RE.search(date_text):
        no_exact_time = True
        date_text = _ALL_DAY_TENTATIVE_RE.sub("", date_text).strip(" -T")

    if not date_text:
        raise ValueError(f"Evento sin fecha interpretable: {raw_date!r}")

    if _DATE_ONLY_RE.match(date_text):
        return _anchor_ny_date_to_utc(date_text), True

    if no_exact_time:
        if _TZ_OFFSET_RE.search(date_text):
            ts = pd.Timestamp(date_text)
            if pd.isna(ts) or ts.tzinfo is None:
                raise ValueError(f"Fecha inválida: {raw_date!r}")
            return ts.tz_convert("UTC"), True
        return _anchor_ny_date_to_utc(date_text), True

    # Evento con hora exacta: exige desplazamiento explícito o 'Z' (sin adivinar zona).
    if not _TZ_OFFSET_RE.search(date_text):
        raise ValueError(f"Marca temporal sin desplazamiento de zona horaria: {raw_date!r}")
    parsed = pd.Timestamp(date_text)
    if pd.isna(parsed) or parsed.tzinfo is None:
        raise ValueError(f"Marca temporal inválida: {raw_date!r}")
    return parsed.tz_convert("UTC"), False


def parse_forexfactory_json(payload: Any) -> NewsCalendar:
    """Parsea la respuesta JSON semanal de ForexFactory a un `NewsCalendar`.

    - Ignora explícitamente `actual`, `forecast` y `previous`.
    - Una respuesta no lista o una lista vacía se consideran feed roto (`NewsFeedError`).
    - `Holiday` y `Non-Economic` se descartan sin bloquear y se contabilizan en log `debug`.
    - Cualquier otro `impact` desconocido u objeto mal formado se descarta y suma al umbral
      máximo de errores (20 %); si lo supera, lanza `NewsFeedError`.
    - Eventos sin hora exacta (`All Day`, `Tentative` o fecha sin hora) de alto impacto en USD
      se marcan con `all_day=True` para bloquear todo el día de trading (17:00–17:00 NY);
      los demás sin hora exacta se descartan.
    - Todo evento del feed se registra como programado (`scheduled=True`).
    """
    if not isinstance(payload, list) or len(payload) == 0:
        raise NewsFeedError("El feed de noticias devolvió una lista vacía o formato no lista")

    total = len(payload)
    error_count = 0
    holiday_count = 0
    discarded_all_day_count = 0
    events: list[NewsEvent] = []

    for item in payload:
        if not isinstance(item, Mapping):
            error_count += 1
            continue

        raw_title = item.get("title")
        raw_country = item.get("country")
        raw_impact = item.get("impact")

        if not isinstance(raw_title, str) or not raw_title.strip():
            error_count += 1
            continue
        if not isinstance(raw_country, str) or not _CURRENCY_RE.match(raw_country.strip().upper()):
            error_count += 1
            continue
        if not isinstance(raw_impact, str) or not raw_impact.strip():
            error_count += 1
            continue

        impact_lower = raw_impact.strip().lower()
        if impact_lower in IGNORED_FEED_IMPACTS:
            holiday_count += 1
            continue
        if impact_lower not in VALID_IMPACTS:
            error_count += 1
            continue

        try:
            ts_utc, is_all_day = _parse_forexfactory_date(item.get("date"), item.get("time"))
        except (ValueError, TypeError):
            error_count += 1
            continue

        currency = raw_country.strip().upper()
        if is_all_day and not (impact_lower == "high" and currency == "USD"):
            discarded_all_day_count += 1
            continue

        events.append(
            NewsEvent(
                timestamp=ts_utc,
                event=raw_title.strip(),
                impact=impact_lower,  # type: ignore[arg-type]
                currency=currency,
                scheduled=True,
                all_day=is_all_day,
            )
        )

    logger.debug(
        "ForexFactory parseado: total=%d eventos=%d holiday_non_economic=%d "
        "all_day_descartados=%d errores=%d",
        total,
        len(events),
        holiday_count,
        discarded_all_day_count,
        error_count,
    )

    if error_count * 5 > total:
        raise NewsFeedError(
            f"Demasiados elementos inválidos en el feed: {error_count}/{total} (> 20%)"
        )

    return NewsCalendar(tuple(events))


def fetch_forexfactory_calendar(
    url: str,
    *,
    session: HttpSessionProtocol | None = None,
    timeout: float = 10.0,
) -> NewsCalendar:
    """Descarga y parsea el feed JSON semanal de ForexFactory."""
    cleaned_url = url.strip()
    if not cleaned_url:
        raise NewsFeedError("NEWS_FEED_URL está vacío")
    if timeout <= 0:
        raise ValueError("timeout debe ser positivo")

    active_session: HttpSessionProtocol = session if session is not None else requests.Session()
    try:
        response = active_session.get(cleaned_url, timeout=timeout)
    except requests.RequestException as exc:
        raise NewsFeedError(f"Error de red consultando el feed de noticias: {exc}") from exc

    if response.status_code != 200:
        raise NewsFeedError(f"El feed de noticias respondió HTTP {response.status_code}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise NewsFeedError(f"JSON inválido en respuesta del feed de noticias: {exc}") from exc

    return parse_forexfactory_json(payload)


def _format_utc_ns(ts: pd.Timestamp) -> str:
    utc = _require_utc(ts, name="ts")
    sub_ns = utc.microsecond * 1000 + utc.nanosecond
    return f"{utc.strftime('%Y-%m-%dT%H:%M:%S')}.{sub_ns:09d}Z"


def save_news_cache(
    cache_path: Path,
    calendar: NewsCalendar,
    *,
    fetched_at: pd.Timestamp,
) -> Path:
    """Persiste la caché JSON de noticias con `fetched_at` en UTC de forma atómica."""
    out_path = Path(cache_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fetched_utc = _require_utc(fetched_at, name="fetched_at")

    payload = {
        "fetched_at": _format_utc_ns(fetched_utc),
        "events": [
            {
                "timestamp": _format_utc_ns(ev.timestamp),
                "event": ev.event,
                "impact": ev.impact,
                "currency": ev.currency,
                "scheduled": ev.scheduled,
                "all_day": ev.all_day,
            }
            for ev in calendar
        ],
    }

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".tmp.json",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def load_news_cache(cache_path: Path) -> tuple[pd.Timestamp, NewsCalendar]:
    """Lee y valida la caché JSON de noticias; lanza `NewsCacheError` ante corrupción."""
    path = Path(cache_path)
    if not path.is_file():
        raise NewsCacheError(f"No existe caché de noticias en {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NewsCacheError(f"No se pudo leer la caché de noticias: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise NewsCacheError("La caché de noticias no contiene un objeto JSON")

    raw_fetched = raw.get("fetched_at")
    if not isinstance(raw_fetched, str) or not raw_fetched.strip():
        raise NewsCacheError("La caché carece de 'fetched_at'")
    try:
        fetched_at = _require_utc(pd.Timestamp(raw_fetched), name="fetched_at")
    except (ValueError, TypeError) as exc:
        raise NewsCacheError(f"'fetched_at' inválido en caché: {exc}") from exc

    raw_events = raw.get("events")
    if not isinstance(raw_events, list):
        raise NewsCacheError("La caché carece de lista 'events'")

    events: list[NewsEvent] = []
    for item in raw_events:
        if not isinstance(item, Mapping):
            raise NewsCacheError("Elemento inválido dentro de 'events' en caché")
        try:
            ts = _require_utc(pd.Timestamp(str(item["timestamp"])), name="timestamp")
            events.append(
                NewsEvent(
                    timestamp=ts,
                    event=str(item["event"]),
                    impact=str(item["impact"]).lower(),  # type: ignore[arg-type]
                    currency=str(item["currency"]),
                    scheduled=bool(item.get("scheduled", True)),
                    all_day=bool(item.get("all_day", False)),
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise NewsCacheError(f"Evento corrupto en caché: {exc}") from exc

    return fetched_at, NewsCalendar(tuple(events))


class LiveNewsGuard:
    """Guarda en vivo con caché local y política fail-closed (SPEC §3.5).

    Este guard **solo bloquea aperturas nuevas** (`can_open_new_position`).
    No cierra posiciones abiertas (esa responsabilidad pertenece al gestor de riesgo).
    """

    def __init__(
        self,
        *,
        config: NewsFilterConfig | None = None,
        cache_path: Path = DEFAULT_CACHE_PATH,
        max_cache_age: pd.Timedelta = DEFAULT_CACHE_MAX_AGE,
        fetch_fn: Callable[[], NewsCalendar] | None = None,
        feed_url: str = "",
        now_fn: Callable[[], pd.Timestamp] | None = None,
        on_alert: Callable[[str], None] | None = None,
    ) -> None:
        max_age = pd.Timedelta(max_cache_age)
        if max_age <= pd.Timedelta(0):
            raise ValueError("`max_cache_age` debe ser positivo")

        self._config = config or NewsFilterConfig()
        self._cache_path = Path(cache_path)
        self._max_cache_age = max_age
        self._now = now_fn if now_fn is not None else lambda: pd.Timestamp.now(tz="UTC")
        self._on_alert = on_alert
        if fetch_fn is not None:
            self._fetch_fn = fetch_fn
        else:
            url = feed_url.strip()
            self._fetch_fn = lambda: fetch_forexfactory_calendar(url)

        self._state: Literal["feed_ok", "cache_fallback", "fail_closed"] | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache_path: Path = DEFAULT_CACHE_PATH,
        fetch_fn: Callable[[], NewsCalendar] | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
        on_alert: Callable[[str], None] | None = None,
    ) -> LiveNewsGuard:
        """Instancia el guard en vivo leyendo configuración desde `Settings`."""
        return cls(
            config=NewsFilterConfig.from_settings(settings),
            cache_path=cache_path,
            max_cache_age=pd.Timedelta(hours=settings.news_cache_max_age_hours),
            fetch_fn=fetch_fn,
            feed_url=settings.news_feed_url,
            now_fn=now_fn,
            on_alert=on_alert,
        )

    def _transition_alert(
        self,
        new_state: Literal["feed_ok", "cache_fallback", "fail_closed"],
        message: str | None = None,
    ) -> None:
        if new_state == self._state:
            return
        self._state = new_state
        if new_state != "feed_ok" and message and self._on_alert is not None:
            try:
                self._on_alert(message)
            except Exception:
                logger.exception("Fallo al ejecutar callback on_alert en LiveNewsGuard")

    def can_open_new_position(self, now: pd.Timestamp | None = None) -> GuardDecision:
        """Evalúa si está permitido abrir una posición nueva en el instante `now` (UTC)."""
        try:
            now_utc = _require_utc(self._now() if now is None else now, name="now")
        except (ValueError, TypeError) as exc:
            self._transition_alert(
                "fail_closed",
                f"ALERTA FAIL-CLOSED: marca de tiempo inválida en reloj ({exc}).",
            )
            return GuardDecision(
                allowed=False,
                reason=f"reloj inválido (fail-closed): {exc}",
                source="none",
            )

        try:
            return self._decide(now_utc)
        except Exception as exc:
            # Última red de seguridad: cualquier fallo imprevisto bloquea entradas.
            logger.exception("Error inesperado en LiveNewsGuard; fail-closed")
            self._transition_alert(
                "fail_closed",
                f"ALERTA FAIL-CLOSED: error inesperado en el filtro de noticias ({exc}).",
            )
            return GuardDecision(
                allowed=False,
                reason=f"error inesperado (fail-closed): {exc}",
                source="none",
            )

    def _decide(self, now_utc: pd.Timestamp) -> GuardDecision:
        try:
            calendar = self._fetch_fn()
            if not isinstance(calendar, NewsCalendar):
                raise NewsFeedError(
                    f"El feed devolvió {type(calendar).__name__} en lugar de NewsCalendar"
                )
        except Exception as feed_exc:
            return self._fallback_to_cache(now_utc, feed_exc)

        try:
            save_news_cache(self._cache_path, calendar, fetched_at=now_utc)
        except Exception as exc:
            logger.warning("No se pudo actualizar caché de noticias %s: %s", self._cache_path, exc)

        self._transition_alert("feed_ok")
        blocked = is_blocked(now_utc, calendar, self._config)
        return GuardDecision(
            allowed=not blocked,
            reason="bloqueado por noticia en feed" if blocked else "feed OK sin bloqueo",
            source="feed",
        )

    def _fallback_to_cache(self, now_utc: pd.Timestamp, feed_exc: Exception) -> GuardDecision:
        try:
            fetched_at, cached_calendar = load_news_cache(self._cache_path)
        except Exception as cache_exc:
            self._transition_alert(
                "fail_closed",
                "ALERTA FAIL-CLOSED: feed de noticias caído y caché ausente o corrupta; "
                "se bloquean nuevas entradas.",
            )
            return GuardDecision(
                allowed=False,
                reason=f"feed caído ({feed_exc}) y caché inválida ({cache_exc})",
                source="none",
            )

        age = now_utc - fetched_at
        if age < pd.Timedelta(0):
            self._transition_alert(
                "fail_closed",
                "ALERTA FAIL-CLOSED: feed caído y caché con fecha futura respecto al reloj; "
                "se bloquean nuevas entradas.",
            )
            return GuardDecision(
                allowed=False,
                reason="feed caído y caché con marca temporal futura (fail-closed)",
                source="none",
            )

        if age > self._max_cache_age:
            self._transition_alert(
                "fail_closed",
                f"ALERTA FAIL-CLOSED: feed caído y caché vencida (antigüedad {age} > "
                f"{self._max_cache_age}); se bloquean nuevas entradas.",
            )
            return GuardDecision(
                allowed=False,
                reason="feed caído y caché vencida (fail-closed)",
                source="none",
            )

        self._transition_alert(
            "cache_fallback",
            f"ALERTA: feed de noticias no responde ({feed_exc}); usando caché local "
            f"(antigüedad {age}).",
        )
        blocked = is_blocked(now_utc, cached_calendar, self._config)
        return GuardDecision(
            allowed=not blocked,
            reason="bloqueado por noticia en caché" if blocked else "caché válida sin bloqueo",
            source="cache",
        )
