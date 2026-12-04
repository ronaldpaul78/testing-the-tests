"""Descarga histórica paginada desde OANDA v20 REST con precios bid/ask (SPEC §2 y §3).

Reutiliza `Settings`, `validate_ohlcv`, `load_parquet` y `save_parquet`.
Cada vela se indexa por su hora de apertura en UTC estricto, descartando velas
incompletas (`complete=False`) y escribiendo en Parquet de forma atómica.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import requests

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.data.fetcher import load_parquet, save_parquet, validate_ohlcv

OANDA_BASE_URLS: dict[Literal["practice", "live"], str] = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}

GRANULARITY_MAP: dict[str, str] = {
    "15m": "M15",
    "1h": "H1",
}
GRANULARITY_STEP: dict[str, pd.Timedelta] = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
}

DXY_INSTRUMENTS: tuple[str, ...] = (
    "EUR_USD",
    "USD_JPY",
    "GBP_USD",
    "USD_CAD",
    "USD_SEK",
    "USD_CHF",
)
OPTIONAL_AUX_INSTRUMENTS: tuple[str, ...] = ("USB10Y_USD",)
DEFAULT_INSTRUMENTS: tuple[str, ...] = ("XAU_USD", *DXY_INSTRUMENTS)

MAX_CANDLES_PER_REQUEST: int = 5000
CANDLE_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "bid_close",
    "ask_close",
    "spread_close",
)

_INSTRUMENT_RE = re.compile(r"^[A-Z0-9]+_[A-Z0-9]+$")
logger = logging.getLogger(__name__)


class HttpResponseProtocol(Protocol):
    """Interfaz mínima de una respuesta HTTP compatible con `requests.Response`."""

    status_code: int
    headers: Mapping[str, str]
    text: str

    def json(self) -> Any: ...


class HttpSessionProtocol(Protocol):
    """Interfaz mínima de una sesión HTTP compatible con `requests.Session`."""

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        params: Mapping[str, str | int],
        timeout: float,
    ) -> HttpResponseProtocol: ...


class OandaAPIError(RuntimeError):
    """Error base al comunicarse con la API REST de OANDA (sin secretos)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        endpoint: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.endpoint = endpoint


class OandaClientError(OandaAPIError):
    """Error HTTP 4xx no recuperable (400/401/403/404); no debe reintentarse."""


class OandaServerError(OandaAPIError):
    """Error transitorio (429/5xx/red/JSON) tras agotar los reintentos configurados."""


@dataclass(frozen=True)
class DownloadResult:
    """Resultado estructurado de una descarga o actualización incremental en Parquet."""

    instrument: str
    granularity: str
    path: Path | None
    new_rows: int
    total_rows: int


def map_granularity(granularity: str) -> str:
    """Convierte la granularidad del proyecto (`15m`, `1h`) al código OANDA (`M15`, `H1`)."""
    if granularity not in GRANULARITY_MAP:
        raise ValueError(
            f"Granularidad no soportada: {granularity!r}. Usa una de {sorted(GRANULARITY_MAP)}"
        )
    return GRANULARITY_MAP[granularity]


def granularity_timedelta(granularity: str) -> pd.Timedelta:
    """Devuelve la duración exacta de una vela para la granularidad indicada."""
    if granularity not in GRANULARITY_STEP:
        raise ValueError(
            f"Granularidad no soportada: {granularity!r}. Usa una de {sorted(GRANULARITY_STEP)}"
        )
    return GRANULARITY_STEP[granularity]


def validate_instrument(instrument: str) -> str:
    """Valida el formato estándar OANDA (`XAU_USD`, `EUR_USD`, etc.)."""
    cleaned = instrument.strip().upper()
    if not _INSTRUMENT_RE.match(cleaned):
        raise ValueError(
            f"Instrumento OANDA inválido: {instrument!r} (formato esperado p. ej. 'XAU_USD')"
        )
    return cleaned


def format_rfc3339(ts: pd.Timestamp) -> str:
    """Formatea un `Timestamp` con zona horaria a RFC3339 UTC con nanosegundos."""
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        raise ValueError("La marca de tiempo debe incluir zona horaria explícita")
    utc = stamp.tz_convert("UTC")
    subsecond_ns = utc.microsecond * 1000 + utc.nanosecond
    return f"{utc.strftime('%Y-%m-%dT%H:%M:%S')}.{subsecond_ns:09d}Z"


def parquet_path_for(
    instrument: str,
    granularity: str,
    data_dir: Path = Path("data_store"),
) -> Path:
    """Ruta canónica Parquet en `data_store/<INSTRUMENT>_<GRAN>.parquet`."""
    inst = validate_instrument(instrument)
    map_granularity(granularity)
    return Path(data_dir) / f"{inst}_{granularity}.parquet"


def _require_utc(ts: pd.Timestamp, *, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        raise ValueError(f"`{name}` debe tener zona horaria explícita (UTC)")
    return stamp.tz_convert("UTC")


def _empty_candles_frame() -> pd.DataFrame:
    empty_idx = pd.DatetimeIndex([], dtype="datetime64[ns, UTC]", name="timestamp")
    return pd.DataFrame(
        {col: pd.Series(dtype="float64") for col in CANDLE_COLUMNS},
        index=empty_idx,
    )


def _extract_quote_ohlc(
    candle: Mapping[str, Any],
    side: Literal["bid", "ask"],
) -> tuple[float, ...]:
    quote = candle.get(side)
    if not isinstance(quote, Mapping):
        raise ValueError(f"La vela cerrada carece del bloque '{side}'")
    try:
        return tuple(float(quote[field]) for field in ("o", "h", "l", "c"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Bloque '{side}' incompleto o no numérico en vela OANDA") from exc


def _parse_rfc3339_timestamps(raw_times: list[str]) -> pd.DatetimeIndex:
    try:
        parsed = pd.to_datetime(raw_times, format="ISO8601", utc=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Marca de tiempo RFC3339 inválida en respuesta OANDA: {exc}") from exc
    idx = pd.DatetimeIndex(parsed, name="timestamp")
    if idx.isna().any():
        raise ValueError("Existen marcas de tiempo nulas en la respuesta OANDA")
    return idx.as_unit("ns")


def parse_candles(
    payload: Mapping[str, Any],
    *,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convierte el JSON de `/instruments/{instrument}/candles` en DataFrame UTC validado.

    Función pura (sin E/S ni red):
    - Descarta cualquier vela con `complete != True` (también en medio de la página).
    - Parsea marcas RFC3339 con nanosegundos a `DatetimeIndex` en UTC.
    - Calcula `open, high, low, close` como punto medio `(bid + ask) / 2`, además de
      `bid_close`, `ask_close`, `spread_close` (`ask_close - bid_close`) y `volume`.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("La respuesta de OANDA debe ser un objeto JSON")
    raw_candles = payload.get("candles")
    if raw_candles is None:
        raise ValueError("La respuesta de OANDA no incluye la clave 'candles'")
    if not isinstance(raw_candles, list):
        raise ValueError("El campo 'candles' de OANDA debe ser una lista")

    times: list[str] = []
    rows: list[dict[str, float]] = []
    for item in raw_candles:
        if not isinstance(item, Mapping):
            raise ValueError("Cada elemento en 'candles' debe ser un objeto JSON")
        if item.get("complete") is not True:
            continue

        raw_time = item.get("time")
        if not isinstance(raw_time, str) or not raw_time.strip():
            raise ValueError("Vela cerrada sin marca temporal 'time'")

        bid_o, bid_h, bid_l, bid_c = _extract_quote_ohlc(item, "bid")
        ask_o, ask_h, ask_l, ask_c = _extract_quote_ohlc(item, "ask")
        try:
            volume = float(item["volume"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Vela cerrada sin campo 'volume' numérico") from exc

        if bid_c <= 0 or ask_c <= 0:
            raise ValueError("Los precios bid/ask de cierre deben ser estrictamente positivos")
        spread_c = ask_c - bid_c
        if not np.isfinite(spread_c):
            raise ValueError("El spread calculado no es finito")

        times.append(raw_time)
        rows.append(
            {
                "open": (bid_o + ask_o) / 2.0,
                "high": (bid_h + ask_h) / 2.0,
                "low": (bid_l + ask_l) / 2.0,
                "close": (bid_c + ask_c) / 2.0,
                "volume": volume,
                "bid_close": bid_c,
                "ask_close": ask_c,
                "spread_close": spread_c,
            }
        )

    if not rows:
        return _empty_candles_frame()

    index = _parse_rfc3339_timestamps(times)
    frame = pd.DataFrame(rows, index=index)
    validated = validate_ohlcv(frame, as_of=as_of)
    return validated[list(CANDLE_COLUMNS)]


def write_parquet_atomic(
    df: pd.DataFrame,
    target_path: Path,
    *,
    as_of: pd.Timestamp | None = None,
) -> Path:
    """Valida y escribe un DataFrame OHLCV en Parquet de forma atómica (`os.replace`).

    Escribe primero en un archivo temporal dentro del mismo directorio para que un fallo
    a mitad de escritura nunca corrompa el Parquet existente.
    """
    out_path = Path(target_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".tmp.parquet",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_parquet(df, tmp_path, as_of=as_of)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def sanitize_secret(text: str, secret: str) -> str:
    """Enmascara un secreto (token) en cualquier cadena de texto o error."""
    if secret:
        return text.replace(secret, "***")
    return text


_sanitize_secret = sanitize_secret


def extract_error_detail(response: HttpResponseProtocol, token: str) -> str:
    """Extrae un detalle corto y sanitizado de una respuesta HTTP de error."""
    raw = ""
    try:
        body = response.json()
        if isinstance(body, Mapping) and "errorMessage" in body:
            raw = str(body["errorMessage"])
    except Exception:
        raw = ""
    if not raw:
        raw = str(getattr(response, "text", "")).strip()
    if len(raw) > 300:
        raw = raw[:300] + "..."
    return sanitize_secret(raw or "sin detalle", token)


_extract_error_detail = extract_error_detail


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Parsea la cabecera `Retry-After` en segundos si es válida."""
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    value = lowered.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if not np.isfinite(seconds) or seconds < 0:
        return None
    return seconds


_parse_retry_after = parse_retry_after


class OandaNetworkError(OandaServerError):
    """Error transitorio de red/timeout antes de confirmar recepción en el servidor."""


class OandaRestTransport:
    """Transporte HTTP REST v20 de OANDA compartido (reintentos solo en GET, token blindado)."""

    def __init__(
        self,
        *,
        environment: Literal["practice", "live"],
        token: str,
        session: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        timeout: float = 15.0,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        max_backoff: float = 60.0,
        base_url_override: str | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout debe ser positivo")
        if max_retries < 0:
            raise ValueError("max_retries debe ser >= 0")
        if base_backoff < 0 or max_backoff < 0:
            raise ValueError("Los tiempos de backoff no pueden ser negativos")

        self._environment: Literal["practice", "live"] = environment
        self._base_url: str = (
            base_url_override.rstrip("/")
            if base_url_override is not None
            else OANDA_BASE_URLS[environment]
        )
        self._token = token
        self._session: Any = session if session is not None else requests.Session()
        self._sleep = sleep_fn
        self._timeout = float(timeout)
        self._max_retries = int(max_retries)
        self._base_backoff = float(base_backoff)
        self._max_backoff = float(max_backoff)

    def __repr__(self) -> str:
        return (
            f"OandaRestTransport(environment={self._environment!r}, "
            f"base_url={self._base_url!r}, timeout={self._timeout}, "
            f"max_retries={self._max_retries})"
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def environment(self) -> Literal["practice", "live"]:
        return self._environment

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def max_retries(self) -> int:
        return self._max_retries

    def require_token(self) -> str:
        token = self._token.strip()
        if not token:
            raise ValueError("Falta OANDA_API_TOKEN en la configuración (.env)")
        return token

    def _headers(
        self,
        token: str,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept-Datetime-Format": "RFC3339",
        }
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def get_json(
        self,
        endpoint: str,
        *,
        params: Mapping[str, str | int] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any]:
        """Ejecuta GET con reintentos (429/5xx/timeout) y devuelve el JSON decodificado."""
        token = self.require_token()
        url = f"{self._base_url}{endpoint}"
        headers = self._headers(token, extra_headers)
        query = dict(params) if params is not None else {}

        for attempt in range(self._max_retries + 1):
            try:
                response = self._session.get(
                    url,
                    headers=headers,
                    params=query,
                    timeout=self._timeout,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt >= self._max_retries:
                    msg = sanitize_secret(str(exc), token)
                    raise OandaNetworkError(
                        f"Fallo de red en {endpoint} tras {self._max_retries + 1} intentos: {msg}",
                        status_code=None,
                        endpoint=endpoint,
                    ) from None
                self._sleep(min(self._base_backoff * (2**attempt), self._max_backoff))
                continue
            except requests.RequestException as exc:
                msg = sanitize_secret(str(exc), token)
                raise OandaClientError(
                    f"Error en la petición HTTP a {endpoint}: {msg}",
                    status_code=None,
                    endpoint=endpoint,
                ) from None

            status = response.status_code
            if status == 200:
                return self._decode_json_mapping(response, endpoint=endpoint, token=token)

            detail = extract_error_detail(response, token)
            if status == 429 or 500 <= status < 600:
                if attempt >= self._max_retries:
                    raise OandaServerError(
                        f"Error HTTP {status} en {endpoint} tras {self._max_retries + 1} "
                        f"intentos: {detail}",
                        status_code=status,
                        endpoint=endpoint,
                    )
                retry_after = parse_retry_after(response.headers) if status == 429 else None
                wait = (
                    min(retry_after, self._max_backoff)
                    if retry_after is not None
                    else min(self._base_backoff * (2**attempt), self._max_backoff)
                )
                self._sleep(wait)
                continue

            if 400 <= status < 500:
                raise OandaClientError(
                    f"Error HTTP {status} en {endpoint}: {detail}",
                    status_code=status,
                    endpoint=endpoint,
                )

            raise OandaServerError(
                f"Código HTTP inesperado {status} en {endpoint}: {detail}",
                status_code=status,
                endpoint=endpoint,
            )

        raise OandaServerError(f"Reintentos agotados en {endpoint}", endpoint=endpoint)

    def send_json(
        self,
        method: Literal["POST", "PUT"],
        endpoint: str,
        *,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Envía POST/PUT sin reintentos ciegos; distingue fallo de red ambiguo."""
        token = self.require_token()
        url = f"{self._base_url}{endpoint}"
        headers = self._headers(token, {"Content-Type": "application/json"})
        caller = self._session.post if method == "POST" else self._session.put

        try:
            response = caller(
                url,
                headers=headers,
                json=dict(payload),
                timeout=self._timeout,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            msg = sanitize_secret(str(exc), token)
            raise OandaNetworkError(
                f"Fallo de red/timeout en {method} {endpoint}: {msg}",
                status_code=None,
                endpoint=endpoint,
            ) from None
        except requests.RequestException as exc:
            msg = sanitize_secret(str(exc), token)
            raise OandaClientError(
                f"Error en petición {method} {endpoint}: {msg}",
                status_code=None,
                endpoint=endpoint,
            ) from None

        status = response.status_code
        if status in (200, 201):
            return self._decode_json_mapping(response, endpoint=endpoint, token=token)

        detail = extract_error_detail(response, token)
        if status == 429 or 500 <= status < 600:
            raise OandaServerError(
                f"Error HTTP {status} en {method} {endpoint}: {detail}",
                status_code=status,
                endpoint=endpoint,
            )
        if 400 <= status < 500:
            raise OandaClientError(
                f"Error HTTP {status} en {method} {endpoint}: {detail}",
                status_code=status,
                endpoint=endpoint,
            )
        raise OandaServerError(
            f"Código HTTP inesperado {status} en {method} {endpoint}: {detail}",
            status_code=status,
            endpoint=endpoint,
        )

    @staticmethod
    def _decode_json_mapping(
        response: HttpResponseProtocol,
        *,
        endpoint: str,
        token: str,
    ) -> Mapping[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            msg = sanitize_secret(str(exc), token)
            raise OandaServerError(
                f"Respuesta JSON inválida de OANDA en {endpoint}: {msg}",
                status_code=response.status_code,
                endpoint=endpoint,
            ) from None
        if not isinstance(payload, Mapping):
            raise OandaServerError(
                f"Estructura JSON inesperada de OANDA en {endpoint}",
                status_code=response.status_code,
                endpoint=endpoint,
            )
        return payload


class OandaHistoryClient:
    """Cliente paginado para descarga histórica de velas desde OANDA v20 REST."""

    def __init__(
        self,
        settings: Settings,
        *,
        session: HttpSessionProtocol | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], pd.Timestamp] | None = None,
        timeout: float = 15.0,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        max_backoff: float = 60.0,
        page_size: int = MAX_CANDLES_PER_REQUEST,
    ) -> None:
        if not 1 <= page_size <= MAX_CANDLES_PER_REQUEST:
            raise ValueError(f"page_size debe estar entre 1 y {MAX_CANDLES_PER_REQUEST}")

        self._transport = OandaRestTransport(
            environment=settings.oanda_environment,
            token=settings.oanda_api_token,
            session=session,
            sleep_fn=sleep_fn,
            timeout=timeout,
            max_retries=max_retries,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
        )
        self._now = now_fn if now_fn is not None else lambda: pd.Timestamp.now(tz="UTC")
        self._page_size = int(page_size)

    def __repr__(self) -> str:
        return (
            f"OandaHistoryClient(environment={self._transport.environment!r}, "
            f"base_url={self.base_url!r}, timeout={self._transport.timeout}, "
            f"max_retries={self._transport.max_retries}, page_size={self._page_size})"
        )

    @property
    def base_url(self) -> str:
        """URL base de OANDA según `Settings.oanda_environment`."""
        return self._transport.base_url

    def _require_token(self) -> str:
        return self._transport.require_token()

    def _request_candles(
        self,
        *,
        endpoint: str,
        oanda_gran: str,
        cursor: pd.Timestamp,
    ) -> Mapping[str, Any]:
        params: dict[str, str | int] = {
            "granularity": oanda_gran,
            "price": "BA",
            "from": format_rfc3339(cursor),
            "count": self._page_size,
        }
        return self._transport.get_json(endpoint, params=params)

    def fetch_candles(
        self,
        instrument: str,
        granularity: str,
        start: pd.Timestamp,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Descarga velas cerradas en el intervalo semiabierto `[start, end)` en UTC."""
        inst = validate_instrument(instrument)
        oanda_gran = map_granularity(granularity)
        step = granularity_timedelta(granularity)
        self._require_token()

        now_utc = _require_utc(self._now(), name="now")
        start_utc = _require_utc(start, name="start")
        end_utc = now_utc if end is None else _require_utc(end, name="end")
        if start_utc >= end_utc:
            raise ValueError("`start` debe ser estrictamente anterior a `end`")

        endpoint = f"/v3/instruments/{inst}/candles"
        cursor = start_utc
        last_seen_ts: pd.Timestamp | None = None
        pages: list[pd.DataFrame] = []

        while cursor < end_utc:
            payload = self._request_candles(
                endpoint=endpoint,
                oanda_gran=oanda_gran,
                cursor=cursor,
            )
            raw_candles = payload.get("candles")
            if raw_candles is None or not isinstance(raw_candles, list):
                raise OandaServerError(
                    f"Respuesta sin lista 'candles' en {endpoint}",
                    status_code=200,
                    endpoint=endpoint,
                )
            if not raw_candles:
                break

            raw_times_list: list[str] = []
            for item in raw_candles:
                if not isinstance(item, Mapping) or not isinstance(item.get("time"), str):
                    raise OandaServerError(
                        f"Elemento inválido en 'candles' recibido desde {endpoint}",
                        status_code=200,
                        endpoint=endpoint,
                    )
                raw_times_list.append(item["time"])

            raw_times = _parse_rfc3339_timestamps(raw_times_list)
            reached_end = bool((raw_times >= end_utc).any())
            has_trailing_incomplete = raw_candles[-1].get("complete") is not True

            parsed = parse_candles(payload, as_of=now_utc)
            if not parsed.empty:
                parsed = parsed.loc[(parsed.index >= start_utc) & (parsed.index < end_utc)]
                if last_seen_ts is not None:
                    parsed = parsed.loc[parsed.index > last_seen_ts]

            if parsed.empty:
                break

            pages.append(parsed)
            page_last_ts = pd.Timestamp(parsed.index[-1])
            if last_seen_ts is not None and page_last_ts <= last_seen_ts:
                break
            last_seen_ts = page_last_ts

            if reached_end or has_trailing_incomplete:
                break

            cursor = page_last_ts + step

        if not pages:
            return _empty_candles_frame()

        combined = pd.concat(pages)
        combined = combined.loc[~combined.index.duplicated(keep="last")]
        validated = validate_ohlcv(combined, as_of=now_utc)
        return validated[list(CANDLE_COLUMNS)]

    def sync_to_parquet(
        self,
        instrument: str,
        granularity: str,
        start: pd.Timestamp,
        end: pd.Timestamp | None = None,
        *,
        data_dir: Path = Path("data_store"),
    ) -> DownloadResult:
        """Descarga o actualiza incrementalmente `data_store/<INSTRUMENT>_<GRAN>.parquet`."""
        inst = validate_instrument(instrument)
        map_granularity(granularity)
        self._require_token()

        now_utc = _require_utc(self._now(), name="now")
        start_utc = _require_utc(start, name="start")
        end_utc = now_utc if end is None else _require_utc(end, name="end")
        if start_utc >= end_utc:
            raise ValueError("`start` debe ser estrictamente anterior a `end`")

        target_path = parquet_path_for(inst, granularity, data_dir=data_dir)
        if target_path.exists():
            existing = load_parquet(target_path, as_of=now_utc)
            first_ts = pd.Timestamp(existing.index[0])
            last_ts = pd.Timestamp(existing.index[-1])
            step = granularity_timedelta(granularity)

            frames_to_merge: list[pd.DataFrame] = []
            new_rows = 0

            if start_utc < first_ts:
                backfill_end = min(first_ts, end_utc)
                backfill_df = self.fetch_candles(inst, granularity, start_utc, backfill_end)
                backfill_new = (
                    backfill_df.loc[backfill_df.index < first_ts]
                    if not backfill_df.empty
                    else backfill_df
                )
                if backfill_new.empty:
                    logger.warning(
                        "Backfill no realizado para %s (%s): sin velas cerradas en [%s, %s).",
                        inst,
                        granularity,
                        format_rfc3339(start_utc),
                        format_rfc3339(backfill_end),
                    )
                else:
                    frames_to_merge.append(backfill_new)
                    new_rows += len(backfill_new)

            frames_to_merge.append(existing)

            if last_ts + step < end_utc:
                forward_df = self.fetch_candles(inst, granularity, last_ts, end_utc)
                forward_rows = (
                    int((forward_df.index > last_ts).sum()) if not forward_df.empty else 0
                )
                if forward_rows > 0:
                    frames_to_merge.append(forward_df)
                    new_rows += forward_rows

            if new_rows == 0:
                return DownloadResult(
                    instrument=inst,
                    granularity=granularity,
                    path=target_path,
                    new_rows=0,
                    total_rows=len(existing),
                )

            combined = pd.concat(frames_to_merge)
            combined = combined.loc[~combined.index.duplicated(keep="last")]
            validated = validate_ohlcv(combined, as_of=now_utc)
            write_parquet_atomic(validated, target_path, as_of=now_utc)
            return DownloadResult(
                instrument=inst,
                granularity=granularity,
                path=target_path,
                new_rows=new_rows,
                total_rows=len(validated),
            )

        downloaded = self.fetch_candles(inst, granularity, start_utc, end_utc)
        if downloaded.empty:
            return DownloadResult(
                instrument=inst,
                granularity=granularity,
                path=None,
                new_rows=0,
                total_rows=0,
            )

        write_parquet_atomic(downloaded, target_path, as_of=now_utc)
        return DownloadResult(
            instrument=inst,
            granularity=granularity,
            path=target_path,
            new_rows=len(downloaded),
            total_rows=len(downloaded),
        )
