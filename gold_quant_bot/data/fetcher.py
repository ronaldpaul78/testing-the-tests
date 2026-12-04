"""Cargador local Parquet/CSV para series OHLCV (SPEC §2 y §3.1).

Soporta exportaciones de Dukascopy (`Gmt time`, formato `dd.mm.yyyy HH:MM:SS.fff`)
y archivos genéricos OHLCV en CSV o Parquet. Toda salida se valida con índice
UTC estricto, ordenada, sin duplicados y sin velas futuras.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from gold_quant_bot.data.synchronizer import ensure_utc_index

SourceFormat = Literal["auto", "dukascopy", "generic"]

REQUIRED_OHLC_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
OPTIONAL_OHLCV_COLUMNS: tuple[str, ...] = ("volume",)
TIMESTAMP_CANDIDATES: tuple[str, ...] = (
    "gmt time",
    "local time",
    "timestamp_utc",
    "time_utc",
    "utc_time",
    "time (utc)",
    "timestamp",
    "datetime",
    "time",
    "date",
    "utc",
)
UTC_IMPLIED_COLUMNS: frozenset[str] = frozenset(
    {"gmt time", "timestamp_utc", "time_utc", "utc_time", "time (utc)", "utc"}
)
DUKASCOPY_TIME_FORMATS: tuple[str, ...] = ("%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S")
_DUKASCOPY_DATE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}:\d{2}")
_DUKASCOPY_OFFSET_RE = re.compile(
    r"^(\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+GMT([+-])(\d{2}):?(\d{2})$",
    re.IGNORECASE,
)
_TZ_SUFFIX_RE =re.compile(r"(?:Z|[+-]\d{2}:?\d{2}|\s(?:UTC|GMT))$", re.IGNORECASE)


def _normalize_as_of(as_of: pd.Timestamp | None) -> pd.Timestamp:
    if as_of is None:
        return pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is None:
        raise ValueError("as_of debe incluir zona horaria explícita (p. ej. UTC)")
    return ts.tz_convert("UTC")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    normalized = [str(col).strip().lower() for col in out.columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Existen columnas duplicadas al normalizar nombres a minúsculas")
    out.columns = normalized
    return out


def _detect_csv_separator(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if ";" in stripped and "," not in stripped:
                return ";"
            return ","
    return ","


def _find_timestamp_column(columns: pd.Index) -> str | None:
    col_set = set(columns)
    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in col_set:
            return candidate
    return None


def _detect_format(
    df: pd.DataFrame,
    ts_col: str,
    source_format: SourceFormat,
) -> Literal["dukascopy", "generic"]:
    if source_format != "auto":
        return source_format
    if ts_col in {"gmt time", "local time"}:
        return "dukascopy"
    sample = df[ts_col].dropna().astype(str).str.strip().head(5)
    if not sample.empty and sample.str.match(_DUKASCOPY_DATE_RE).all():
        return "dukascopy"
    return "generic"


def _localize_naive_index(
    index: pd.DatetimeIndex,
    *,
    source_tz: str | None,
    implied_utc: bool,
) -> pd.DatetimeIndex:
    if source_tz is not None:
        tz = ZoneInfo(source_tz)
        return index.tz_localize(tz).tz_convert("UTC")
    if implied_utc:
        return index.tz_localize("UTC")
    raise ValueError(
        "Las marcas de tiempo no tienen zona horaria; especifica `source_tz` para evitar desfases"
    )


def _parse_dukascopy_strings(
    cleaned: pd.Series,
    *,
    source_tz: str | None,
    implied_utc: bool,
) -> pd.DatetimeIndex:
    # Exportación "Local time" de Dukascopy: "02.01.2024 09:00:00.000 GMT-0500".
    # El desplazamiento se aplica a mano: dateutil interpreta "GMT-0500" con el
    # signo POSIX invertido (UTC+5) y además ignora `dayfirst`.
    offset_parts = cleaned.str.extract(_DUKASCOPY_OFFSET_RE)
    if bool(offset_parts[0].notna().all()):
        local_naive: pd.DatetimeIndex | None = None
        for fmt in DUKASCOPY_TIME_FORMATS:
            try:
                local_naive = pd.DatetimeIndex(pd.to_datetime(offset_parts[0], format=fmt))
                break
            except (ValueError, TypeError):
                continue
        if local_naive is None or local_naive.isna().any():
            raise ValueError("Marcas de tiempo Dukascopy con desplazamiento no interpretables")
        sign = np.where(offset_parts[1].to_numpy() == "-", -1, 1)
        minutes = sign * (
            offset_parts[2].astype(int).to_numpy() * 60 + offset_parts[3].astype(int).to_numpy()
        )
        utc_naive = local_naive - pd.to_timedelta(minutes, unit="min")
        return utc_naive.tz_localize("UTC")
    if bool(offset_parts[0].notna().any()):
        raise ValueError("Mezcla de marcas Dukascopy con y sin desplazamiento GMT±HHMM")

    has_gmt_suffix = cleaned.str.contains(r"\s+(?:GMT|UTC)$", case=False, regex=True)
    stripped = cleaned.str.replace(r"\s+(?:GMT|UTC)$", "", regex=True, case=False).str.strip()
    effective_implied_utc = implied_utc or bool(has_gmt_suffix.all())

    parsed: pd.DatetimeIndex | None = None
    for fmt in DUKASCOPY_TIME_FORMATS:
        try:
            parsed = pd.DatetimeIndex(pd.to_datetime(stripped, format=fmt))
            break
        except (ValueError, TypeError):
            continue

    if parsed is None:
        return _parse_generic_strings(
            cleaned,
            source_tz=source_tz,
            implied_utc=effective_implied_utc,
            dayfirst=True,
        )

    if parsed.isna().any():
        raise ValueError("Existen marcas de tiempo inválidas o nulas en el archivo Dukascopy")
    return _localize_naive_index(
        parsed,
        source_tz=source_tz,
        implied_utc=effective_implied_utc,
    )


def _parse_generic_strings(
    cleaned: pd.Series,
    *,
    source_tz: str | None,
    implied_utc: bool,
    dayfirst: bool = False,
) -> pd.DatetimeIndex:
    if cleaned.isna().any() or (cleaned == "").any():
        raise ValueError("Existen marcas de tiempo vacías o nulas")

    has_tz = cleaned.str.contains(_TZ_SUFFIX_RE, regex=True)
    if bool(has_tz.all()):
        utc_ready = cleaned.str.replace(r"\s+(UTC|GMT)$", "Z", regex=True, case=False)
        parsed = pd.DatetimeIndex(pd.to_datetime(utc_ready, format="mixed", utc=True))
        if parsed.isna().any():
            raise ValueError("No se pudieron interpretar todas las marcas de tiempo")
        return parsed

    if bool(has_tz.any()):
        raise ValueError("Mezcla de marcas de tiempo con y sin zona horaria en la misma columna")

    parsed_naive = pd.DatetimeIndex(pd.to_datetime(cleaned, dayfirst=dayfirst))
    if parsed_naive.isna().any():
        raise ValueError("No se pudieron interpretar todas las marcas de tiempo")
    if parsed_naive.tz is not None:
        return parsed_naive.tz_convert("UTC")
    return _localize_naive_index(parsed_naive, source_tz=source_tz, implied_utc=implied_utc)


def _parse_timestamp_series(
    raw: pd.Series,
    *,
    source_tz: str | None,
    implied_utc: bool,
    dukascopy: bool,
) -> pd.DatetimeIndex:
    if raw.isna().any():
        raise ValueError("Existen marcas de tiempo nulas en los datos")
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return pd.DatetimeIndex(raw).tz_convert("UTC")
    if pd.api.types.is_datetime64_any_dtype(raw):
        return _localize_naive_index(
            pd.DatetimeIndex(raw),
            source_tz=source_tz,
            implied_utc=implied_utc,
        )

    cleaned = raw.astype(str).str.strip()
    if dukascopy:
        return _parse_dukascopy_strings(cleaned, source_tz=source_tz, implied_utc=implied_utc)
    return _parse_generic_strings(cleaned, source_tz=source_tz, implied_utc=implied_utc)


def _validate_ohlcv_values(df: pd.DataFrame) -> None:
    ohlc = df[list(REQUIRED_OHLC_COLUMNS)]
    any_na = ohlc.isna().any(axis=1)
    all_na = ohlc.isna().all(axis=1)
    if bool((any_na & ~all_na).any()):
        raise ValueError("Existen velas con campos OHLC parcialmente nulos")

    valid = ohlc.loc[~all_na]
    if valid.empty:
        raise ValueError("Todas las velas OHLC son nulas")

    vals = valid.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Existen valores no finitos en OHLC")
    if (vals <= 0).any():
        raise ValueError("Los precios OHLC deben ser estrictamente positivos")

    max_oc = np.maximum(valid["open"], valid["close"])
    min_oc = np.minimum(valid["open"], valid["close"])
    coherent = (
        (valid["high"] >= valid["low"])
        & (valid["high"] >= max_oc)
        & (valid["low"] <= min_oc)
    )
    if not bool(coherent.all()):
        raise ValueError("Velas OHLC incoherentes: high/low fuera de rango")

    if "volume" in df.columns:
        vol = df["volume"].dropna().to_numpy(dtype=float)
        if not np.isfinite(vol).all() or (vol < 0).any():
            raise ValueError("El volumen debe ser finito y no negativo")


def validate_ohlcv(
    df: pd.DataFrame,
    *,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Valida y normaliza un DataFrame OHLCV en UTC estricto.

    Garantiza:
    - Columnas obligatorias ``open, high, low, close`` en ``float64`` (y ``volume`` si existe).
    - Índice ``DatetimeIndex`` en ``UTC``, sin ``NaT``, sin duplicados y ordenado ascendentemente.
    - Ninguna vela posterior a ``as_of`` (por defecto, la hora UTC actual).
    - Coherencia interna de cada vela no nula (precios > 0, ``low <= open/close <= high``).
    """
    out = _normalize_columns(df)
    if out.empty:
        raise ValueError("El conjunto de datos OHLCV está vacío")

    missing = [col for col in REQUIRED_OHLC_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Faltan columnas OHLC obligatorias: {missing}")

    if not isinstance(out.index, pd.DatetimeIndex):
        raise TypeError("El índice debe ser un DatetimeIndex")
    if out.index.isna().any():
        raise ValueError("El índice contiene marcas de tiempo NaT")

    utc_df = ensure_utc_index(out)
    assert isinstance(utc_df, pd.DataFrame)

    cutoff = _normalize_as_of(as_of)
    if bool((utc_df.index > cutoff).any()):
        raise ValueError("Se detectaron velas futuras posteriores al instante de referencia")

    numeric_cols = [*REQUIRED_OHLC_COLUMNS, *(c for c in OPTIONAL_OHLCV_COLUMNS if c in utc_df)]
    for col in numeric_cols:
        utc_df[col] = pd.to_numeric(utc_df[col], errors="raise").astype("float64")

    _validate_ohlcv_values(utc_df)

    extra_cols = [col for col in utc_df.columns if col not in numeric_cols]
    ordered = utc_df[[*numeric_cols, *extra_cols]]
    ordered.index.name = "timestamp"
    return ordered


def load_csv(
    path: str | Path,
    *,
    source_format: SourceFormat = "auto",
    source_tz: str | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Carga un archivo CSV (Dukascopy o genérico OHLCV) en un DataFrame UTC validado."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo CSV: {file_path}")

    sep = _detect_csv_separator(file_path)
    raw = pd.read_csv(file_path, sep=sep, encoding="utf-8-sig")
    if raw.empty:
        raise ValueError(f"El archivo CSV está vacío: {file_path}")

    df = _normalize_columns(raw)
    ts_col = _find_timestamp_column(df.columns)
    if ts_col is None:
        raise ValueError(
            "No se encontró columna de marcas de tiempo en el CSV "
            f"(columnas disponibles: {list(df.columns)})"
        )

    detected = _detect_format(df, ts_col, source_format)
    implied_utc = ts_col in UTC_IMPLIED_COLUMNS
    index = _parse_timestamp_series(
        df[ts_col],
        source_tz=source_tz,
        implied_utc=implied_utc,
        dukascopy=(detected == "dukascopy"),
    )
    body = df.drop(columns=[ts_col])
    body.index = index
    return validate_ohlcv(body, as_of=as_of)


def load_parquet(
    path: str | Path,
    *,
    source_tz: str | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Carga un archivo Parquet OHLCV y valida su índice UTC."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo Parquet: {file_path}")

    raw = pd.read_parquet(file_path)
    if raw.empty:
        raise ValueError(f"El archivo Parquet está vacío: {file_path}")

    df = _normalize_columns(raw)
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            index_name = str(df.index.name or "").strip().lower()
            df.index = _localize_naive_index(
                df.index,
                source_tz=source_tz,
                implied_utc=index_name in UTC_IMPLIED_COLUMNS,
            )
        return validate_ohlcv(df, as_of=as_of)

    ts_col = _find_timestamp_column(df.columns)
    if ts_col is None:
        raise ValueError("El Parquet no tiene DatetimeIndex ni columna temporal reconocible")

    implied_utc = ts_col in UTC_IMPLIED_COLUMNS
    index = _parse_timestamp_series(
        df[ts_col],
        source_tz=source_tz,
        implied_utc=implied_utc,
        dukascopy=False,
    )
    body = df.drop(columns=[ts_col])
    body.index = index
    return validate_ohlcv(body, as_of=as_of)


def load_ohlcv(
    path: str | Path,
    *,
    source_format: SourceFormat = "auto",
    source_tz: str | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Carga datos OHLCV desde Parquet o CSV y devuelve un DataFrame UTC validado."""
    file_path = Path(path)
    suffixes = [s.lower() for s in file_path.suffixes]
    if not suffixes:
        raise ValueError(f"El archivo no tiene extensión reconocible: {file_path}")

    if suffixes[-1] in {".parquet", ".pq"}:
        return load_parquet(file_path, source_tz=source_tz, as_of=as_of)
    if suffixes[-1] == ".csv" or suffixes[-2:] == [".csv", ".gz"]:
        return load_csv(
            file_path,
            source_format=source_format,
            source_tz=source_tz,
            as_of=as_of,
        )
    raise ValueError(f"Extensión no soportada para carga OHLCV: {file_path.suffix}")


def save_parquet(
    df: pd.DataFrame,
    path: str | Path,
    *,
    as_of: pd.Timestamp | None = None,
) -> Path:
    """Valida el DataFrame OHLCV y lo persiste en Parquet con índice UTC."""
    validated = validate_ohlcv(df, as_of=as_of)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_parquet(out_path, index=True)
    return out_path
