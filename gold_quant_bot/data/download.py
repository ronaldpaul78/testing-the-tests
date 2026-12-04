"""Punto de entrada CLI para descarga histórica OANDA en `data_store/`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.data.fetcher import load_parquet
from gold_quant_bot.data.oanda_history import (
    DEFAULT_INSTRUMENTS,
    DownloadResult,
    OandaAPIError,
    OandaHistoryClient,
    parquet_path_for,
    validate_instrument,
)


def parse_utc_timestamp(value: str) -> pd.Timestamp:
    """Convierte una cadena ISO/fecha a `pd.Timestamp` en UTC.

    Si la cadena no trae zona horaria explícita, se interpreta en UTC.
    """
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Fecha/hora inválida: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"Fecha/hora inválida: {value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def parse_instruments(raw: str) -> list[str]:
    """Parsea una lista separada por comas de instrumentos OANDA."""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("Debes indicar al menos un instrumento en --instruments")
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        inst = validate_instrument(item)
        if inst not in seen:
            seen.add(inst)
            ordered.append(inst)
    return ordered


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI documentando explícitamente la convención UTC."""
    parser = argparse.ArgumentParser(
        prog="python -m gold_quant_bot.data.download",
        description=(
            "Descarga velas históricas cerradas desde OANDA (bid/ask + mid) y las guarda "
            "en Parquet en data_store/. Las fechas sin zona horaria se interpretan siempre "
            "como UTC y el rango es semiabierto [start, end)."
        ),
    )
    parser.add_argument(
        "--instruments",
        default=",".join(DEFAULT_INSTRUMENTS),
        help=(
            "Lista separada por comas de instrumentos OANDA (por defecto XAU_USD y los 6 "
            "pares del DXY sintético; admite también USB10Y_USD)."
        ),
    )
    parser.add_argument(
        "--granularity",
        choices=("15m", "1h"),
        default="15m",
        help="Temporalidad de las velas (15m -> M15, 1h -> H1).",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Inicio del rango (inclusive). Fechas sin zona horaria se interpretan como UTC.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help=(
            "Fin del rango (exclusivo, intervalo [start, end)). Fechas sin zona horaria "
            "se interpretan como UTC. Por defecto usa la hora UTC actual."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data_store"),
        help="Directorio de salida para archivos Parquet (por defecto: data_store).",
    )
    return parser


def _format_result(res: DownloadResult) -> str:
    if res.path is None:
        return (
            f"AVISO [{res.instrument} {res.granularity}]: no hay velas cerradas en el rango "
            "y no existe Parquet previo; no se creó archivo."
        )
    if res.new_rows == 0:
        return (
            f"OK [{res.instrument} {res.granularity}]: 0 velas nuevas "
            f"(sin reescritura, total={res.total_rows}) -> {res.path}"
        )
    return (
        f"OK [{res.instrument} {res.granularity}]: +{res.new_rows} velas nuevas "
        f"(total={res.total_rows}) -> {res.path}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    client: OandaHistoryClient | None = None,
) -> int:
    """Ejecuta la descarga histórica por CLI y devuelve código de salida POSIX."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        instruments = parse_instruments(args.instruments)
        start_ts = parse_utc_timestamp(args.start)
        end_ts = parse_utc_timestamp(args.end) if args.end is not None else None
        active_client = client
        if active_client is None:
            cfg = settings if settings is not None else Settings()
            active_client = OandaHistoryClient(cfg)
    except ValueError as exc:
        print(f"Error de parámetros: {exc}", file=sys.stderr)
        return 1

    had_error = False
    had_empty_without_prior = False
    for inst in instruments:
        prior_first: pd.Timestamp | None = None
        target = parquet_path_for(inst, args.granularity, data_dir=args.data_dir)
        if target.is_file():
            try:
                prior_first = pd.Timestamp(load_parquet(target).index[0])
            except (OSError, ValueError, TypeError):
                prior_first = None

        try:
            result = active_client.sync_to_parquet(
                inst,
                args.granularity,
                start_ts,
                end_ts,
                data_dir=args.data_dir,
            )
        except (ValueError, OandaAPIError) as exc:
            had_error = True
            print(f"Error descargando {inst}: {exc}", file=sys.stderr)
            continue

        if prior_first is not None and start_ts < prior_first and result.path is not None:
            new_first = pd.Timestamp(load_parquet(result.path).index[0])
            if new_first >= prior_first:
                print(
                    f"AVISO [{inst} {args.granularity}]: backfill no realizado; no hubo velas "
                    f"cerradas en [{start_ts.isoformat()}, {prior_first.isoformat()}).",
                    file=sys.stderr,
                )

        line = _format_result(result)
        if result.path is None:
            had_empty_without_prior = True
            print(line, file=sys.stderr)
        else:
            print(line)

    return 1 if (had_error or had_empty_without_prior) else 0


if __name__ == "__main__":
    raise SystemExit(main())
