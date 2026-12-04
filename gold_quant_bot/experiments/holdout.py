"""Hold-out final sellado (SPEC §6.1).

La primera vez que se ejecuta, `seal_holdout` fija la fecha de inicio del hold-out
(los últimos `months` meses de los datos disponibles) y la guarda en un archivo de
sello. A partir de entonces esa fecha NO se mueve aunque lleguen datos nuevos:
todo lo que esté en o después de ella queda fuera de la investigación.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_SEAL_PATH = Path("experiments/holdout/SEAL.json")


@dataclass(frozen=True)
class HoldoutSeal:
    holdout_start: pd.Timestamp
    sealed_at: pd.Timestamp
    months: int


def seal_holdout(
    index: pd.DatetimeIndex,
    *,
    months: int = 12,
    seal_path: Path = DEFAULT_SEAL_PATH,
    now: pd.Timestamp | None = None,
) -> HoldoutSeal:
    """Devuelve el sello existente o crea uno nuevo a partir de `index`."""
    path = Path(seal_path)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return HoldoutSeal(
                holdout_start=pd.Timestamp(raw["holdout_start"]).tz_convert("UTC"),
                sealed_at=pd.Timestamp(raw["sealed_at"]).tz_convert("UTC"),
                months=int(raw["months"]),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Un sello ilegible no se regenera: eso permitiría mover el hold-out.
            raise RuntimeError(f"Sello del hold-out ilegible en {path}: {exc}") from exc

    if months < 1:
        raise ValueError("months debe ser >= 1")
    if len(index) == 0 or index.tz is None:
        raise ValueError("Se necesita un índice UTC no vacío para sellar el hold-out")
    start = (index.max() - pd.DateOffset(months=months)).tz_convert("UTC")
    if start <= index.min():
        raise ValueError("No hay datos suficientes para reservar el hold-out")
    seal = HoldoutSeal(
        holdout_start=pd.Timestamp(start),
        sealed_at=(now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC"),
        months=months,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".seal.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(
            json.dumps(
                {
                    "holdout_start": seal.holdout_start.isoformat(),
                    "sealed_at": seal.sealed_at.isoformat(),
                    "months": months,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return seal


def research_slice(
    data: pd.DataFrame, seal: HoldoutSeal, *, bar: pd.Timedelta | str | None = None
) -> pd.DataFrame:
    """Datos permitidos para investigar: estrictamente anteriores al hold-out.

    Sin `bar` (comportamiento con el que se registraron los ensayos 1–5) se filtra por la
    hora de APERTURA de cada vela: una vela que abre antes del sello pero cierra después
    contiene precios del hold-out (en 1h, la vela de las 19:00 del 2025-11-27 incluye
    30 minutos posteriores al sello de las 19:30). Con `bar`, modo estricto para fases
    nuevas: solo se admiten velas que CIERRAN a más tardar en el sello.
    """
    if bar is None:
        return data.loc[data.index < seal.holdout_start]
    width = pd.Timedelta(bar)
    if width <= pd.Timedelta(0):
        raise ValueError("bar debe ser una duración positiva")
    return data.loc[data.index + width <= seal.holdout_start]


def assert_outside_holdout(index: pd.DatetimeIndex, seal: HoldoutSeal) -> None:
    """Error si algún dato entra en el hold-out sellado."""
    if len(index) > 0 and index.max() >= seal.holdout_start:
        raise ValueError(
            f"Los datos llegan a {index.max()} y el hold-out empieza en "
            f"{seal.holdout_start}: usa research_slice()"
        )
