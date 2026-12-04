"""Lectura de respuestas de la API de gráficos de Yahoo (`v8/finance/chart`) guardadas en
caché local con huella SHA-256 (ver `experiments/auditoria_etfs.py`).

Este módulo no descarga nada: solo lee y verifica la caché, para que el ensayo use
exactamente los bytes auditados. Velas indexadas por la apertura de la sesión en UTC.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DIR = Path("data_store/etf/raw")
MANIFEST = Path("data_store/etf/manifest.json")
EXCHANGE_TZ = "America/New_York"


def load_cached_payload(
    name: str, raw_dir: Path = RAW_DIR, manifest_path: Path = MANIFEST
) -> dict[str, Any]:
    """Carga `raw_dir/name.json` y comprueba su SHA-256 contra el manifiesto."""
    path = Path(raw_dir) / f"{name}.json"
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if name not in manifest:
        raise KeyError(f"{name} no figura en el manifiesto")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest[name]["sha256"]:
        raise ValueError(f"{name}: la huella SHA-256 no coincide con la auditada")
    return json.loads(data)


def parse_chart(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (velas, distribuciones por unidad en su fecha ex, alineadas a las velas).

    Las velas traen open/high/low/close ajustados solo por splits (convención de Yahoo)
    y `adjclose` solo como referencia de auditoría.
    """
    res = payload["chart"]["result"][0]
    index = pd.DatetimeIndex(pd.to_datetime(res["timestamp"], unit="s", utc=True))
    quote = res["indicators"]["quote"][0]
    bars = pd.DataFrame(
        {
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
            "adjclose": res["indicators"].get("adjclose", [{}])[0].get("adjclose"),
        },
        index=index,
    ).astype(float)
    if bars.index.has_duplicates or not bars.index.is_monotonic_increasing:
        raise ValueError("Marcas de tiempo duplicadas o desordenadas")
    sessions = bars.index.tz_convert(EXCHANGE_TZ).normalize()
    events = res.get("events", {}).get("dividends", {})
    by_session: dict[pd.Timestamp, float] = {}
    for event in events.values():
        day = pd.Timestamp(event["date"], unit="s", tz="UTC").tz_convert(EXCHANGE_TZ).normalize()
        by_session[day] = by_session.get(day, 0.0) + float(event["amount"])
    unknown = set(by_session) - set(sessions)
    if unknown:
        raise ValueError(f"Dividendos con fecha ex fuera de las sesiones: {sorted(unknown)[:3]}")
    dist = pd.Series(
        [by_session.get(s, 0.0) for s in sessions], index=bars.index, name="distribution"
    )
    return bars, dist
