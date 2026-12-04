"""Auditoría de las velas diarias (D1) de XAUUSD.sml en MT5 (OANDA Global Markets demo).

No es un ensayo: no evalúa ninguna estrategia. Comprueba la calidad y la alineación
de los datos diarios antes de diseñar el ensayo 5.

1. Historia disponible y velas por año.
2. Cada vela D1 debe corresponder a un día de trading del bróker (17:00-17:00 NY) de
   lunes a viernes, y abrir a la hora esperada según la época del servidor.
3. Coherencia con las velas de 1 hora agregadas por día del bróker (2013 en adelante),
   en precio BID (el campo de spread de MT5 no es fiable).
4. Huecos y marcadores.

Ejecutar desde la raíz:  .venv\\Scripts\\python experiments\\auditoria_d1.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from gold_quant_bot.features.sessions import broker_trading_day

warnings.simplefilter("ignore")
FULL = "data_store/XAU_USD_1d_auditoria_completa.parquet"
D1 = "data_store/XAU_USD_1d.parquet"
H1 = "data_store/XAU_USD_1h.parquet"


def bid(frame: pd.DataFrame) -> pd.DataFrame:
    half = frame["spread_close"] / 2.0
    return frame[["open", "high", "low", "close"]].sub(half, axis=0)


full = pd.read_parquet(FULL)
valid_full = full.dropna(subset=["close"])
print(
    f"1) Historia completa: {len(valid_full)} velas, "
    f"{valid_full.index.min()} -> {valid_full.index.max()}"
)
print("   Velas por año:", valid_full.groupby(valid_full.index.year).size().to_dict())

days = pd.DatetimeIndex(pd.to_datetime(broker_trading_day(valid_full.index)))
ny_open = valid_full.index.tz_convert("America/New_York")
table = pd.DataFrame(
    {
        "anio": valid_full.index.year,
        "dia_trading": days.day_name(),
        "apertura_ny": ny_open.strftime("%a %H:%M"),
    }
)
print("\n2) Día de trading por año (debe ser solo lunes-viernes):")
wk = table.groupby("anio")["dia_trading"].agg(lambda s: dict(s.value_counts()))
print(wk.to_string())
print("\n   Hora de apertura (NY) más frecuente por año:")
print(
    table.groupby("anio")["apertura_ny"].agg(lambda s: dict(s.value_counts().head(3))).to_string()
)

d1 = pd.read_parquet(D1)
h1 = pd.read_parquet(H1)
d1v = d1.dropna(subset=["close"])
h1v = h1.dropna(subset=["close"])
h1_bid = bid(h1v)
h1_bid["dia"] = pd.to_datetime(broker_trading_day(h1v.index))
agg = h1_bid.groupby("dia").agg(
    open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last")
)
d1_bid = bid(d1v)
d1_bid.index = pd.to_datetime(broker_trading_day(d1v.index))
common = d1_bid.index.intersection(agg.index)
diff = (d1_bid.loc[common] - agg.loc[common]).abs()
tol = 0.011  # un poco más que un tick de 0.001 con redondeos del punto medio
ok = diff <= tol
print(f"\n3) D1 frente a 1h agregado por día del bróker: {len(common)} días comunes")
print(
    f"   (días D1 sin 1h: {len(d1_bid.index.difference(agg.index))}; "
    f"días 1h sin D1: {len(agg.index.difference(d1_bid.index))})"
)
by_year = ok.groupby(common.year).mean().mul(100).round(1)
print("   % de días que coinciden (tolerancia 0.011 USD), por año:")
print(by_year.to_string())
print(
    "   Diferencia mediana / p99 del cierre (USD):",
    round(float(diff["close"].median()), 4),
    "/",
    round(float(diff["close"].quantile(0.99)), 3),
)

worst = diff["close"].sort_values(ascending=False).head(5)
print(
    "   Mayores diferencias de cierre:",
    [(str(d.date()), round(float(v), 3)) for d, v in worst.items()],
)

gaps = d1v.index.to_series().diff().dropna()
print("\n4) Huecos entre velas D1 (desde 2013):", gaps.value_counts().head(5).to_dict())
print("   Marcadores de hueco (filas vacías):", [str(t) for t in d1.index[d1["close"].isna()]])
r = np.log(d1v["close"]).diff()
print(
    "   Mayores movimientos diarios:",
    [
        (str(t.date()), round(float(v), 4))
        for t, v in r.abs().sort_values(ascending=False).head(5).items()
    ],
)
