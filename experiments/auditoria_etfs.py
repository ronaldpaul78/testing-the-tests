"""Auditoría de datos D1 de ETFs de EE. UU. para el ensayo 5 (NO es un ensayo).

Fuentes (sin clave):
- Principal: API de gráficos de Yahoo (`v8/finance/chart`): OHLC ajustado solo por
  splits, `adjclose` (ajuste total) y eventos de dividendos y splits por separado.
- Verificación cruzada parcial: API de históricos de Nasdaq (solo ~10 años, sin
  dividendos): cierre 2016-11 → 2025-11.

Reproducibilidad: las respuestas crudas se guardan en `data_store/etf/raw/` con su
SHA-256 en `data_store/etf/manifest.json`; si existen, se reutilizan (usar --refresh para
volver a descargar). Toda descarga termina ANTES del hold-out sellado (sesión del
2025-11-26 incluida; el 27 fue festivo en EE. UU.).

Retorno total sin fuga (método propuesto): r_t = (C_t + D_t) / C_{t-1} − 1, con C el
cierre ajustado solo por splits y D_t el dividendo cuya fecha ex es t (anunciado antes).
Se construye hacia delante, así que truncar los datos no cambia el pasado.

Ejecutar desde la raíz:  .venv\\Scripts\\python experiments\\auditoria_etfs.py [--refresh]
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TICKERS = ["GLD", "SPY", "EFA", "TLT", "IEF", "DBC", "FXE", "UUP"]
START = datetime(2000, 1, 1, tzinfo=UTC)
END = datetime(2025, 11, 27, tzinfo=UTC)  # exclusivo: última sesión = 2025-11-26
RAW = Path("data_store/etf/raw")
MANIFEST = Path("data_store/etf/manifest.json")
UA = {"User-Agent": "Mozilla/5.0 (research script)", "Accept": "application/json"}
EQUITY = 10_000.0


def fetch(name: str, url: str, refresh: bool) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.json"
    manifest = json.loads(MANIFEST.read_text("utf-8")) if MANIFEST.exists() else {}
    if path.exists() and not refresh:
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest[name]["sha256"], (
            f"{name}: SHA-256 distinto"
        )
        return json.loads(data)
    resp = requests.get(url, headers=UA, timeout=60)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    manifest[name] = {
        "url": url,
        "descargado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(resp.content).hexdigest(),
        "bytes": len(resp.content),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    return resp.json()


def yahoo(ticker: str, refresh: bool) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={int(START.timestamp())}&period2={int(END.timestamp())}"
        "&interval=1d&events=div%2Csplit"
    )
    res = fetch(f"yahoo_{ticker}", url, refresh)["chart"]["result"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True)  # apertura 09:30 NY
    q = res["indicators"]["quote"][0]
    frame = pd.DataFrame(
        {
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "volume": q["volume"],
            "adjclose": res["indicators"]["adjclose"][0]["adjclose"],
        },
        index=idx,
    ).astype(float)
    frame["session"] = frame.index.tz_convert("America/New_York").normalize().tz_localize(None)
    ev = res.get("events", {})
    divs = pd.Series(
        {
            pd.Timestamp(v["date"], unit="s", tz="UTC"): v["amount"]
            for v in ev.get("dividends", {}).values()
        },
        dtype=float,
    ).sort_index()
    splits = pd.Series(
        {
            pd.Timestamp(v["date"], unit="s", tz="UTC"): v["numerator"] / v["denominator"]
            for v in ev.get("splits", {}).values()
        },
        dtype=float,
    ).sort_index()
    utc_empty = pd.DatetimeIndex([], tz="UTC")
    divs = divs if len(divs) else pd.Series([], index=utc_empty, dtype=float)
    splits = splits if len(splits) else pd.Series([], index=utc_empty, dtype=float)
    return frame, divs, splits


def nasdaq(ticker: str, refresh: bool) -> pd.Series:
    url = (
        f"https://api.nasdaq.com/api/quote/{ticker}/historical?assetclass=etf"
        "&fromdate=2016-01-01&todate=2025-11-26&limit=9999"
    )
    rows = fetch(f"nasdaq_{ticker}", url, refresh)["data"]["tradesTable"]["rows"] or []
    s = pd.Series(
        {pd.Timestamp(r["date"]): float(r["close"].replace("$", "").replace(",", "")) for r in rows}
    )
    return s.sort_index()


def total_return(frame: pd.DataFrame, divs: pd.Series) -> pd.Series:
    """Índice de retorno total hacia delante (dividendo sumado en su fecha ex)."""
    by_session = pd.Series(
        divs.to_numpy(),
        index=divs.index.tz_convert("America/New_York").normalize().tz_localize(None),
    )
    d = frame["session"].map(by_session.groupby(level=0).sum()).fillna(0.0).to_numpy()
    c = frame["close"].to_numpy()
    r = np.full(len(c), np.nan)
    r[1:] = (c[1:] + d[1:]) / c[:-1] - 1.0
    tr = np.cumprod(np.where(np.isnan(r), 0.0, r) + 1.0)
    return pd.Series(tr, index=frame.index, name="tr")


def signal_252(tr: pd.Series) -> pd.Series:
    return np.log(tr / tr.shift(252)).rename("mom_252")


def main(refresh: bool) -> None:
    rows, monthly, last_prices = [], {}, {}
    for t in TICKERS:
        frame, divs, splits = yahoo(t, refresh)
        window = frame.loc[frame.index < pd.Timestamp(END)]
        w14 = window.loc[window.index >= pd.Timestamp("2014-01-01", tz="UTC")]
        per_year = w14.groupby(w14.index.year).size().reindex(range(2014, 2026), fill_value=0)
        gaps = window.index.to_series().diff()
        g14 = gaps.loc[gaps.index >= pd.Timestamp("2014-01-01", tz="UTC")]
        long_gaps = g14[g14 > pd.Timedelta(days=4)]
        nan_rows = int(w14[["open", "high", "low", "close"]].isna().any(axis=1).sum())
        bad = int(
            (
                (w14["high"] < w14[["open", "close"]].max(axis=1) - 1e-6)
                | (w14["low"] > w14[["open", "close"]].min(axis=1) + 1e-6)
            ).sum()
        )
        tr = total_return(window, divs)
        ret_tr = tr.pct_change()
        ret_adj = window["adjclose"].pct_change()
        diff = (ret_tr - ret_adj).loc[w14.index].abs().dropna()
        big = ret_tr.loc[w14.index].abs()
        # Prueba de truncamiento de la señal de 252 sesiones sobre el retorno total.
        full_sig = signal_252(tr)
        trunc_ok = all(
            signal_252(total_return(window.iloc[:k], divs)).equals(full_sig.iloc[:k])
            for k in (300, 1500, len(window) - 1)
        )
        # Cruce con Nasdaq (cierre sin ajustar; Yahoo ajusta por splits).
        nq = nasdaq(t, refresh)
        y_close = window.set_index("session")["close"]
        common = y_close.index.intersection(nq.index)
        split_after = (
            splits[
                splits.index.tz_convert("America/New_York").tz_localize(None).normalize()
                > common.min()
            ]
            if len(common)
            else splits
        )
        cross = (y_close.loc[common] - nq.loc[common]).abs()
        divs14 = divs.loc[divs.index >= pd.Timestamp("2014-01-01", tz="UTC")]
        rows.append(
            {
                "etf": t,
                "inicio": window.index.min().date().isoformat(),
                "fin": window.index.max().date().isoformat(),
                "sesiones_2014": len(w14),
                "min_sesiones_anio": int(per_year.loc[2014:2024].min()),
                "huecos_>4d": "; ".join(
                    f"{(i - g).date()}→{i.date()}" for i, g in long_gaps.items()
                )
                or "ninguno",
                "filas_nan": nan_rows,
                "velas_incoherentes": bad,
                "splits": "; ".join(f"{d.date()} x{r:g}" for d, r in splits.items()) or "ninguno",
                "dividendos_2014": len(divs14),
                "div_por_anio": round(len(divs14) / 11.9, 1),
                "max_mov_diario": f"{big.max():.1%} ({big.idxmax().date()})",
                "dif_ret_tr_vs_adj_mediana_bps": round(float(diff.median()) * 1e4, 3),
                "dif_ret_tr_vs_adj_max_bps": round(float(diff.max()) * 1e4, 2),
                "truncamiento_exacto": trunc_ok,
                "nasdaq_dias": len(common),
                "nasdaq_coinciden_pct": round(float((cross <= 0.011).mean() * 100), 2)
                if len(common)
                else None,
                "nasdaq_max_dif": round(float(cross.max()), 4) if len(common) else None,
                "split_en_cruce": len(split_after) > 0,
            }
        )
        last_prices[t] = float(window["close"].dropna().iloc[-1])
        monthly[t] = tr.loc[w14.index].resample("ME").last().pct_change()
        print(f"{t}: ok", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv("experiments/auditoria_etfs.csv", index=False)
    corr = pd.DataFrame(monthly).dropna().corr().round(2)
    gran = []
    for n in (6, 7):
        per_asset = EQUITY / n
        for t, p in last_prices.items():
            gran.append(
                {
                    "N": n,
                    "etf": t,
                    "precio": round(p, 2),
                    "max_por_activo": round(per_asset),
                    "acciones_max": round(per_asset / p, 2),
                    "error_redondeo_pct_max": round(min(p, per_asset) / per_asset * 100 / 2, 1),
                }
            )
    pd.DataFrame(gran).to_csv("experiments/auditoria_etfs_granularidad.csv", index=False)
    corr.to_csv("experiments/auditoria_etfs_correlaciones.csv")
    print(table.to_string(index=False))
    print("\nCorrelaciones de retornos mensuales (retorno total, 2014-01 → 2025-11):")
    print(corr.to_string())
    print("\nGranularidad (N=7):")
    print(pd.DataFrame([g for g in gran if g["N"] == 7]).to_string(index=False))


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
