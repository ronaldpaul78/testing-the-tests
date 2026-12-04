"""Auditoría de solo lectura de candidatos D1 para un momentum de series temporales
multi-activo en MT5 (OANDA Global Markets, cuenta demo). NO es un ensayo.

- No envía órdenes. Se niega a usar una cuenta que no sea demo.
- Toda estadística de historia (sesiones, huecos, alineación) se calcula estrictamente
  antes del hold-out sellado. No se calcula ningún retorno.
- Costos y tamaños son los ACTUALES de `symbol_info` (con el mercado cerrado en fin de
  semana el spread puede estar ampliado).

Ejecutar desde la raíz con MT5 abierto:
    .venv\\Scripts\\python experiments\\auditoria_multiactivo_mt5.py
Escribe `experiments/auditoria_multiactivo_mt5.md`.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from gold_quant_bot.data.mt5_history import SERVER_RULE_SWITCH, rates_to_ohlc
from gold_quant_bot.experiments.holdout import seal_holdout
from gold_quant_bot.features.sessions import broker_trading_day

CANDIDATES: dict[str, list[str]] = {
    "Metales": ["XAUUSD.sml", "XAGUSD"],
    "Índices": [
        "US500",
        "US100",
        "US30",
        "US2000",
        "DE40",
        "EU50",
        "UK100",
        "FR40",
        "JP225",
        "AU200",
        "HK50",
    ],
    "Energía": ["USOIL.sml", "UKOIL.sml", "NATGAS"],
    "Divisas": [
        "EURUSD.sml",
        "GBPUSD.sml",
        "AUDUSD.sml",
        "NZDUSD",
        "USDCAD",
        "USDCHF",
        "USDJPY.sml",
    ],
    "Otras materias primas (informativo)": ["COPPER", "CORN", "WHEAT", "SOYBN", "SUGAR"],
}
WINDOW_START = pd.Timestamp("2014-01-01", tz="UTC")
EQUITY_USD = 10_000.0
MODES = {
    0: "desactivado",
    1: "puntos",
    2: "divisa base",
    3: "divisa de margen",
    4: "divisa de la cuenta",
    5: "% anual (precio actual)",
    6: "% anual (precio apertura)",
}
DAYS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"]


def mid(info: object) -> float:
    tick = mt5.symbol_info_tick(info.name)
    if tick is not None and tick.bid > 0 and tick.ask > 0:
        return (tick.bid + tick.ask) / 2
    return float(info.bid or info.last or 0.0)


def usd_per_unit(currency: str) -> float:
    if currency == "USD":
        return 1.0
    for name, invert in ((f"{currency}USD", False), (f"USD{currency}", True)):
        for suffix in ("", ".sml"):
            info = mt5.symbol_info(name + suffix)
            if info is not None:
                mt5.symbol_select(name + suffix, True)
                price = mid(info)
                if price > 0:
                    return 1 / price if invert else price
    return float("nan")


def download_d1(name: str) -> np.ndarray | None:
    best = None
    for _ in range(4):  # MT5 sincroniza la historia de forma diferida
        rates = mt5.copy_rates_range(
            name, mt5.TIMEFRAME_D1, datetime(2000, 1, 1, tzinfo=UTC), datetime.now(UTC)
        )
        if rates is not None and (best is None or len(rates) > len(best)):
            best = rates
        elif rates is not None and best is not None and len(rates) == len(best):
            break
        time.sleep(1.5)
    return best


def history_stats(frame: pd.DataFrame, holdout_start: pd.Timestamp) -> dict[str, object]:
    valid = frame.dropna(subset=["close"])
    window = valid.loc[(valid.index >= WINDOW_START) & (valid.index < holdout_start)]
    days = pd.DatetimeIndex(pd.to_datetime(broker_trading_day(window.index)))
    weekend = int((days.dayofweek >= 5).sum())
    gaps = window.index.to_series().diff().dropna()
    long_gaps = gaps[gaps > pd.Timedelta(days=6)]
    holes = [f"{(t - g).date()}→{t.date()} ({g.days} d)" for t, g in long_gaps.items()]
    per_year = window.groupby(window.index.year).size()
    ny = window.index.tz_convert("America/New_York")
    new_era = window.index >= SERVER_RULE_SWITCH.tz_localize("UTC")
    dst = np.array([bool(t.dst()) for t in ny])

    def mode_hour(mask: np.ndarray) -> str:
        if not mask.any():
            return "—"
        return pd.Series(ny[mask].strftime("%H:%M")).value_counts().index[0]

    alignment = (
        f"antes 2021-04: inv {mode_hour(~new_era & ~dst)} / ver {mode_hour(~new_era & dst)}; "
        f"desde 2021-04: {mode_hour(new_era)}"
    )
    first_valid = valid.index.min()
    # Años completos de la ventana (2014-2024): un año sin datos cuenta como 0 sesiones.
    full_years = per_year.reindex(range(2014, 2025), fill_value=0)
    if len(window) and window.index.min() > pd.Timestamp("2014-01-10", tz="UTC"):
        holes.insert(0, f"sin datos 2014-01-01→{window.index.min().date()}")
    continuous = (
        len(window) > 0
        and window.index.min() <= pd.Timestamp("2014-01-10", tz="UTC")
        and window.index.max() >= pd.Timestamp("2025-11-20", tz="UTC")
        and int(full_years.min()) >= 200
    )
    return {
        "inicio": first_valid.date().isoformat(),
        "fin": valid.index.max().date().isoformat(),
        "sesiones_ventana": len(window),
        "min_sesiones_anio": int(full_years.min()),
        "velas_fin_de_semana": weekend,
        "huecos": "; ".join(holes) if holes else "ninguno",
        "alineacion": alignment,
        "desde_2014": continuous,
        "n_huecos": len(holes),
    }


def cost_stats(info: object) -> dict[str, object]:
    price = mid(info)
    is_fx = "\\Forex\\" in info.path
    usd_notional = (
        info.trade_contract_size * usd_per_unit(info.currency_base)
        if is_fx
        else info.trade_contract_size * price * usd_per_unit(info.currency_profit)
    )
    point_value_usd = (
        info.trade_tick_value * info.point / info.trade_tick_size
        if info.trade_tick_size > 0
        else float("nan")
    )

    def annual(swap: float) -> float:
        mode = info.swap_mode
        if mode == 0:
            return 0.0
        if mode in (5, 6):
            return swap / 100
        if mode == 1:
            per_night = swap * point_value_usd
        elif mode == 2:
            per_night = swap * usd_per_unit(info.currency_base)
        elif mode == 3:
            per_night = swap * usd_per_unit(info.currency_margin)
        elif mode == 4:
            per_night = swap
        else:
            return float("nan")
        return per_night * 360 / usd_notional

    triple = info.swap_rollover3days
    return {
        "precio": price,
        "spread_bps": info.spread * info.point / price * 1e4 if price > 0 else float("nan"),
        "swap_largo": info.swap_long,
        "swap_corto": info.swap_short,
        "modo_swap": f"{info.swap_mode} ({MODES.get(info.swap_mode, '?')})",
        "triple": DAYS[triple] if 0 <= triple <= 6 else f"no definido ({triple})",
        "swap_largo_anual": annual(info.swap_long),
        "swap_corto_anual": annual(info.swap_short),
        "contrato": info.trade_contract_size,
        "vol_min": info.volume_min,
        "vol_paso": info.volume_step,
        "divisa": info.currency_profit,
        "nocional_lote_usd": usd_notional,
        "nocional_min_usd": usd_notional * info.volume_min,
        "nocional_paso_usd": usd_notional * info.volume_step,
        "operable": info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL,
    }


def main() -> None:
    if not mt5.initialize():
        raise SystemExit(f"No se pudo conectar con MT5: {mt5.last_error()}")
    try:
        if mt5.account_info().trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise SystemExit("Solo con cuenta demo")
        holdout_start = seal_holdout(pd.DatetimeIndex([], tz="UTC")).holdout_start
        now = pd.Timestamp.now(tz="UTC")
        rows = []
        for group, names in CANDIDATES.items():
            for name in names:
                info = mt5.symbol_info(name)
                if info is None:
                    rows.append({"clase": group, "simbolo": name, "error": "no existe"})
                    continue
                mt5.symbol_select(name, True)
                row: dict[str, object] = {"clase": group, "simbolo": name}
                try:
                    rates = download_d1(name)
                    frame = rates_to_ohlc(rates, point=info.point, bar="1d", now=now)
                    row.update(history_stats(frame, holdout_start))
                except Exception as exc:  # se informa en la tabla
                    row["error"] = f"historia: {exc}"
                row.update(cost_stats(mt5.symbol_info(name)))
                rows.append(row)
                print(f"{name}: ok", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv("experiments/auditoria_multiactivo_mt5.csv", index=False)
        write_markdown(table, holdout_start)
    finally:
        mt5.shutdown()


def write_markdown(t: pd.DataFrame, holdout_start: pd.Timestamp) -> None:
    def pct(x: object) -> str:
        return "—" if pd.isna(x) else f"{float(x) * 100:+.2f} %"

    def usd(x: object) -> str:
        return "—" if pd.isna(x) else f"{float(x):,.0f}"

    lines = [
        "# Auditoría multi-activo D1 en MT5 (OANDA_Global-Demo-1)",
        "",
        f"Generada {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC con "
        "`experiments/auditoria_multiactivo_mt5.py`. Solo lectura; NO es un ensayo.",
        f"Historia evaluada en [2014-01-01, {holdout_start}) (antes del hold-out). "
        "Costos y tamaños: valores actuales de `symbol_info` "
        "(fin de semana: spread posiblemente ampliado).",
        "",
        "## 1. Historia y alineación",
        "",
        "| Clase | Símbolo | Inicio | Fin | Sesiones 2014→hold-out | Mín. sesiones/año | "
        "Velas sáb/dom | Huecos > 6 días | Apertura D1 (hora NY) | ¿Continua desde ≤2014-01? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        if isinstance(r.get("error"), str):
            lines.append(
                f"| {r['clase']} | {r['simbolo']} | — | — | — | — | — | — | — | ❌ {r['error']} |"
            )
            continue
        ok = "✅" if r["desde_2014"] and r["n_huecos"] == 0 else ("⚠️" if r["desde_2014"] else "❌")
        lines.append(
            f"| {r['clase']} | {r['simbolo']} | {r['inicio']} | {r['fin']} | "
            f"{r['sesiones_ventana']} | "
            f"{r['min_sesiones_anio']} | {r['velas_fin_de_semana']} | {r['huecos']} | "
            f"{r['alineacion']} | {ok} |"
        )
    lines += [
        "",
        "## 2. Costos reales y tamaños (cuenta de 10 000 USD)",
        "",
        "| Símbolo | Precio | Spread (bps) | Modo swap | Swap largo / corto (bruto) | "
        "Swap anual largo | Swap anual corto | Triple | Contrato | Lote mín. / paso | "
        "Nocional mín. (USD) | Mín. % capital | Paso (USD) | Operable |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in t.iterrows():
        if pd.isna(r.get("precio")):
            continue
        share = r["nocional_min_usd"] / EQUITY_USD
        flag = "✅" if share <= 0.02 else ("⚠️" if share <= 0.10 else "❌")
        lines.append(
            f"| {r['simbolo']} | {r['precio']:.5g} | {r['spread_bps']:.1f} | {r['modo_swap']} | "
            f"{r['swap_largo']} / {r['swap_corto']} | {pct(r['swap_largo_anual'])} | "
            f"{pct(r['swap_corto_anual'])} | {r['triple']} | {r['contrato']:g} {r['divisa']} | "
            f"{r['vol_min']:g} / {r['vol_paso']:g} | {usd(r['nocional_min_usd'])} | "
            f"{flag} {share:.1%} | {usd(r['nocional_paso_usd'])} | "
            f"{'sí' if r['operable'] else 'NO'} |"
        )
    with open("experiments/auditoria_multiactivo_mt5.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
