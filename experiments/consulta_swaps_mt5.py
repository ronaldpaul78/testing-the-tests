"""Consulta de solo lectura de los costos de financiación (swaps) de XAUUSD.sml en MT5.

No envía órdenes. Convierte los swaps a tasa anual sobre el nocional para poder
compararlos y usarlos en `CostModel.swap_long_annual` / `swap_short_annual`.

Ejecutar desde la raíz con MetaTrader 5 abierto y la sesión demo iniciada:
    .venv\\Scripts\\python experiments\\consulta_swaps_mt5.py
"""

from __future__ import annotations

import MetaTrader5 as mt5

SYMBOL = "XAUUSD.sml"
MODES = {
    0: "DISABLED (sin swaps)",
    1: "POINTS (puntos por lote y noche)",
    2: "CURRENCY_SYMBOL (divisa base por lote y noche)",
    3: "CURRENCY_MARGIN (divisa de margen por lote y noche)",
    4: "CURRENCY_DEPOSIT (divisa de la cuenta por lote y noche)",
    5: "INTEREST_CURRENT (% anual sobre el precio actual)",
    6: "INTEREST_OPEN (% anual sobre el precio de apertura)",
    7: "REOPEN_CURRENT",
    8: "REOPEN_BID",
}
DAYS = ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"]

if not mt5.initialize():
    raise SystemExit(f"No se pudo conectar con MT5: {mt5.last_error()}")
try:
    account = mt5.account_info()
    assert account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO, "solo cuenta demo"
    mt5.symbol_select(SYMBOL, True)
    info = mt5.symbol_info(SYMBOL)
    tick = mt5.symbol_info_tick(SYMBOL)
    price = (tick.bid + tick.ask) / 2 if tick and tick.bid > 0 else info.bid
    print(f"servidor: {account.server} | divisa cuenta: {account.currency}")
    print(
        f"símbolo: {SYMBOL} | contrato: {info.trade_contract_size} oz/lote | "
        f"punto: {info.point} | dígitos: {info.digits}"
    )
    print(f"precio de referencia (medio): {price}")
    print(
        f"spread actual: {info.spread} puntos = {info.spread * info.point:.3f} USD "
        f"(spread flotante: {bool(info.spread_float)})"
    )
    print(f"modo de swap: {info.swap_mode} = {MODES.get(info.swap_mode, 'desconocido')}")
    print(f"swap largo: {info.swap_long} | swap corto: {info.swap_short}")
    triple = info.swap_rollover3days
    triple_txt = DAYS[triple] if 0 <= triple <= 6 else "NO DEFINIDO por el servidor"
    print(f"día de swap triple: {triple_txt} (valor bruto {triple})")
    print(f"comisión: no expuesta por symbol_info; tamaño mínimo {info.volume_min} lotes")

    notional = price * info.trade_contract_size  # USD por lote
    if info.swap_mode == 1:  # puntos por lote y noche
        per_night = {
            "largo": info.swap_long * info.point * info.trade_contract_size,
            "corto": info.swap_short * info.point * info.trade_contract_size,
        }
    elif info.swap_mode in (2, 3, 4):  # importe por lote y noche (USD en esta cuenta)
        per_night = {"largo": info.swap_long, "corto": info.swap_short}
    elif info.swap_mode in (5, 6):  # ya es % anual
        per_night = {
            "largo": info.swap_long / 100 * notional / 360,
            "corto": info.swap_short / 100 * notional / 360,
        }
    else:
        per_night = {}
    for side, usd in per_night.items():
        annual = usd * 360 / notional
        print(
            f"  {side}: {usd:+.2f} USD por lote y noche = {annual * 100:+.2f} % anual del nocional"
        )
finally:
    mt5.shutdown()
