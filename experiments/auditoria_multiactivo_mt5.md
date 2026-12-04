# Auditoría multi-activo D1 en MT5 (OANDA_Global-Demo-1)

Generada 2026-11-29 09:42 UTC con `experiments/auditoria_multiactivo_mt5.py`. Solo lectura; NO es un ensayo.
Historia evaluada en [2014-01-01, 2025-11-27 19:30:00+00:00) (antes del hold-out). Costos y tamaños: valores actuales de `symbol_info` (fin de semana: spread posiblemente ampliado).

## 1. Historia y alineación

| Clase | Símbolo | Inicio | Fin | Sesiones 2014→hold-out | Mín. sesiones/año | Velas sáb/dom | Huecos > 6 días | Apertura D1 (hora NY) | ¿Continua desde ≤2014-01? |
|---|---|---|---|---|---|---|---|---|---|
| Metales | XAUUSD.sml | 2006-03-18 | 2026-11-26 | 3055 | 238 | 0 | 2021-04-19→2021-05-19 (30 d) | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ⚠️ |
| Metales | XAGUSD | 2006-03-18 | 2026-11-26 | 3056 | 238 | 0 | 2021-04-19→2021-05-19 (30 d) | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ⚠️ |
| Índices | US500 | 2005-01-02 | 2026-11-26 | 3077 | 256 | 6 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Índices | US100 | 2014-09-14 | 2026-11-26 | 2639 | 0 | 7 | sin datos 2014-01-01→2014-09-14; 2019-12-30→2021-01-03 (370 d) | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ❌ |
| Índices | US30 | 2005-01-02 | 2026-11-26 | 3081 | 256 | 9 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Índices | US2000 | 2005-01-02 | 2026-11-26 | 3081 | 256 | 7 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Índices | DE40 | 2023-09-17 | 2026-11-26 | 560 | 0 | 0 | sin datos 2014-01-01→2023-09-17 | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Índices | EU50 | 2005-01-02 | 2026-11-26 | 3032 | 253 | 6 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Índices | UK100 | 2005-01-03 | 2026-11-26 | 3012 | 248 | 6 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Índices | FR40 | 2023-09-24 | 2026-11-26 | 557 | 0 | 0 | sin datos 2014-01-01→2023-09-24 | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Índices | JP225 | 2016-06-06 | 2026-11-26 | 2445 | 0 | 2 | sin datos 2014-01-01→2016-06-06 | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ❌ |
| Índices | AU200 | 2023-09-26 | 2026-11-26 | 557 | 0 | 0 | sin datos 2014-01-01→2023-09-26 | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Índices | HK50 | 2005-01-02 | 2026-11-26 | 2938 | 245 | 4 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Energía | USOIL.sml | 2005-01-02 | 2026-11-26 | 3074 | 256 | 4 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Energía | UKOIL.sml | 2005-01-03 | 2026-11-26 | 3071 | 257 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Energía | NATGAS | 2005-01-02 | 2026-11-26 | 3073 | 256 | 4 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | EURUSD.sml | 2000-01-02 | 2026-11-26 | 3089 | 259 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | GBPUSD.sml | 2000-01-02 | 2026-11-26 | 3089 | 259 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | AUDUSD.sml | 2000-01-02 | 2026-11-26 | 3089 | 259 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | NZDUSD | 2000-01-02 | 2026-11-26 | 3089 | 259 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | USDCAD | 2000-01-02 | 2026-11-26 | 3089 | 259 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | USDCHF | 2000-01-02 | 2026-11-26 | 3088 | 258 | 0 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Divisas | USDJPY.sml | 2001-12-31 | 2026-11-26 | 236 | 0 | 0 | sin datos 2014-01-01→2025-01-01 | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Otras materias primas (informativo) | COPPER | 2005-01-02 | 2026-11-26 | 3072 | 256 | 4 | ninguno | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ✅ |
| Otras materias primas (informativo) | CORN | 2021-04-19 | 2026-11-26 | 1123 | 0 | 0 | sin datos 2014-01-01→2021-04-19; 2021-04-20→2021-04-27 (7 d); 2021-08-12→2021-10-03 (52 d) | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Otras materias primas (informativo) | WHEAT | 2021-04-19 | 2026-11-26 | 1121 | 0 | 0 | sin datos 2014-01-01→2021-04-19; 2021-04-20→2021-04-27 (7 d); 2021-08-12→2021-10-03 (52 d) | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |
| Otras materias primas (informativo) | SOYBN | 2021-03-08 | 2026-11-26 | 1195 | 0 | 3 | sin datos 2014-01-01→2021-03-08 | antes 2021-04: inv 17:00 / ver 18:00; desde 2021-04: 17:00 | ❌ |
| Otras materias primas (informativo) | SUGAR | 2021-04-19 | 2026-11-26 | 1120 | 0 | 0 | sin datos 2014-01-01→2021-04-19; 2021-04-20→2021-04-27 (7 d); 2021-08-12→2021-10-03 (52 d) | antes 2021-04: inv — / ver —; desde 2021-04: 17:00 | ❌ |

## 2. Costos reales y tamaños (cuenta de 10 000 USD)

| Símbolo | Precio | Spread (bps) | Modo swap | Swap largo / corto (bruto) | Swap anual largo | Swap anual corto | Triple | Contrato | Lote mín. / paso | Nocional mín. (USD) | Mín. % capital | Paso (USD) | Operable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| XAUUSD.sml | 3652.2 | 1.0 | 5 (% anual (precio actual)) | -5.92 / 3.67 | -5.92 % | +3.67 % | no definido (7) | 100 USD | 0.001 / 0.001 | 365 | ⚠️ 3.7% | 365 | sí |
| XAGUSD | 43.67 | 6.2 | 5 (% anual (precio actual)) | -4.52 / 1.72 | -4.52 % | +1.72 % | no definido (7) | 5000 USD | 0.001 / 0.001 | 218 | ⚠️ 2.2% | 218 | sí |
| US500 | 7302.3 | 0.8 | 5 (% anual (precio actual)) | -6.9 / 1.9 | -6.90 % | +1.90 % | no definido (7) | 1 USD | 0.01 / 0.01 | 73 | ✅ 0.7% | 73 | sí |
| US100 | 26722 | 1.2 | 5 (% anual (precio actual)) | -6.9 / 1.9 | -6.90 % | +1.90 % | no definido (7) | 1 USD | 0.01 / 0.01 | 267 | ⚠️ 2.7% | 267 | sí |
| US30 | 50817 | 1.1 | 5 (% anual (precio actual)) | -6.9 / 1.9 | -6.90 % | +1.90 % | no definido (7) | 1 USD | 0.01 / 0.01 | 508 | ⚠️ 5.1% | 508 | sí |
| US2000 | 2744.9 | 2.7 | 5 (% anual (precio actual)) | -6.9 / 1.9 | -6.90 % | +1.90 % | no definido (7) | 1 USD | 0.01 / 0.01 | 27 | ✅ 0.3% | 27 | sí |
| DE40 | 25491 | 1.3 | 5 (% anual (precio actual)) | -4.42 / -0.58 | -4.42 % | -0.58 % | no definido (7) | 1 EUR | 0.01 / 0.01 | 279 | ⚠️ 2.8% | 279 | sí |
| EU50 | 6107.6 | 2.3 | 5 (% anual (precio actual)) | -4.42 / -0.58 | -4.42 % | -0.58 % | no definido (7) | 1 EUR | 0.01 / 0.01 | 67 | ✅ 0.7% | 67 | sí |
| UK100 | 10713 | 2.1 | 5 (% anual (precio actual)) | -6.47 / 1.47 | -6.47 % | +1.47 % | no definido (7) | 1 GBP | 0.01 / 0.01 | 140 | ✅ 1.4% | 140 | sí |
| FR40 | 8177.1 | 2.1 | 5 (% anual (precio actual)) | -4.42 / -0.58 | -4.42 % | -0.58 % | no definido (7) | 1 EUR | 0.01 / 0.01 | 89 | ✅ 0.9% | 89 | sí |
| JP225 | 58878 | 3.6 | 5 (% anual (precio actual)) | -2.98 / -2.02 | -2.98 % | -2.02 % | no definido (7) | 1 JPY | 0.01 / 0.01 | 4 | ✅ 0.0% | 4 | sí |
| AU200 | 8858.9 | 4.7 | 5 (% anual (precio actual)) | -6.1 / 1.1 | -6.10 % | +1.10 % | no definido (7) | 1 AUD | 0.01 / 0.01 | 59 | ✅ 0.6% | 59 | sí |
| HK50 | 22789 | 2.5 | 5 (% anual (precio actual)) | -5.06 / 0.06 | -5.06 % | +0.06 % | no definido (7) | 1 HKD | 0.01 / 0.01 | 29 | ✅ 0.3% | 29 | sí |
| USOIL.sml | 84.401 | 5.9 | 5 (% anual (precio actual)) | 10.9 / -15.9 | +10.90 % | -15.90 % | vie | 1000 USD | 0.1 / 0.1 | 8,440 | ❌ 84.4% | 8,440 | sí |
| UKOIL.sml | 94.083 | 5.4 | 5 (% anual (precio actual)) | 7.8 / -12.8 | +7.80 % | -12.80 % | vie | 1000 USD | 0.1 / 0.1 | 9,408 | ❌ 94.1% | 9,408 | sí |
| NATGAS | 3.1215 | 28.8 | 5 (% anual (precio actual)) | -39.5 / 34.5 | -39.50 % | +34.50 % | vie | 10000 USD | 0.01 / 0.01 | 312 | ⚠️ 3.1% | 312 | sí |
| EURUSD.sml | 1.0935 | 1.2 | 5 (% anual (precio actual)) | -3.51 / 1.49 | -3.51 % | +1.49 % | no definido (7) | 100000 USD | 0.01 / 0.01 | 1,093 | ❌ 10.9% | 1,093 | sí |
| GBPUSD.sml | 1.3098 | 7.8 | 5 (% anual (precio actual)) | -1.51 / -0.54 | -1.51 % | -0.54 % | no definido (7) | 100000 USD | 0.01 / 0.01 | 1,310 | ❌ 13.1% | 1,310 | sí |
| AUDUSD.sml | 0.66481 | 16.2 | 5 (% anual (precio actual)) | -1.78 / -0.27 | -1.78 % | -0.27 % | no definido (7) | 100000 USD | 0.01 / 0.01 | 665 | ⚠️ 6.6% | 665 | sí |
| NZDUSD | 0.54663 | 7.9 | 5 (% anual (precio actual)) | -2.42 / 0.27 | -2.42 % | +0.27 % | no definido (7) | 100000 USD | 0.01 / 0.01 | 547 | ⚠️ 5.5% | 547 | sí |
| USDCAD | 1.4247 | 10.5 | 5 (% anual (precio actual)) | 0.66 / -2.73 | +0.66 % | -2.73 % | no definido (7) | 100000 CAD | 0.01 / 0.01 | 1,000 | ⚠️ 10.0% | 1,000 | sí |
| USDCHF | 0.83628 | 4.8 | 5 (% anual (precio actual)) | 3.6 / -5.67 | +3.60 % | -5.67 % | no definido (7) | 100000 CHF | 0.01 / 0.01 | 1,000 | ⚠️ 10.0% | 1,000 | sí |
| USDJPY.sml | 159.58 | 1.1 | 5 (% anual (precio actual)) | 3.19 / -5.2 | +3.19 % | -5.20 % | no definido (7) | 100000 JPY | 0.01 / 0.01 | 1,000 | ⚠️ 10.0% | 1,000 | sí |
| COPPER | 5.4951 | 4.5 | 5 (% anual (precio actual)) | -8.3 / 3.3 | -8.30 % | +3.30 % | vie | 25000 USD | 0.01 / 0.01 | 1,374 | ❌ 13.7% | 1,374 | sí |
| CORN | 4.437 | 40.6 | 5 (% anual (precio actual)) | -9.5 / 4.5 | -9.50 % | +4.50 % | vie | 5000 USD | 0.01 / 0.01 | 222 | ⚠️ 2.2% | 222 | sí |
| WHEAT | 5.744 | 31.3 | 5 (% anual (precio actual)) | -19.0 / 14.0 | -19.00 % | +14.00 % | vie | 5000 USD | 0.01 / 0.01 | 287 | ⚠️ 2.9% | 287 | sí |
| SOYBN | 12.555 | 26.3 | 5 (% anual (precio actual)) | -12.6 / 7.6 | -12.60 % | +7.60 % | vie | 600 USD | 0.01 / 0.01 | 75 | ✅ 0.8% | 75 | sí |
| SUGAR | 0.1824 | 26.9 | 5 (% anual (precio actual)) | -11.5 / 6.5 | -11.50 % | +6.50 % | vie | 40000 USD | 0.01 / 0.01 | 73 | ✅ 0.7% | 73 | sí |
