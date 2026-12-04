# Preparación del ensayo 5 — momentum de series temporales en velas diarias (XAU/USD)

> Fase de auditoría y preparación. **No es un ensayo**: no se ha evaluado ninguna estrategia y `experiments/log.csv` sigue con 4 ensayos. Fecha: 2026-11-29.

## 0. Plan aprobado (decisión del usuario)
- Dirección: **(a) momentum de series temporales en D1, solo XAU/USD**, con retención de semanas a meses. Se descarta definitivamente la operativa intradía.
- Objetivo: determinar con evidencia reproducible si existe una ventaja económica neta de **todos** los costos (spread, slippage y swaps). No forzar rentabilidad.
- **Infraestructura congelada:** no se implementan `broker_mt5.py`, `live_runner.py`, `monitoring/*` ni `retrain.py` hasta que un experimento cumpla todos los criterios.
- **Especificación única y canónica**, definida a priori y sin rejilla de parámetros. La sensibilidad de ±20 % solo mide estabilidad después, nunca sirve para seleccionar.
- **Líneas base:** Buy & Hold y Buy & Hold con la misma exposición media, ambas con los mismos costos y swaps.
- **Criterios de aceptación (todos a la vez, netos):**
  - DSR > 0.95 con 5 ensayos;
  - Sharpe mayor que el de las dos líneas base;
  - MaxDD al menos un 25 % menor que el de Buy & Hold;
  - Calmar ≥ 1.25 × el de Buy & Hold;
  - CAGR ≥ 50 % del de Buy & Hold, y siempre > 0;
  - retorno positivo en ≥ 60 % de los años fuera de muestra;
  - caída del Sharpe < 25 % en la sensibilidad de ±20 %.
- **Regla de parada:** si el ensayo 5 falla, se cierra definitivamente la línea basada solo en precio. Lo macro requeriría una fase nueva e independiente (hipótesis económica previa y datos *point-in-time*). Pausar es un resultado válido.

## 1. Reproducibilidad de los ensayos 1–4 ✅
- `ExperimentConfig.use_data_spread` (por defecto `False`, es decir, costos conservadores, igual que en los ensayos 1–4) y `ExperimentConfig.from_json`. Los campos nuevos toman valores por defecto que reproducen el comportamiento de cuando se registró cada ensayo.
- CLI: `--reproduce N` (compara con el log y **no escribe**), `--config-json`, `--bar` y `--use-data-spread`.
- **Resultado:** los 4 ensayos se reproducen **exactamente**: 9 de 9 métricas iguales con tolerancia 1e-9 (`n_events`, `n_trades`, `sharpe_per_period`, `profit_factor`, `max_drawdown`, `psr`, `dsr`, `baseline_sharpe_annualized`, `baseline_n_trades`). El log no se modificó.
```
.venv\Scripts\python -m gold_quant_bot.experiments.run --xau data_store\XAU_USD_15m.parquet --reproduce 1   (también 2 y 3)
.venv\Scripts\python -m gold_quant_bot.experiments.run --xau data_store\XAU_USD_1h.parquet --reproduce 4
```

## 2. Auditoría de las velas D1 ✅ (`experiments/auditoria_d1.py`)
Descarga: `python -m gold_quant_bot.data.mt5_history --symbol XAUUSD.sml --bar 1d [--start AAAA-MM-DD] --out ...`.

| Aspecto | Resultado |
|---|---|
| Historia en el servidor | 5 667 velas, **2006-03 → 2026-11-26** (vela del viernes 27) |
| 2006–2012 | **No limpio:** velas de sábado y domingo cada año (p. ej. 2011: 43 sábados y 48 domingos), 280–351 velas por año. Descartado. |
| 2013 | 8 velas sueltas de fin de semana (7 sábados y 1 domingo, en torno a marzo de 2013) |
| **2014–2026** | **Limpio:** solo lunes a viernes, ~258 velas por año |
| Apertura de la vela diaria | Desde abril de 2021: **17:00 NY** todo el año. Época UTC+2 fijo (2013–2021): 17:00 EST en invierno y **18:00 EDT en verano** |
| Coherencia con las velas de 1h agregadas por día del bróker (bid, tolerancia 0.011 USD) | **100 % en OHLC en 2016–2018, 2020 y 2022–2026.** 2013–2015: ~50 % en apertura y cierre (el oro cotizaba también entre 17:00 y 18:00 y el cierre diario del servidor caía a las 18:00 EDT en verano), ~98 % en máximo y mínimo. 2019: 96.5 % (9 viernes de verano). 2021: ~92 % (14-mar → 10-abr, semanas de horario de verano anteriores al cambio de regla). Diferencias de cierre: mediana 0.00 USD, p99 1.42 USD, máximo 8.2 USD (2013-06-20). |
| Huecos | Hueco de 2021-04-20 → 2021-05-20 marcado con una vela vacía (`DATA_HOLE_BY_BAR["1d"]` = 6 días; los festivos de 4 días no se marcan) |
| Movimientos diarios extremos | −9.4 % (2013-04-15, desplome real del oro), 9.2 % (2026-01-29), 5.9 % (2026-02-02), 5.9 % (2020-08-10) |

**Conclusión:** la historia D1 limpia y utilizable es **2014-01 → 2026-11** (≈12.9 años), o desde 2013 eliminando las 8 velas de fin de semana. El cierre diario coincide con las 17:00 NY salvo en los veranos de 2013–2021, cuando cae una hora más tarde (18:00 EDT). Para una estrategia con retención de semanas, ese desfase de una hora no tiene efecto económico apreciable y **no introduce look-ahead**: las señales se calculan al cierre de la vela y se ejecutan en la apertura siguiente. Alternativa más estricta (**decisión pendiente**): construir el D1 agregando las velas de 1h por día del bróker, con cierre exacto a las 17:00 NY en todos los años.

## 3. Costos reales de retención (`experiments/consulta_swaps_mt5.py`, solo lectura) ✅
| Parámetro (MT5 demo, OANDA_Global-Demo-1, hoy) | Valor |
|---|---|
| Contrato | 100 oz/lote, punto 0.001, lote mínimo 0.001 |
| Spread actual | 0.370 USD (flotante) a 3652 USD ≈ **1.0 bps** |
| Modo de swap | INTEREST_CURRENT (% anual sobre el precio actual) |
| **Swap largo** | **−5.92 % anual del nocional** (≈ −60 USD por lote y noche) |
| **Swap corto** | **+3.67 % anual** (se cobra, no se paga) |
| Día del swap triple | **No definido por el servidor** (valor bruto 7, fuera del rango 0–6) |
| Comisión | No expuesta por la API (cuenta de spread) |

**Implicaciones:**
1. **Mantener oro largo mediante CFD cuesta ~6 % al año.** Buy & Hold, con estos swaps, pierde ~6 puntos de rentabilidad anual. Es la realidad de la operativa con CFD, y afecta por igual a la estrategia y a las líneas base.
2. El swap actual refleja los tipos de interés en USD de hoy. **En 2014–2015 y 2020–2021 los tipos estaban cerca de 0**, y el swap real habría sido mucho menor. Aplicar −5.92 % a toda la historia es **conservador**, pero penaliza más a los largos en los años de tipos bajos. **Decisión pendiente:** (a) swap constante actual (conservador, sin datos externos); (b) calendario histórico estimado (tipo de referencia en USD más el margen del bróker). Esta segunda opción usa datos externos solo como **costo**, no como señal, pero requiere una fuente verificable.
3. Como el día triple no está definido, el motor cobra por defecto **7 noches por semana** (triple el miércoles), la opción conservadora.

**Extensión del motor ✅** (`backtest/engine.py: CostModel`; los valores por defecto mantienen el comportamiento anterior):
- `spread_bps` y `slippage_bps`: costos proporcionales al precio en lugar de dólares fijos.
- `swap_long_annual`, `swap_short_annual`, `swap_day_count` (360) y `triple_swap_weekday` (2 = miércoles): se cobran en cada rollover de las 17:00 NY que la posición atraviesa. El fin de semana se cobra como una sola noche y queda cubierto por el triple. Columna nueva `cost_swap` en las operaciones.
- Pruebas con días construidos a mano, incluidos el triple del miércoles, el fin de semana, cortos con tasa propia y el rollover de verano e invierno. 4 mutaciones detectadas.

Configuración de costos propuesta para D1 (**pendiente de aprobar**): `spread_bps=2.0` (≈2 veces el actual), `slippage_bps=1.0`, `swap_long_annual=-0.0592`, `swap_short_annual=+0.0367` y `rollover_spread_mult` a decidir. En D1, **todas** las velas abren en la reapertura diaria, cuando el spread es más ancho: con el multiplicador ×4, cada entrada pagaría 8 bps por lado.

## 4. Adaptación a D1 — propuesta (no implementada)
**Hallazgo de diseño importante:** el pipeline actual está basado en **eventos** (CUSUM → Triple Barrera → meta-modelo → walk-forward purgado). El momentum de series temporales canónico (Moskowitz, Ooi y Pedersen, 2012) es una estrategia de **posición continua**: en cada fecha de rebalanceo, la posición es el signo del retorno de los últimos *L* meses (en la versión original, escalado por la volatilidad) y se mantiene hasta el siguiente rebalanceo.

Propuesta:
1. **Módulo nuevo `backtest/positions.py`**: backtest de una serie de posiciones objetivo, que se deciden al cierre de *t* y se ejecutan en la apertura de *t+1*. Paga spread y slippage solo cuando cambia la posición, swaps cada noche sobre la posición mantenida y marca a mercado diario. Reutiliza `CostModel`.
2. **Señal canónica a priori** (la elección final corresponde al ciclo de hipótesis): retorno de 12 meses (252 sesiones) excluyendo o incluyendo el último mes; rebalanceo mensual el último día de trading del mes; variante **largo/corto** o **largo/plano**, que hay que fijar antes; escalado por volatilidad opcional, también fijado antes.
3. **Sin entrenamiento no hace falta walk-forward:** una regla fija no se ajusta con los datos. Todo el periodo posterior al calentamiento (12 meses) es fuera de muestra: **≈ 2015-01 → 2025-11, unos 11 años**. La purga y el embargo no aplican porque no hay etiquetas ni ajuste. La prueba de truncamiento **sí aplica** a la señal y a la serie de posiciones.
4. **Líneas base:** Buy & Hold largo con 1× de exposición, y con *w* × exposición, siendo *w* = media de |posición| de la estrategia en el periodo fuera de muestra. Ambas con los mismos costos y swaps, y una única entrada al principio.
5. **Robustez:** retorno por año natural fuera de muestra y sensibilidad de ±20 % en *L* y en la frecuencia de rebalanceo, solo después del ensayo.
6. **Hold-out:** 2025-11-27 → 2026-11 (≈255 sesiones y ~12 rebalanceos mensuales), solo como verificación final.

## 5bis. Decisiones APROBADAS por el usuario (2026-11-29, antes de ver ningún resultado D1)
1. **Datos:** velas D1 nativas de MT5, **desde 2014-01-01** (se descarta 2013). Se acepta el cierre a las 18:00 EDT en algunos veranos (sin efecto económico con retenciones de semanas y sin look-ahead).
2. **Swaps, dos escenarios obligatorios:** el ensayo 5 debe cumplir **todos** los criterios tanto con (a) el **swap constante actual** (largo −5.92 %/año, corto +3.67 %/año) como con (b) **swap cero** (cota inferior del costo). Motivo: el swap constante castiga más a Buy & Hold, que siempre está largo, y podría favorecer artificialmente a la estrategia en la comparación.
3. **Costos D1:** `spread_bps=2.0` con multiplicador **×2 en cada ejecución** (todas ocurren en la reapertura diaria) y `slippage_bps=1.0`. Unos 5 bps por lado.
4. **DSR con frecuencias distintas:** el Sharpe de cada ensayo se convierte a **frecuencia diaria** (`sharpe_annualized / √252`) antes de calcular la varianza entre ensayos.
5. **Construir `backtest/positions.py`** como prerrequisito técnico (no es un ensayo).

## 5ter. Decisiones del usuario tras la revisión de la especificación (2026-11-29, antes de ver resultados)
1. **DSR: opción 2.** V[SR] se calcula **solo con los ensayos 1–4** (`sharpe_variance_daily(log)` sin añadir el ensayo evaluado), con `n_trials = 5`. Umbral aproximado: Sharpe anualizado ≈ 1.17 (retornos normales, ~2 830 sesiones). Motivo: los ensayos 1–4 cuentan porque fueron intentos reales, pero el ensayo evaluado no debe elevar su propio listón con N = 5. Se descartan la opción 1 (umbral ≈ 1.75) y la 3 (sin penalización).
2. **Ensayo 5 sobre oro aislado: en pausa.** La especificación canónica MOP de Antigravity (252 sesiones, largo/corto por signo, volatilidad EWMA com=60 anualizada con √252, objetivo 15 %, tope 1×, rebalanceo mensual, sensibilidad ±20 %) se **conserva intacta**. Se evaluará si es viable aplicarla con los mismos parámetros a una **cesta de 5–7 activos D1 poco correlacionados** (incluido el oro), donde la diversificación permite aspirar a un Sharpe de cartera de ~1.0–1.2.
3. **Línea base de igual exposición:** exposición **bruta** media, `w = mean(|exposición|)`, para que largos y cortos no se cancelen.
4. Fase 4 sigue congelada; `backtest/engine.py` no se modifica; nada del hold-out se inspecciona.

## 6. Escenarios de swap del oro (Buy & Hold 1×, solo periodo de investigación)
`experiments/escenarios_swap_oro.py`: entrada en la apertura del 2015-01-04 22:00 UTC (1187.96), cierre del 2025-11-26 (4157.88), 10.89 años, costos D1 aprobados.

| Escenario | Swap largo / corto | Costo efectivo anual (7 noches/semana, base 360) | Capital final | CAGR |
|---|---|---|---|---|
| Precio bruto | — | — | 3.500 | 12.19 % |
| (a) swap actual | −5.92 % / +3.67 % | −5.99 % / +3.71 % del nocional | 2.536 | 8.92 % |
| (b) swap cero | 0 / 0 | 0 | 3.500 | 12.19 % |

En 2015–2025 Buy & Hold **no** termina con CAGR ≤ 0 en ningún escenario (haría falta una subida bruta < ~6 %/año). En (a), los swaps pagados equivalen al 96 % del capital inicial (el nocional se multiplicó por 3.5). Regla fijada por si ocurriera en otro activo: si CAGR_BH ≤ 0, el criterio pasa a ser CAGR > 0 y Calmar mayor que el de Buy & Hold.

## 7. Auditoría multi-activo D1 en MT5 (solo lectura, no es un ensayo)
Tablas completas: `experiments/auditoria_multiactivo_mt5.md` (+ `.csv`), generadas con `experiments/auditoria_multiactivo_mt5.py`. Historia calculada solo antes del hold-out; costos actuales de `symbol_info` medidos en **domingo** (spreads de divisas y agrícolas probablemente ampliados: repetir en horario líquido).

**Resumen por candidato** (✅ continua 2014→2025-11; ⚠️ continua con hueco; ❌ no usable):
| Clase | Usables | Descartados y motivo |
|---|---|---|
| Metales | XAUUSD.sml ⚠️ y XAGUSD ⚠️ (hueco de 30 días en 2021, marcado); lote mín. 3.7 % y 2.2 % del capital | — |
| Índices | US500 ✅ (0.7 %), US30 ✅ (5.1 %), US2000 ✅ (0.3 %), EU50 ✅ (0.7 %), UK100 ✅ (1.4 %), HK50 ✅ (0.3 %) | US100 (empieza 2014-09 y hueco de 370 días 2019-12→2021-01); DE40, FR40, AU200 (desde 2023); JP225 (desde 2016-06) |
| Energía | Ninguno operable | USOIL/UKOIL: historia ✅ pero **lote mín. = 84–94 % del capital** (contrato 1 000 bbl, mín. 0.1); NATGAS: swap **−39.5 % / +34.5 %** anual y spread ~29 bps |
| Divisas | AUDUSD ✅ (6.6 %), NZDUSD ✅ (5.5 %), USDCAD ✅ (10.0 %), USDCHF ✅ (10.0 %); EURUSD ✅ y GBPUSD ✅ con lote mín. 10.9 % y 13.1 % (granularidad gruesa) | USDJPY (sin datos 2014-01→2025-01) |
| Otras materias primas | COPPER ✅ (lote mín. 13.7 %) | CORN, WHEAT, SOYBN, SUGAR (desde 2021, con huecos) |
| Bonos | **Ninguno en el servidor** | — |

**Hallazgos clave:**
1. **Alineación:** todos los símbolos siguen la misma regla horaria del servidor (apertura D1 a las 17:00 NY desde abril de 2021; antes, 17:00 en invierno y 18:00 EDT en verano). Los índices y la energía tienen de 4 a 9 velas sueltas de sábado o domingo en 12 años, que habrá que limpiar.
2. **Swaps (modo % anual en todos):** los largos en índices pagan −6.9 % (EE. UU.), −6.47 % (UK100), −5.06 % (HK50) y −4.42 % (EU50, donde **también los cortos pagan** −0.58 %). Oro −5.92 % / +3.67 %; plata −4.52 % / +1.72 %. Divisas entre −3.5 % y +3.6 % según el diferencial de tipos. El día del triple no está definido (7) salvo en materias primas (viernes).
3. **Tamaños con 10 000 USD:** índices y metales permiten escalar por volatilidad con precisión (lote mín. < 4 % del capital, salvo US30 5.1 %). En divisas cada paso es de 5.5 a 13 % del capital: escalado posible pero grueso. La energía es inoperable a este tamaño de cuenta.
4. **Diversificación disponible:** metales + índices bursátiles + divisas. **Faltan bonos y energía**, dos de las clases que más aportan al momentum de series temporales en la literatura, y los índices disponibles están muy correlacionados entre sí (en particular los de EE. UU.).

## 5. Decisiones que estaban pendientes (resueltas en 5bis)
1. **D1 nativo de MT5** (cierre 1 h más tarde en algunos veranos) o **D1 agregado desde 1h** (cierre exacto a las 17:00 NY). Inicio en 2013 limpiando o en 2014.
2. **Swap constante actual** (conservador) o **calendario histórico** estimado.
3. Costos D1: `spread_bps`, `slippage_bps` y el multiplicador de rollover en la reapertura.
4. **DSR con 5 ensayos de distinta frecuencia:** los Sharpe por periodo de los ensayos 1–4 están en velas de 15m y 1h, y el del ensayo 5 estará en sesiones diarias. Para calcular V[SR] de forma coherente hay que **convertir todos a la misma frecuencia** (por ejemplo, Sharpe anualizado dividido entre la raíz de las sesiones por año) **antes** de ver el resultado del ensayo 5.
5. Aprobar el módulo `backtest/positions.py`, que es un prerrequisito técnico y no un ensayo.
