# Cierre de la línea de investigación "solo precio" (ensayos 1–5)

> 2026-11-29. Decisión aplicada: **regla de parada** aprobada por el usuario antes del ensayo 5. El hold-out sellado (desde 2025-11-27 19:30 UTC) **no se ha usado nunca** y queda intacto.

## Veredicto
**El ensayo 5 queda RECHAZADO** en los dos escenarios de costos: incumple 7 de los 8 criterios en el base y 7 de 8 en el conservador. Por la regla de parada, **se cierra definitivamente la línea de investigación basada solo en precio**: no se añadirán más indicadores, filtros ni modelos sobre precio a estas estrategias. **No se opera con dinero real.** Pausar es un resultado científico válido.

## Los cinco ensayos (registrados en `experiments/log.csv`)
| # | Estrategia | Datos y periodo fuera de muestra | Sharpe estrategia | Línea base | DSR | Veredicto |
|---|---|---|---|---|---|---|
| 1 | Kalman + CUSUM + Triple Barrera + meta-modelo (15m) | XAU 2024-01→2025-11 | −0.43 | −3.69 (primario) | 0.28 | Rechazado |
| 2 | Ensayo 1 con barreras ×2 | ídem | +0.06 | −0.73 | 0.44 | Rechazado |
| 3 | + filtro de Hurst | ídem | −1.11 | −0.54 | 0.01 | Rechazado |
| 4 | Ensayo 2 en velas de 1 h | XAU 2018-04→2025-11 | +0.12 | +0.05 | 0.29 | Rechazado |
| 5 | Momentum de series temporales MOP, 6 ETFs, D1 | 2015-01-05→2025-11-26 (2 742 sesiones) | **+0.12** (base) / **−0.00** (conservador) | **+0.74** (siempre larga) / +0.82 (pasiva 1/N) | **0.033** / 0.012 | **Rechazado** |

Reproducibilidad: ensayos 1–4 con `python -m gold_quant_bot.experiments.run --reproduce N`; ensayo 5 con `python experiments/ensayo5_tsmom_etf.py --verificar`. Los cinco se reproducen exactamente.

## Ensayo 5 en detalle (`experiments/ensayo5_reporte.md`)
- **Especificación** (fijada a priori, sin rejilla): retorno de 252 sesiones, largo/corto, volatilidad EWMA com=60 anualizada con √252, objetivo 15 % por activo, tope 1×, peso dividido entre N = 6, rebalanceo mensual; GLD, SPY, EFA, TLT, DBC, UUP; retorno total hacia delante; retención del 30 % en dividendos de los largos y pago completo en los cortos; efectivo al 0 %; fraccionarias.
- **Escenario base:** CAGR **0.77 %** frente a 5.05 % (señal siempre larga) y 6.05 % (pasiva 1/N); MaxDD 17.8 % frente a 15.3 %; Sharpe 0.12 frente a 0.74 y 0.82. Costos en 11 años: negociación 1.6 % y préstamo de cortos 3.4 % del capital inicial.
- **Escenario conservador:** CAGR −0.02 %, Sharpe −0.004.
- **Único criterio cumplido:** años positivos (7 de 11).
- **Inestable ante la sensibilidad:** rebalancear cada 17 sesiones en lugar de mensualmente hunde el Sharpe a −0.10, y una ventana de 202 sesiones lo reduce un 51 %. Es la firma de un resultado sin ventaja robusta.
- **Lectura económica:** en 2015–2025, mantener esta cesta diversificada **siempre larga** con el mismo control de riesgo rindió un Sharpe de ~0.74. El "signo" del momentum **restó** valor: la estrategia estuvo larga el 64 % del tiempo y sus cortos (sobre todo en renta variable, oro y bonos durante tendencias alcistas) costaron rentabilidad, préstamo y dividendos pagados. Este resultado es coherente con lo documentado sobre el bajo rendimiento del *trend following* en la década de 2010, pero aquí se ha medido de forma independiente, sin elegir parámetros.

## Qué se ha aprendido (para no repetir errores)
1. **Intradía en oro (ensayos 1–4 y diagnóstico):** en horizontes de 2 h a 4 días el oro se comporta como un paseo aleatorio (ratio de varianzas ≈ 1, |z| < 1), y ninguna feature de precio predice el resultado de las operaciones (AUC 0.48–0.53). Ajustar barreras, filtros o temporalidad no corrige la falta de información.
2. **Costos:** en CFD intradía consumían ~0.06–0.12 R por operación; en CFD con retención larga, los swaps (−4 a −7 % anual en índices y oro) hacen inviable mantener posiciones; en ETFs, el préstamo de los cortos y la retención fiscal pesan de forma apreciable.
3. **Multiplicidad:** con 5 ensayos, el DSR (opción 2) exige un Sharpe ≈ 1.17 para aceptar. Ningún ensayo se acercó.
4. **Calidad de datos:** se detectaron y corrigieron, entre otros, la zona horaria por época del servidor MT5 (cambio de regla en abril de 2021), el hueco de 30 días de 2021 y el spread mínimo de MT5 (que subestimaba los costos).

## Qué queda disponible (infraestructura reutilizable, probada)
- **Motor de cartera multi-activo agnóstico** (`backtest/portfolio.py`), retorno total hacia delante (`data/total_return.py`), señal TSMOM (`strategies/tsmom.py`) y comprobador de criterios (`experiments/criteria.py`), con pruebas de truncamiento y mutaciones (18 de 19 detectadas; 1 mutante equivalente documentado).
- Motor de eventos, Triple Barrera, validación purgada, régimen HMM, gestor de riesgo con Kill Switch y adaptador OANDA (Fase 4 congelada).
- 287 pruebas en verde.

## Siguiente fase (fuera de esta línea, decisión del usuario)
- Cualquier línea nueva (p. ej. **cripto al contado**, que el usuario prevé, o **variables exógenas**: tipos reales, dólar, posicionamiento) debe abrirse como **fase independiente**:
  - hipótesis económica previa;
  - fuente histórica verificable con fechas reales de publicación (*point-in-time*);
  - especificación y criterios fijados antes de ver datos;
  - su propia contabilidad de ensayos para el DSR. Conviene decidir **de antemano** si esa contabilidad hereda los 5 ensayos de esta línea o si se considera una familia nueva, y por qué.
- El hold-out sellado de oro (2025-11-27 → 2026-11) sigue sin usar.
