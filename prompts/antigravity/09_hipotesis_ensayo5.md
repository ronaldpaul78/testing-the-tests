# Tarea para Antigravity — Analista de hipótesis (ensayo 5: momentum de series temporales en D1)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/09_hipotesis_ensayo5.md`.

---

Eres el **analista cuantitativo** del proyecto. Este es el **ensayo más importante**: si falla, se cierra definitivamente la línea de investigación basada solo en precio (regla de parada aprobada por el usuario). Tu trabajo es fijar **una única especificación canónica, a priori**, que el revisor (Claude) implementará y lanzará **una sola vez**.

## Reglas estrictas
- **Solo lectura.** No modifiques, crees ni borres archivos. **No ejecutes ningún comando** (tampoco git ni Python). Tu entrega es solo texto.
- Prohibido leer o usar `experiments/holdout/` y cualquier dato posterior al 2025-11-27.
- **No mires los datos de precios** para elegir parámetros. Justifica cada número con la literatura, con una convención estándar o con un razonamiento previo. Si un número no tiene justificación previa, dilo.
- **Prohibida la rejilla de parámetros:** propones UNA especificación. La sensibilidad de ±20 % solo se usará después para medir estabilidad, nunca para elegir.

## Lee primero
- `experiments/preparacion_ensayo5.md` (plan, criterios congelados, auditoría D1, swaps y **decisiones aprobadas en §5bis**).
- `experiments/diagnostico_2013_2018.md` (por qué se abandonó el intradía).
- `experiments/log.csv` (4 ensayos rechazados).
- `gold_quant_bot/backtest/positions.py` (semántica exacta del backtest de posiciones).
- `gold_quant_bot/backtest/engine.py` (`CostModel`).
- `gold_quant_bot/backtest/metrics.py` (PSR/DSR) y `gold_quant_bot/experiments/trials.py` (V[SR] en frecuencia diaria).
- `SPEC.md` §6 y `CONTEXTO_PROYECTO.md`.

## Marco fijo (no lo cambies)
- **Activo y datos:** solo XAU/USD, velas D1 nativas de MT5 (OANDA Global Markets, demo), **2014-01-02 → 2025-11-27** (investigación). El hold-out sellado (2025-11-27 → 2026-11) solo servirá como verificación final.
- **Solo precio:** nada de DXY, tipos, COT ni ML. Nada de meta-modelo (AUC ≈ 0.5 en los 4 ensayos).
- **Ejecución** (`positions.py`): exposición objetivo decidida al cierre de *t*, ejecutada en la apertura de *t+1*; unidades fijas entre cambios; costos solo al cambiar.
- **Costos D1 aprobados:** `CostModel(spread_bps=2.0, rollover_spread_mult=2.0, slippage_bps=1.0, swap_day_count=360, triple_swap_weekday=2)` con `execute_at_reopen=True`. Swaps en **dos escenarios obligatorios**: (a) actual, `swap_long_annual=-0.0592` y `swap_short_annual=+0.0367`; (b) **cero**.
- **Sin entrenamiento no hay walk-forward:** todo el periodo posterior al calentamiento es fuera de muestra.
- **DSR:** `n_trials = 5`, con V[SR] de `sharpe_variance_daily` (Sharpe anualizado / √252; los ensayos 1–4 dan V = 0.001286 sin contar el 5).
- **Líneas base** (mismos costos y swaps, en ambos escenarios): Buy & Hold largo 1×, y Buy & Hold con la **misma exposición media** que la estrategia.

## Criterios de aceptación (congelados por el usuario: no los cambies)
Todos a la vez, netos de costos y swaps, **en los dos escenarios de swap**:
1. DSR > 0.95.
2. Sharpe neto mayor que el de Buy & Hold y que el de Buy & Hold con igual exposición.
3. MaxDD al menos un 25 % menor que el de Buy & Hold; Calmar ≥ 1.25 × el de Buy & Hold; CAGR ≥ 50 % del de Buy & Hold y > 0.
4. Retorno neto positivo en ≥ 60 % de los años naturales fuera de muestra; caída del Sharpe < 25 % en la sensibilidad local de ±20 %.

## Entregable (formato estricto, máximo 700 palabras, sin código)
1. **Especificación canónica exacta**, con su fuente o justificación a priori para cada elemento:
   - **Señal:** ventana de retorno pasado (en sesiones) y si se excluye el último mes.
   - **De la señal a la posición:** largo/corto, largo/plano u otra. Justifica qué variante es la canónica y por qué, teniendo en cuenta el swap asimétrico (largo paga 5.92 %, corto cobra 3.67 %) **sin** basarte en saber cómo se movió el oro.
   - **Escalado por volatilidad:** sí o no. Si sí: volatilidad objetivo, estimador y su ventana, tope de exposición (`max_abs_position`) y justificación del apalancamiento.
   - **Rebalanceo:** frecuencia y qué sesión exacta (p. ej. último día de trading del mes, decisión al cierre, ejecución en la apertura siguiente).
   - **Calentamiento:** primera fecha con señal válida y, por tanto, inicio del periodo fuera de muestra.
2. **Definición exacta de la línea base de igual exposición:** cómo se mide la exposición media (p. ej. media de |exposición objetivo| en el periodo fuera de muestra) y cómo se construye la línea base con ella.
3. **Sensibilidad ±20 %:** qué parámetros se perturban, con qué valores exactos, cómo se mide la "caída del Sharpe" (respecto a qué Sharpe y en qué escenario de swap) y qué hacer con parámetros enteros.
4. **Número esperado de rebalanceos y de cambios de posición**, y si el número de años fuera de muestra (~11) basta para el criterio de años positivos.
5. **Riesgos de sesgo:** de supervivencia, retrospectivo (el oro subió mucho en 2019-2025), de selección de la variante y de los dos escenarios de swap. Cómo los mitiga tu especificación.
6. **Lectura crítica de los criterios** (sin cambiarlos): ¿alguno es internamente incoherente o casi imposible de cumplir a la vez que otro? Señálalo para que el usuario lo sepa **antes** del ensayo.
7. **Dos variantes descartadas**, una línea cada una, y por qué no son la canónica.
