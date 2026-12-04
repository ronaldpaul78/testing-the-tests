# Tarea para Antigravity — Analista de hipótesis (ciclo 4: velas de 1 hora)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/08_hipotesis_ciclo4.md`.

---

Sigues siendo el **analista cuantitativo**. En el ciclo 3 cumpliste la regla de solo lectura: sigue así. **No modifiques archivos ni ejecutes ningún comando.** Prohibido `experiments/holdout/` y cualquier dato posterior al 2025-11-27.

## Lee primero
`SPEC.md` (§2, §3 y §6), `experiments/log.csv` (3 ensayos), `gold_quant_bot/experiments/run.py` (`ExperimentConfig`), `gold_quant_bot/features/pipeline.py` (`FeatureConfig`), `gold_quant_bot/models/labeling.py`, `gold_quant_bot/models/cv.py` y `gold_quant_bot/data/mt5_history.py` (docstring: zona horaria por época).

## Dónde estamos
Tres ensayos en 15 minutos, todos rechazados (fuera de muestra 2024-01 → 2025-11):
| Ensayo | Cambio | Línea base PF / aciertos | Meta AUC / DSR |
|---|---|---|---|
| 1 | Configuración inicial (TP2/SL1, 16 velas) | 0.855 / ~35 % | 0.526 / 0.28 |
| 2 | Barreras ×2 (TP4/SL2, 48 velas) | 0.956 / ~37 % | 0.526 / 0.44 |
| 3 | + filtro Hurst > 0.50 | 0.948 / 35.5 % | 0.496 / 0.01 |
Patrón: en 15 minutos ninguna feature distingue las operaciones (AUC 0.50–0.53) y el primario apenas supera el azar.

**Decisión del usuario para el ciclo 4:** pasar a **velas de 1 hora** (la SPEC lo permite).

## Datos de 1 hora (verificados por el revisor)
- XAU/USD 1h de OANDA Global Markets vía MT5: **2013-01 → 2026-11** (82 289 velas). Investigación 2013-01 → 2025-11-27 (~12.9 años), hold-out el mismo sellado.
- La hora del servidor cambió de regla en abril de 2021; ya está corregida (la apertura semanal cae el domingo 18:00 NY en todos los años). Hueco de datos de abril-mayo de 2021, marcado con una vela vacía.
- El spread que guarda MT5 en 1h es casi siempre 0: se siguen usando los **costos conservadores** (0.30 USD, ×4 en rollover, slippage 0.05).
- **Costo por unidad de riesgo en 1h** (medido solo con el ATR, sin mirar resultados): ATR14 mediano 2.3–9.5 USD según el año. Con SL 1×ATR: 0.109R de mediana (0.17R en 2017-2019, 0.04R en 2025). Con SL 2×ATR: 0.054R.
- **Corrección del revisor:** se esperaba que 1h redujera mucho el peso de los costos; **no es así para la muestra completa**, porque en 2014-2019 el oro valía ~1 200-1 300 y su ATR era bajo frente a un costo fijo en dólares. La ventaja de 1h es más bien **menos ruido de microestructura y 12.9 años de historia** con regímenes muy distintos (bajista 2013-2015, lateral 2016-2019, alcista 2020-2025).

## Tu tarea
El ensayo 4 cambia la temporalidad. Muchos parámetros están en **número de velas** y su significado cambia al pasar a 1h (por ejemplo, `vol_window=96` era 1 día en 15m y serían 4 días en 1h). Debes decidir **cómo trasladar la configuración**, y esa decisión forma parte del único cambio conceptual ("misma estrategia, otra escala temporal").

Opciones de referencia (puedes proponer otra):
- **A. Mismo tiempo de reloj:** dividir entre 4 los parámetros en velas (p. ej. `vol_window` 24, `momentum_bars` (1, 4), vertical 12) y ajustar las varianzas de Kalman a la escala de 1h.
- **B. Mismo número de velas:** dejar los parámetros como están (horizontes 4 veces más largos en tiempo).

## Entregable (formato estricto, máximo 550 palabras, sin código)
1. **Diagnóstico:** qué esperas que cambie al pasar a 1h y qué no, usando las cifras de arriba.
2. **Hipótesis** (1-2 frases, falsable), con su mecanismo.
3. **Configuración exacta del ensayo 4:** todos los campos de `ExperimentConfig`, `FeatureConfig`, `BarrierConfig` y `MetaModelConfig` que cambian respecto al ensayo 2, con valores y la justificación a priori de cada uno (incluidas las varianzas de Kalman si las cambias). Decide también si mantienes `hurst_min` desactivado (recomendación del revisor: sí, porque el ensayo 3 lo refutó).
4. **Walk-forward:** con 12.9 años, ¿mantienes `n_splits=5` y `min_train_frac=0.4` o los cambias? Justifícalo sin mirar resultados.
5. **Criterios de éxito y de rechazo** con números, para la línea base y para el modelo completo (DSR con n_trials = 4).
6. **Riesgos** de sobreajuste, de fuga o de sesgo retrospectivo de tu propuesta.
7. **Dos alternativas descartadas**, una línea cada una.
