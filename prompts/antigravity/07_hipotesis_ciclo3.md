# Tarea para Antigravity — Analista de hipótesis (ciclo 3: cómo se decide el lado)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/07_hipotesis_ciclo3.md`.

---

Sigues siendo el **analista cuantitativo**, no el programador. Tu propuesta del ciclo 2 (barreras ×2) fue la que se probó: el diagnóstico de costos era correcto, pero no bastó. Buen trabajo.

## Reglas estrictas
- **No modifiques, crees ni borres archivos. No ejecutes ningún comando**, tampoco de git (en el ciclo anterior ejecutaste tres consultas de git: no hacían daño, pero la tarea era solo lectura). Tu entrega es solo texto.
- Prohibido leer o usar `experiments/holdout/` o datos posteriores al 2025-11-27.

## Lee primero
`SPEC.md` (§3 y §6), `experiments/log.csv` (2 ensayos), `gold_quant_bot/experiments/run.py` (sobre todo `primary_side` y `run_experiment`), `gold_quant_bot/features/pipeline.py` (features causales disponibles), `gold_quant_bot/models/regime.py` (docstring y `rolling_hurst`), `gold_quant_bot/features/sessions.py` y `gold_quant_bot/models/events.py`.

## Resultados hasta ahora (fuera de muestra 2024-01 → 2025-11, solo XAU/USD 15m, costos conservadores)
| | Ensayo 1 (TP2/SL1, 16 velas) | Ensayo 2 (TP4/SL2, 48 velas) |
|---|---|---|
| Línea base: operaciones / retorno / PF / Sharpe | 5680 / −56.6 % / 0.855 / −3.69 | 2291 / −18.6 % / 0.956 / −0.73 |
| Línea base: aciertos | ~35 % | ~37 % (azar con 2:1 ≈ 33 %) |
| Meta: operaciones / PF / Sharpe / DSR | 100 / 0.873 / −0.43 / 0.28 | 262 / 1.019 / +0.06 / 0.44 |
| Meta: AUC | 0.526 | 0.526 |
Costo medido por unidad de riesgo: 0.115R con SL 1×ATR; 0.058R con SL 2×ATR.

**Conclusión del revisor:** escalar las barreras redujo la pérdida a un tercio, pero el modelo primario (lado = signo de la velocidad de Kalman en cada evento CUSUM) apenas supera al azar. El meta-modelo no distingue (AUC 0.526 en ambos ensayos). **El próximo cambio debe estar en cómo se decide el lado**, no en el tamaño.

## Marco del ciclo 3
- **Base fija:** la configuración del ensayo 2 (TP 4 / SL 2 ATR, 48 velas, CUSUM 2σ, mismos costos, meta-modelo y régimen). Tu cambio se mide contra el ensayo 2.
- **Un solo cambio conceptual: la regla que decide el lado** (`primary_side`), o qué eventos se operan.
- **La regla debe ser causal** (en t solo usa datos hasta t) y **no necesitar entrenamiento**: usa features ya calculadas (`kf_velocity`, `kf_zscore`, `kf_dist_atr`, `mom_4`, `mom_16`, `atr_pct`, sesiones, `rollover`) o `rolling_hurst`. Si propones usar el régimen HMM en la regla primaria, explica cómo evitar que se ajuste con datos del periodo de prueba.
- **Los umbrales deben justificarse a priori** (teoría, convención o simetría), no elegirse mirando los resultados. Si un número no tiene justificación previa, dilo.

## Restricciones que siguen vigentes
1. Nada de DXY (USDJPY solo desde 2025-01).
2. Nada de |retorno| en el HMM.
3. **Prohibido el sesgo retrospectivo:** el oro subió de ~2000 a >4500 en 2024-2025. Nada de "solo largos" ni de reglas cuya justificación sea, en el fondo, que ya sabemos que subió. Una regla de tendencia es aceptable solo si es **simétrica** (largos y cortos con la misma lógica) y su mecanismo no depende de conocer el resultado.
4. Con 3 ensayos, el DSR penaliza más. Ten en cuenta que cada ensayo adicional sube el listón.

## Entregable (formato estricto, máximo 500 palabras, sin código)
1. **Diagnóstico** del modelo primario: por qué crees que la velocidad de Kalman en eventos CUSUM no da ventaja (cita cifras).
2. **Hipótesis** (1-2 frases, falsable), con el **mecanismo de mercado** que la sustenta.
3. **Regla exacta:** cómo se decide el lado (y qué eventos se descartan, si alguno), con umbrales y su justificación a priori.
4. **Número esperado de eventos** respecto a los 12 437 del ensayo 2 (orden de magnitud), y por qué el meta-modelo seguirá teniendo muestras suficientes.
5. **Criterios de éxito y de rechazo**, fijados de antemano y con números (incluye la línea base y el DSR con n_trials = 3).
6. **Riesgos de sobreajuste, de fuga o de sesgo retrospectivo**, y cómo se evitan.
7. **Dos alternativas descartadas** (una línea cada una) y por qué.
