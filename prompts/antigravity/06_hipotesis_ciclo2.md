# Tarea para Antigravity — Analista de hipótesis (ciclo 2)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/06_hipotesis_ciclo2.md`.

---

En esta tarea **no eres programador, sino analista cuantitativo**. Tu papel es el que `AGENTS.md` asigna a Gemini: proponer **una sola** hipótesis por ciclo.

## Reglas estrictas
- **No modifiques, crees ni borres ningún archivo.** No hagas commits. No ejecutes experimentos ni backtests. Tu entrega es solo texto.
- **Prohibido leer o usar `experiments/holdout/`** ni cualquier dato posterior al 2025-11-27 (SPEC §6.1).
- Puedes leer todo lo demás del repositorio.

## Lee primero
`SPEC.md` (§3 y §6), `AGENTS.md`, `experiments/log.csv`, `gold_quant_bot/experiments/run.py` (las palancas son los campos de `ExperimentConfig` y el modelo primario `primary_side`), `gold_quant_bot/models/labeling.py`, `gold_quant_bot/models/regime.py` (lee su docstring) y `gold_quant_bot/backtest/engine.py`.

## Resultado del ensayo 1 (ya en `experiments/log.csv`)
- Datos: XAU/USD 15m de OANDA Global Markets vía MT5. Investigación 2022-09 → 2025-11; fuera de muestra 2024-01 → 2025-11. **Solo oro.**
- Modelo primario: eventos CUSUM (2σ de la volatilidad de 96 velas); lado = signo de la velocidad del filtro de Kalman; barreras TP 2×ATR, SL 1×ATR, vertical 16 velas.
- Línea base (primario sin filtro): 5680 operaciones, −56.6 %, Sharpe anual −3.69, PF 0.855, win rate ~35 %.
- Meta-modelo LightGBM (umbral 0.55, HMM 2 estados): acepta el 1.5 % de los eventos; 100 operaciones, −1.3 %, Sharpe −0.43, PF 0.873, AUC 0.526, DSR 0.28.
- Costos conservadores: spread 0.30 USD/oz (×4 en rollover), slippage 0.05 por lado (el spread que registra MT5 es el mínimo).

## Restricciones ya establecidas (no las contradigas)
1. **Nada de DXY en este ciclo:** USDJPY solo tiene historia M15 desde 2025-01 en este servidor; el DXY sintético no existiría para el periodo de investigación.
2. **No uses |retorno| como variable del HMM** (degrada el modelo gaussiano, medido).
3. **Prohibido diseñar la regla a partir del resultado conocido.** El oro subió de ~2000 a >4500 en 2024-2025. Proponer "solo largos" o un filtro de tendencia *porque* sabemos que subió es sesgo retrospectivo (mirar al futuro al diseñar) y probablemente fallaría en el hold-out. Si propones algo direccional, justifícalo con un mecanismo que no dependa de saber que el oro subió.
4. Toda regla nueva debe ser **causal**: decidir el lado o el filtro en t solo con datos hasta t.

## Hipótesis de referencia del revisor (Claude), para que la critiques
"Los costos pesan demasiado frente al tamaño de cada operación (beneficio bruto ≈ +0.05R por operación frente a ≈ 0.08R de costos). Escalar las operaciones —CUSUM 4σ, barreras 3/1.5 ATR, vertical 48 velas— reducirá el peso relativo de los costos y llevará el PF de la línea base por encima de 1.0."

## Entregable (formato estricto, máximo 450 palabras, sin código)
1. **Crítica de la hipótesis del revisor:** un punto fuerte y un punto débil concretos.
2. **Tu hipótesis** (1-2 frases, falsable). Puede ser la del revisor con un ajuste justificado o una distinta.
3. **Diagnóstico:** qué cifras del ensayo 1 la motivan.
4. **Cambio exacto:** campos de `ExperimentConfig` y valores, o la regla causal del primario. **Un solo cambio conceptual.**
5. **Criterio de éxito y de rechazo**, fijados de antemano y con números.
6. **Riesgo de sobreajuste o de fuga** y cómo se evita.
7. **Dos alternativas descartadas**, una línea cada una, y por qué.
