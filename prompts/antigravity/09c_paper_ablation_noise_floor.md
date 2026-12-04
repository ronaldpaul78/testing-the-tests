# Tarea para Antigravity — Bloque 1c: referencia de ruido de la ablación

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/09c_paper_ablation_noise_floor.md`.

---

## Por qué existe esta tarea
En la revisión del Bloque 1, el revisor sustituyó el suavizado HMM por una implementación matemáticamente equivalente (diferencia de **1e-11** en las probabilidades). La fila L-HI pasó de un Sharpe de **0.165 a −0.020** (202 frente a 198 operaciones). El meta-modelo LightGBM es numéricamente caótico: un cambio ínfimo en una feature reordena los árboles y cambia qué operaciones superan el umbral.

Consecuencia: cada fila de `ablation_results.json` es **una sola extracción** de una distribución. Para afirmar en el artículo que una palanca fabrica rendimiento, hay que medir cuánto varía cada fila **sin cambiar ninguna palanca**. Esta tarea mide esa variabilidad con un diseño **fijado de antemano en este documento**.

## 0. Antes de escribir código
1. Lee completos:
   - `gold_quant_bot/paper/ablation.py` y `paper/scripts/run_ablation.py` (reutilízalos: **no** dupliques el ensamblado);
   - `tests/test_paper_ablation.py`;
   - `paper/data/ablation_results.json`;
   - y `paper/PLAN_PAPER.md`.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-ablation-noise
   ```
3. Entrega un **plan de implementación**:
   - firmas;
   - cómo paralelizas sin perder el determinismo;
   - el esquema JSON exacto;
   - las pruebas;
   - el tiempo estimado de la ejecución real.

   **Espera mi aprobación.**

## 1. Diseño congelado (no se cambia después de ver resultados)
- **Fuente de ruido:** la semilla del pipeline, `config.meta.seed`.
  - En el ensayo 4 esa misma semilla alimenta LightGBM (`subsample` y `colsample_bytree` de 0.8) y la inicialización del HMM (`regime_fold_features(..., seed=config.meta.seed)`, y también el HMM con fuga de `make_ablation_fold_features`).
  - Se cambia con `dataclasses.replace(config, meta=dataclasses.replace(config.meta, seed=s))`. Nada más cambia.
- **Semillas:** exactamente `s = 0, 1, …, 19` (20). La semilla 0 es la registrada.
- **Filas:** las 12 de `build_ablation_specs()`, ejecutadas con `run_ablation_study` sin modificarla. Por cada semilla salen 11 backtests y 12 filas, en total 220 backtests.
- **Consistencia obligatoria:** con `s = 0`, cada fila debe ser **idéntica** a la fila correspondiente de `paper/data/ablation_results.json` (tolerancia `1e-9`, mismas claves que compara `compare_ablation_json`). Si no coincide, el script aborta sin escribir.
- **Métricas analizadas:** `sharpe_annualized` y `auc_oos`. Las demás métricas de cada fila se guardan en bruto, pero no se resumen.
- **Diferencia emparejada.** Para cada fila X distinta de R6 y cada semilla s:

  `Δ_X(s) = métrica_X(s) − métrica_R6(s)`

  R5 tiene el mismo backtest que R6, así que su Δ es 0 por construcción: se informa, pero no se contrasta.
- **Regla de decisión** (fijada ahora). Para cada fila X y cada métrica:
  - se cuenta `n_pos = #{s : Δ_X(s) > 0}` y `n_neg = #{s : Δ_X(s) < 0}`; los empates (Δ exactamente 0) se descartan y se informan;
  - el efecto es **"distinguible del ruido"** si `max(n_pos, n_neg) >= 18`;
  - se informa el p-valor del test de signos bilateral exacto (binomial, p = 0.5, sobre los no empatados).

  Con 18 de 20, p ≈ 4·10⁻⁴, por debajo del umbral de Bonferroni 0.05 / 20 = 0.0025: 10 filas contrastables (R0–R4, L-K, L-CV, L-HF, L-HI y L-C, que es idéntica a R4) por 2 métricas.
- **Resumen por fila y métrica:**
  - media, desviación típica (`ddof=1`), mínimo, cuantiles 5 %, 50 % y 95 %, y máximo de la métrica;
  - lo mismo para Δ;
  - `n_pos`, `n_neg`, `n_ties`, `p_sign` y `distinguishable` (bool).
- **Distribución del auditado (R6):** su media, desviación y cuantiles se informan aparte, con el valor registrado del ensayo 4 (semilla 0) y su **rango percentil dentro de las 20**.

  Es una **caracterización del ensayo ya registrado**. **No** es un ensayo nuevo, **no** se registra y **no** se usa para elegir semilla. El docstring del script y el JSON lo dicen literalmente.

## 2. Archivos
- `gold_quant_bot/paper/noise_floor.py`: el bucle de semillas, la diferencia emparejada, el test de signos y el resumen, sin E/S. El test de signos se implementa con `math.comb`, sin dependencias nuevas.
- `paper/scripts/run_ablation_noise.py`: el CLI, que reutiliza la carga, el sello, las huellas y los metadatos de `run_ablation.py`. Importa sus funciones; si hace falta, extrae las comunes a un módulo compartido **sin cambiar su comportamiento**: `--verificar` del Bloque 1 debe seguir dando `REPRODUCIDO`.
- `tests/test_paper_noise_floor.py`.
- `paper/data/ablation_noise_floor.json`: la salida real.
- `PROGRESS.md`: marca tu tarea.

No modifiques `leaky.py`, ni el comportamiento de `ablation.py`, ni ningún módulo fuera de `gold_quant_bot/paper/` y `paper/`. No toques `experiments/`.

## 3. Salida `paper/data/ablation_noise_floor.json`
Mismas reglas que el Bloque 1: `sort_keys`, `indent=2`, `allow_nan=False`, sin rutas locales, árbol limpio para escribir y `log.csv` con el mismo SHA-256 antes y después.

**`meta`:**
- todo lo de `ablation_results.json`;
- `seeds: [0..19]`;
- `decision_rule` (texto literal de la regla del §1);
- `bonferroni_tests: 20`;
- `ablation_results_sha256`: huella del JSON del Bloque 1 con el que se comprobó la semilla 0;
- `note`: `"Characterisation of already-registered trial 4 and of the frozen ablation rows. Not a new trial; no seed is selected."`

**`runs`:** una entrada por (semilla, fila), con todas las métricas de la fila del Bloque 1.

**`summary`:** por fila y métrica, lo del §1. Además, **`r6_distribution`**.

**CLI:**
```
.venv\Scripts\python paper\scripts\run_ablation_noise.py --xau data_store\XAU_USD_1h.parquet [--jobs N]
.venv\Scripts\python paper\scripts\run_ablation_noise.py --xau data_store\XAU_USD_1h.parquet --verificar [--jobs N]
```
- `--jobs` reparte **semillas** entre procesos (`ProcessPoolExecutor`), con LightGBM en `n_jobs=1` como ya está.
- El resultado debe ser **idéntico** con `--jobs 1` y `--jobs N`: ordena por (semilla, id de fila) antes de escribir.

## 4. Pruebas obligatorias (`tests/test_paper_noise_floor.py`, datos sintéticos con semilla)
1. **Semilla 0 = Bloque 1:** con `s = 0`, las filas coinciden con `run_ablation_study` sobre la configuración original, con tolerancia `1e-12`.
2. **La semilla llega a los dos modelos:** con `s = 1` cambian tanto los parámetros del HMM ajustado como las probabilidades de LightGBM. Hazlo con `monkeypatch` sobre `fit_regime_hmm` y `fit_meta_model`, que registren el `seed` recibido. Ningún otro campo de la configuración cambia (compara los `to_json()` salvo `meta.seed`).
3. **Diferencia emparejada y test de signos** sobre entradas construidas a mano:
   - casos 20/0, 18/2, 17/3 y 10/10;
   - un caso con empates;
   - p-valores exactos contra valores calculados a mano (por ejemplo, 18/20 → p = 2·(190+20+1)/2²⁰);
   - frontera 17 → no distinguible, 18 → distinguible.
4. **R5:** Δ = 0 en todas las semillas, sin contraste (`distinguishable: null`).
5. **Determinismo y paralelismo:** `--jobs 1` y `--jobs 2` producen el mismo JSON (salvo campos efímeros) en datos sintéticos con 3 semillas.
6. **Consistencia con el Bloque 1:** si el JSON del Bloque 1 se altera en una cifra, el script aborta sin escribir.
7. **Log y hold-out:** el SHA-256 del log no cambia, no se importa `append_log` (amplía el escaneo AST existente a los archivos nuevos) y los datos posteriores al sello producen error.
8. **Esquema y `--verificar`:** `REPRODUCIDO` sobre el JSON recién escrito y `NO COINCIDE` con un valor alterado.

## 5. Definición de hecho
- `ruff check .` sin errores. `pytest -q` en verde: las 309 actuales más las nuevas. El `--verificar` del Bloque 1 sigue dando `REPRODUCIDO`.
- **Dos commits** en `feat/paper-ablation-noise`, como en el Bloque 1:
  1. `feat(paper): referencia de ruido por semillas de la ablación (diagnóstico, no es ensayo)`;
  2. con el árbol limpio, la ejecución real y luego `docs(paper): resultados de la referencia de ruido`.
- No fusiones en `main`.

## 6. Autorrevisión (respóndela en el informe)
- ¿Por qué el emparejamiento por semilla es válido aunque cada fila produzca árboles distintos con la misma semilla? ¿Qué supuesto haces?
- ¿Qué filas resultan distinguibles en Sharpe y cuáles en AUC? **No interpretes**: solo la tabla.
- ¿En qué percentil de su propia distribución cae el Sharpe registrado del ensayo 4?
- ¿Hay alguna forma de que este script registre un ensayo, elija una semilla o lea datos posteriores al sello? Demuestra que no.

## 7. Informe final
- Resumen del diff.
- Salida literal de `ruff`, `pytest -q`, la ejecución real y los dos `--verificar` (Bloque 1 y 1c).
- La tabla resumen: fila, métrica, media ± desviación, media de Δ, n_pos/n_neg/empates, p y distinguible.
- Las respuestas del §6.
