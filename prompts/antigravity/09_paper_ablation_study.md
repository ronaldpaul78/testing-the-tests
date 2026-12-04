# Tarea para Antigravity — Bloque 1 del artículo: estudio de ablación de sesgos

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/09_paper_ablation_study.md`.

---

Eres un Quantitative Developer senior y vas a escribir el código de un **artículo científico** (*Computational Management Science*, Springer). Este código no busca rentabilidad. Su objetivo es **medir con exactitud cuánto rendimiento ficticio fabrica cada salvaguarda que se relaja**. Un revisor de la revista intentará demostrar que la ablación está amañada, que mezcla dos efectos o que no reproduce el ensayo auditado. El revisor interno (Claude Code) hará lo mismo antes:
- recalculará cada fila de forma independiente;
- mutará tu código;
- comprobará que `experiments/log.csv` y el hold-out quedan intactos.

## 0. Antes de escribir código
1. Lee completos:
   - `SPEC.md`, `AGENTS.md`, `PROGRESS.md` y `paper/PLAN_PAPER.md` (§3–§5);
   - `gold_quant_bot/experiments/run.py` (sobre todo `run_experiment`, líneas 229–330: **es la referencia que debes reproducir**);
   - `models/meta_model.py`, `models/cv.py`, `models/regime.py`, `features/kalman.py`, `features/pipeline.py`;
   - `backtest/engine.py` (cómo usa `spread_close`) y `backtest/metrics.py`;
   - `experiments/holdout.py`;
   - y `tests/test_experiments.py` (`random_walk`, `FAST` y la *fixture* del sello).
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-ablation
   ```
3. Entrega un **plan de implementación** (artefacto) que incluya:
   - la firma de cada función;
   - cómo reproduces `run_experiment` sin modificarlo;
   - el pseudocódigo del suavizador RTS y de la reconstrucción del `GaussianHMM`;
   - el esquema JSON exacto;
   - la lista de pruebas;
   - el tiempo estimado de la ejecución real.

   **Espera mi aprobación.**

## 1. Qué es y qué no es
- Es un **diagnóstico metodológico** sobre la misma ventana fuera de muestra del ensayo 4 (XAU/USD 1h, desde `oos_start` del ensayo 4 = 2018-04-17 03:00 UTC hasta el final de los datos de investigación). Esa ventana ya se usó y se publicó, y es estrictamente anterior al sello.
- **No es un ensayo:**
  - no llama nunca a `append_log`;
  - no escribe en `experiments/`;
  - no cambia el número de ensayos;
  - no se usa para elegir nada.
- Las palancas y su orden **quedan congelados en este documento**:
  - prohibido añadir variantes, cambiar el orden o repetir ejecuciones porque un resultado "no se ve bien";
  - si una palanca no produce efecto, ese es el resultado y se informa tal cual.

## 2. Archivos
- `gold_quant_bot/paper/__init__.py` (vacío).
- `gold_quant_bot/paper/leaky.py`: **solo** los componentes deliberadamente con fuga (§3). Su docstring empieza con `DELIBERATELY LEAKY — methodological ablation only. Never import outside gold_quant_bot/paper.`
- `gold_quant_bot/paper/ablation.py`: palancas, variantes, ejecución y ensamblado de filas, sin E/S.
- `paper/scripts/run_ablation.py`: el CLI. Lee los datos, aplica el sello, ejecuta y escribe el JSON.
- `tests/test_paper_ablation.py`.
- `paper/data/ablation_results.json`: la salida de la ejecución real.
- `PROGRESS.md`: marca tu tarea.

**No modifiques** ningún módulo existente de `gold_quant_bot/` (ni `run.py`, ni `cv.py`, ni `regime.py`, ni `kalman.py`, ni `pipeline.py`, ni `engine.py`). Si crees que hace falta, **detente y pregúntalo**. No toques `broker_mt5.py`, `live_runner.py` ni monitoreo.

## 3. Las cinco palancas (estado seguro = ensayo 4 auditado)
| Id | Palanca | Estado **seguro** (ensayo 4) | Estado **con fuga** (ingenuo) |
|---|---|---|---|
| `K` | Estado de Kalman (`kf_velocity` y `kf_dist_atr`) | Filtro causal `kalman_trend` | **Suavizador RTS** sobre toda la serie de investigación: `kf_velocity` suavizada y `kf_dist_atr` recalculada con el nivel suavizado, con la fórmula **exacta** de `pipeline.py`. `kf_zscore` no cambia (la innovación solo existe en el filtro). Como el lado primario es `sign(kf_velocity)`, también cambia el lado. |
| `CV` | Validación del meta-modelo | `WalkForward(n_splits, min_train=int(len(labels)·min_train_frac), embargo=embargo_for(...))` | `sklearn.model_selection.KFold(n_splits=5, shuffle=False)` sobre los eventos, **sin purga ni embargo**. Se predicen todos los eventos. |
| `HF` | Ventana de ajuste del HMM | Por bloque, solo con el pasado: `regime_fold_features`. Con `CV` con fuga, el ajuste va hasta la vela anterior a `test_start` (§3.2). | **Un único ajuste** con `fit_regime_hmm` sobre todos los retornos de investigación (hasta el sello). |
| `HI` | Inferencia del HMM | Filtro *forward* propio `filter_regime_probs` | `GaussianHMM.predict_proba` de hmmlearn (forward-backward = suavizado), con un modelo reconstruido de los parámetros de `RegimeModel` |
| `C` | Costos | Se eliminan `spread_close`, `bid_close` y `ask_close`, y se usa el `CostModel` registrado (spread 0.30, ×4 en rollover, slippage 0.05) | Se conservan esas columnas: el motor usa `spread_close` de la vela anterior (el **mínimo** que registra MT5), exactamente como `use_data_spread=True` |
| `S` | Selección (solo informe) | DSR con `n_trials=4` y V calculada como en `run_experiment` (Sharpe por periodo de los ensayos 1–3 del log + el de la fila, `ddof=1`) | PSR sin deflactar (`n_trials=1`, `sharpe_variance=0`) |

### 3.1 Detalles obligatorios de los componentes con fuga
- **RTS:**
  - la pasada hacia delante debe ser **idéntica bit a bit** a `kalman_trend`: misma inicialización `x=[y0,0]`, `P=diag(obs_var,1)`, mismo `Q` y mismo tratamiento de NaN;
  - guarda `x_pred`, `P_pred`, `x_filt` y `P_filt`, y aplica Rauch–Tung–Striebel hacia atrás;
  - en la última observación, el valor suavizado = el filtrado.
- **`predict_proba`:**
  - construye `GaussianHMM(n_components=k, covariance_type="diag")` y asígnale `startprob_`, `transmat_`, `means_` y `covars_` desde `RegimeModel` (estados ya en orden canónico);
  - escala con `model.scale`, descarta las filas con NaN para la llamada y reindexa (NaN en esas filas);
  - columnas y nombres idénticos a los de `filter_regime_probs` (`regime_p0..`, `regime_state`).

### 3.2 Combinaciones
- **`CV` con fuga + `HF` seguro:** el HMM de cada bloque se ajusta con los retornos `< test_start`. Así sigue siendo "solo pasado" respecto al bloque de prueba, aunque el meta-modelo entrene con el futuro.
- **`HF` seguro + `HI` con fuga:** se ajusta por bloque y se infiere con `predict_proba` sobre la serie completa.

## 4. Ejecuciones (exactamente estas 11; ni una más)
**Camino acumulado.** Cada fila activa una salvaguarda más:

| Fila | K | CV | HF | HI | C | S |
|---|---|---|---|---|---|---|
| R0 (ingenuo) | fuga | fuga | fuga | fuga | fuga | fuga |
| R1 | **seguro** | fuga | fuga | fuga | fuga | fuga |
| R2 | seguro | **seguro** | fuga | fuga | fuga | fuga |
| R3 | seguro | seguro | **seguro** | fuga | fuga | fuga |
| R4 | seguro | seguro | seguro | **seguro** | fuga | fuga |
| R5 | seguro | seguro | seguro | seguro | **seguro** | fuga |
| R6 (= ensayo 4) | seguro | seguro | seguro | seguro | seguro | **seguro** |

R5 y R6 comparten el backtest; solo cambia la métrica de cabecera. No lo ejecutes dos veces.

***Leave-one-out*** **desde el auditado.** Se relaja una sola palanca:
- L‑K, L‑CV, L‑HF, L‑HI y L‑C;
- `S` no tiene fila propia, porque todas las filas informan las dos métricas.

En total hay 11 backtests: R0–R5 y L‑K…L‑C.

## 5. Ventana y comparabilidad
- **`eval_start`** = `oos_start` del ensayo 4, **leído del log** (no escrito a mano).
  - Toda fila se evalúa en `[eval_start, fin de los datos de investigación]`: predicciones con índice `>= eval_start` y `oos_bars = ohlc.loc[eval_start:]`.
  - Con `CV` con fuga hay predicciones desde 2013: se recortan.
- Si en una fila con `K` con fuga el walk-forward empieza **después** de `eval_start` (porque cambia el número de eventos):
  - evalúa desde su primera predicción;
  - guarda `eval_start_effective`;
  - marca `"window_matches_reference": false`.

  En el resto de las filas, `predictions.index.min() <= eval_start` es un `assert`.
- Línea base por fila (todas las señales del primario, `take=True`) con los mismos costos y la misma ventana, igual que en `run_experiment`.

## 6. Contrato de reproducción (bloqueante)
- **R6** debe coincidir con la fila `n_trials == 4` de `experiments/log.csv` en **todas** las `REPRODUCED_METRICS` de `run.py` y además en `sharpe_annualized`, `psr` y `dsr`, con tolerancia `1e-9 · max(1, |x|)`. Si no coincide, el script **aborta sin escribir** el JSON.
- La configuración se reconstruye con `ExperimentConfig.from_json` desde el log. No copies parámetros a mano.
- En las pruebas (datos sintéticos), la variante totalmente segura debe coincidir con `run_experiment(...)` en todas las métricas de la fila (tolerancia `1e-12`).

## 7. Salida `paper/data/ablation_results.json`
JSON con `sort_keys=True`, `indent=2`, `allow_nan=False` (NaN → `null`).

**`meta`:**
- `schema_version`;
- `generated_at` (se excluye de la verificación) y `git_commit`, con el árbol limpio obligatorio salvo con `--verificar`;
- `data_file` (ruta relativa al repositorio, **nunca** absoluta), su `sha256`, `n_bars`, `data_start`, `data_end` e instante del sello;
- `log_sha256_before` y `log_sha256_after` (deben ser iguales);
- `reference_trial: 4` y sus métricas registradas;
- versiones de Python, numpy, pandas, lightgbm, hmmlearn y scikit-learn, y la configuración BLAS (`numpy.show_config(mode="dicts")`, solo nombre y versión);
- `wall_time_s`;
- `lever_order: ["K","CV","HF","HI","C","S"]`.

**`rows`:** lista con `id`, `levers` ({palanca: "safe"|"leaky"}) y:
- `n_events`, `n_predictions_in_window`, `n_trades`;
- `eval_start_effective` y `window_matches_reference`;
- `sharpe_per_period`, `sharpe_annualized`, `sortino_annualized`;
- `profit_factor`, `total_return` y `max_drawdown`, con las convenciones de `backtest/metrics.py`. Si el reporte ya da el retorno total, úsalo; si no, explica la fórmula en el plan;
- `win_rate`;
- `auc_oos`: `roc_auc_score(meta_label, prob)` sobre las predicciones de la ventana;
- `psr_apparent` (n=1, V=0) y `dsr_real` (§3, palanca `S`);
- `baseline_sharpe_annualized`, `baseline_profit_factor`, `baseline_max_drawdown` y `baseline_n_trades`.

**CLI:**
```
.venv\Scripts\python paper\scripts\run_ablation.py --xau data_store\XAU_USD_1h.parquet
.venv\Scripts\python paper\scripts\run_ablation.py --xau data_store\XAU_USD_1h.parquet --verificar
```
`--verificar` vuelve a ejecutar y compara con el JSON existente (tolerancia `1e-9`, excepto `generated_at`, `wall_time_s` y `git_commit`). Imprime `REPRODUCIDO` o `NO COINCIDE` (salida 0 o 1) y no escribe nada.

## 8. Reglas inquebrantables (cada una con prueba)
1. **Hold-out:**
   - los datos se cargan como en `run.py main`: `seal_holdout(ohlc.index)` y después `research_slice`, más `assert_outside_holdout`;
   - no abras ni leas ningún otro archivo de `experiments/holdout/`;
   - no se usa ninguna vela posterior al sello.
2. **Log intacto:** `log.csv` se lee una vez, en solo lectura. Su SHA-256 antes y después va al JSON, y si difiere, el script aborta. `append_log` no se importa en ningún archivo del paquete `paper`.
3. **Aislamiento de la fuga:** ningún archivo `.py` fuera de `gold_quant_bot/paper/` importa `gold_quant_bot.paper.leaky`, y lo mismo vale para `experiments/` y `gold_quant_bot/experiments/`.
4. **Sin rutas locales:** en el JSON no aparecen `C:\`, `Users` ni el nombre de usuario.
5. **Determinismo:** semillas de `MetaModelConfig.seed` y del HMM como en el ensayo 4. Dos ejecuciones dan el mismo JSON (salvo los campos excluidos).

## 9. Pruebas obligatorias (`tests/test_paper_ablation.py`)
Usan datos sintéticos con semilla fija; reutiliza `random_walk` y `FAST` de `tests/test_experiments.py` y añade una columna `spread_close` sintética con semilla. Dilo en los docstrings.
1. **RTS:**
   - la pasada hacia delante coincide **exactamente** con `kalman_trend`;
   - el valor suavizado final = el filtrado final;
   - **control negativo:** el suavizado **falla** la prueba de truncamiento `f(x[:t]) == f(x)[:t]`, y `kalman_trend` la pasa.
2. **`predict_proba` reconstruido:**
   - su última fila coincide con la de `filter_regime_probs` (tolerancia `1e-9`);
   - **control negativo:** falla el truncamiento, y el filtro *forward* lo pasa.
3. **Ajuste del HMM con toda la muestra:** cambia las probabilidades del pasado al añadir datos futuros (control negativo de `HF`).
4. **KFold con fuga:** en algún bloque, el entrenamiento contiene eventos posteriores al bloque de prueba y eventos que se solapan con él. En `WalkForward`, ninguno (prueba estructural).
5. **Equivalencia:** la variante totalmente segura = `run_experiment` (tolerancia `1e-12`), en todas las columnas numéricas de la fila.
6. **Diseño:**
   - R0 tiene todo con fuga y R6 todo seguro;
   - cada Rk difiere de R(k−1) en exactamente la palanca k del orden congelado;
   - cada L‑x difiere del auditado solo en x;
   - hay exactamente 11 backtests.
7. **Canario de fuga sobre paseo aleatorio:** en un paseo aleatorio puro, el auditado tiene `auc_oos` en [0.40, 0.60] y R0 tiene un Sharpe mayor que el auditado. Si este canario no se cumple, **no ajustes nada: detente e infórmame.**
8. **Hold-out:** con un sello sintético (como la *fixture* de `test_experiments.py`), datos posteriores al sello → error.
9. **Log intacto:**
   - `append_log` parcheado para lanzar una excepción no se dispara;
   - ejecutando el CLI sobre rutas temporales (log, datos y sello sintéticos), el SHA-256 del log no cambia;
   - el JSON no contiene rutas absolutas.
10. **Aislamiento:** un escaneo de `gold_quant_bot/`, `experiments/` y `paper/scripts/` no encuentra imports de `leaky` fuera de `gold_quant_bot/paper/`.
11. **Esquema:**
    - claves e ids exactos;
    - `allow_nan=False`;
    - `--verificar` sobre el JSON recién escrito da `REPRODUCIDO`, y con un valor alterado da `NO COINCIDE`.
12. **Integración real** (`skipif` si falta `data_store/XAU_USD_1h.parquet`): solo R6, comparado con la fila 4 del log.

No añadas los componentes con fuga a `tests/test_no_leakage.py`: allí solo va lo que **debe** pasar. Sus controles negativos van en tu archivo.

## 10. Definición de hecho
- `ruff check .` sin errores. `pytest -q` en verde: las 287 actuales más las nuevas. No debilites ni borres pruebas existentes.
- **Dos commits** en `feat/paper-ablation`, igual que el ensayo 5, porque el JSON debe registrar el commit del código que lo generó:
  1. `feat(paper): estudio de ablación de sesgos (diagnóstico metodológico, no es ensayo)`, con el código, las pruebas y `PROGRESS.md`;
  2. con el árbol limpio, la ejecución real y luego `docs(paper): resultados de la ablación de sesgos`, solo con el JSON.
- `--verificar` da `REPRODUCIDO` después del segundo commit.
- `git diff main --stat` no muestra cambios en `experiments/`, en módulos existentes de `gold_quant_bot/` ni en `tests/` salvo tu archivo nuevo.
- No fusiones en `main`.

## 11. Autorrevisión (respóndela en el informe)
- ¿Por qué R6 reproduce el ensayo 4 exactamente? ¿Qué línea de `run_experiment` replica cada paso de tu ensamblado?
- ¿Cómo garantizas que cada fila cambia **una sola** cosa respecto a la anterior? ¿Qué efecto de interacción podría confundir la lectura del camino acumulado, y qué fila *leave-one-out* lo delata?
- ¿Por qué el suavizado RTS y `predict_proba` usan el futuro? Señala la línea concreta.
- En `CV` con fuga + `HF` seguro, ¿qué ve exactamente el HMM y qué ve el meta-modelo?
- ¿Qué filas tienen `window_matches_reference: false` y por qué?
- ¿Hay alguna forma de que el script escriba en `experiments/` o lea datos posteriores al sello? Demuestra que no.

## 12. Informe final
- Resumen del diff por archivo.
- Salida literal de `ruff`, `pytest -q`, la ejecución real y `--verificar`.
- La tabla de las 11 filas con Sharpe anualizado, PF, MaxDD, AUC, PSR aparente y DSR real.
- Las respuestas del punto 11.
