# Tarea para Antigravity — Bloque 2 del artículo: suite de mutaciones, métricas y tablas LaTeX

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/10_paper_metrics_tables.md`.

---

Este bloque produce **todas las cifras del manuscrito**. La regla del artículo es absoluta: **ningún número se escribe a mano**. Cada celda de cada tabla y cada número citado en el texto sale de `paper/metrics_summary.json`, y ese JSON sale de scripts deterministas sobre los artefactos del repositorio. El revisor (Claude Code) recalculará de forma independiente una muestra de celdas, mutará tu código y buscará cualquier cifra que no pueda rastrear hasta su fuente.

## 0. Antes de escribir código
1. Lee completos:
   - `paper/PLAN_PAPER.md` (§3 y §4: inventario de tablas y huecos) y `paper/mutations/catalogue.json`;
   - `gold_quant_bot/experiments/run.py`, `experiments/ensayo5_tsmom_etf.py`, `experiments/diagnostico_2013_2018.py`, `experiments/auditoria_multiactivo_mt5.py` y `experiments/auditoria_etfs.py`;
   - `paper/scripts/run_ablation.py`, `paper/scripts/run_ablation_noise.py` y `experiments/holdout.py`.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-metrics
   ```
3. Entrega un **plan de implementación** con:
   - firmas;
   - el esquema exacto de `metrics_summary.json` y de `mutation_results.json`;
   - la lista de tablas y macros;
   - cómo aíslas los mutantes;
   - el tiempo estimado de cada ejecución real.

   **Espera mi aprobación.**

## 1. Reglas inquebrantables
1. **Hold-out:** todo archivo de datos de mercado se lee con `seal_holdout` + `research_slice` antes de calcular **cualquier** estadística (número de velas, fechas, huecos, todo). Ninguna cifra puede depender de una vela posterior al sello. Una prueba lo garantiza.
2. **No es un ensayo:**
   - nada escribe en `experiments/log.csv`;
   - el SHA-256 del log se comprueba antes y después;
   - nunca se llama a `main()` de `ensayo5_tsmom_etf.py`, que se niega a registrar dos veces: se importan sus funciones (`load_data`, `run_all`, …).
3. **Reproducir antes de extraer:** las métricas nuevas de los ensayos 1–4 (AUC, CAGR, Calmar, …) se obtienen re-ejecutando la configuración registrada con `run_experiment` y `prior_log` = los ensayos anteriores, **sin registrar**.
   - Antes de aceptar ninguna cifra nueva, las 9 `REPRODUCED_METRICS` deben coincidir con el log (tolerancia `1e-9`); si no, se aborta sin escribir.
   - Lo mismo para el ensayo 5: Sharpe, Sortino, MaxDD, PSR, DSR y la línea base contra la fila 5 del log.
4. **Sin transcripción:** prohibido copiar cifras de los `.md` de `experiments/`. Los `.md` solo se usan para contrastar en las pruebas, si quieres; la fuente es siempre el código o un CSV/JSON.
5. **Módulos congelados:** no toques `broker_mt5.py`, `live_runner.py` ni monitoreo, ni el comportamiento de ningún módulo de `gold_quant_bot/` fuera de `gold_quant_bot/paper/`. Única excepción permitida: §4.3.
6. **Sin rutas locales:** en ningún archivo generado aparecen `C:\`, `Users`, el nombre de usuario ni correos.

## 2. Parte A — Suite de mutaciones (`paper/data/mutation_results.json`)
**Archivos:**
- `gold_quant_bot/paper/mutation_suite.py` (lógica);
- `paper/scripts/run_mutation_suite.py` (CLI: `--jobs N`, `--only <id>…`, `--verificar`);
- `tests/test_paper_mutation_suite.py`.

**Entrada:** `paper/mutations/catalogue.json`. **No lo modifiques.** Si un mutante te parece mal definido, dilo en el informe.

**Aislamiento:**
- **Nunca** modifiques archivos del árbol de trabajo. Cada mutante se aplica en una **copia temporal** del repositorio, con `gold_quant_bot/`, `tests/`, `paper/`, `experiments/`, `pyproject.toml` y los `conftest`; **sin** `data_store/`, `.venv/` ni `experiments/holdout/`. Las pruebas de integración que necesitan datos se omiten solas.
- Normaliza los finales de línea a `\n` antes de buscar el patrón; cada `old` debe aparecer **exactamente una vez**.
- `pytest` se ejecuta en la copia con `cwd` y `PYTHONPATH` apuntando a ella, con `-x -q -p no:cacheprovider` y las pruebas de `tests` del mutante.
- **Guarda de importación:** antes del primer mutante, comprueba en un subproceso dentro de la copia que `gold_quant_bot.__file__` está **dentro de la copia**. El paquete está instalado en modo editable y podría importarse el original. Si no lo está, aborta.
- **Línea base:** sin mutar, las pruebas de cada archivo de `tests` del catálogo deben pasar en la copia. Si alguna falla, aborta: un mutante "detectado" no significaría nada.

**Estados posibles:** `killed`, `survived`, `not_applicable` (patrón no encontrado o repetido), `timeout` (más de 30 min) y `error` (fallo de recolección). Un mutante `expected: "equivalent"` que sobrevive cuenta como `equivalent_confirmed`; no es un fallo.

**Salida** (`sort_keys`, `indent=2`):
- `meta`: commit, SHA-256 del catálogo, versiones y `wall_time_s`;
- por mutante: id, módulo, salvaguarda, origen, estado, primera prueba que falla (nodeid) y duración;
- agregados por módulo, por salvaguarda y por origen (total, killed, survived, equivalent).

**`--verificar`** compara los estados y las pruebas que fallan (no las duraciones).

**Pruebas mínimas:**
1. Paquete de juguete en `tmp_path` con un catálogo de 4 mutantes (uno detectado, uno superviviente, uno no aplicable y uno equivalente). Comprueba los estados correctos y que los archivos originales quedan **idénticos byte a byte**, finales de línea incluidos.
2. La guarda de importación aborta si el paquete importado no es la copia.
3. Una línea base que falla aborta la suite.
4. `--jobs 1` y `--jobs 2` dan el mismo JSON (salvo campos efímeros).
5. Esquema y `--verificar`: `REPRODUCIDO` y `NO COINCIDE`.

**Ejecución real** con `--jobs 4`. Hay mutantes cuyas pruebas tardan varios minutos (las del Bloque 1c). **Informa del resultado tal cual**:
- un mutante superviviente es un hallazgo y no se "arregla" en este bloque;
- lo resolverá el revisor.

## 3. Parte B — Extractor de métricas (`paper/metrics_summary.json`)
**Archivos:**
- `gold_quant_bot/paper/metrics_summary.py` (funciones puras por sección);
- `paper/scripts/build_metrics_summary.py` (CLI con `--verificar`);
- `tests/test_paper_metrics_summary.py`.

**Secciones obligatorias.** Cada una lleva `source`: archivos, SHA-256 y commit.
1. **`trials`** (1–5):
   - todas las columnas numéricas del log, más la configuración clave (temporalidad, barreras, CUSUM, costos);
   - para los ensayos 1–4, columnas recalculadas por re-ejecución:
     - `auc_oos` (`roc_auc_score(meta_label, prob)` sobre las predicciones fuera de muestra);
     - `cagr`, `calmar` y `total_return`, con las convenciones de `backtest/metrics.py`;
     - `mean_cost_per_trade`, si el DataFrame de operaciones expone retorno bruto y neto. Si no lo expone, **detente y pregunta**; no lo aproximes.
   - Datos: ensayos 1–3 con `data_store/XAU_USD_15m.parquet` y ensayo 4 con `XAU_USD_1h.parquet`, como en `experiments/preparacion_ensayo5.md`.
2. **`trial5`:** con `run_all`, por escenario (base y conservador) y para la estrategia y las dos líneas base:
   - Sharpe, Sortino, CAGR, retorno total, MaxDD, Calmar, PSR y DSR;
   - los 8 criterios (valor, umbral y si se cumplen);
   - las 8 perturbaciones de sensibilidad;
   - los retornos por año;
   - los costos acumulados (negociación, préstamo y distribuciones);
   - la exposición bruta media, el número de operaciones y de decisiones, y la fracción del tiempo en largo.

   Además, `paper/data/trial5_curves.csv` con el índice UTC y el valor de la cartera de la estrategia (base y conservador), siempre larga y 1/N, por sesión, para la figura F4.
3. **`diagnostic`:** VR y z de Lo–MacKinlay (7 horizontes), AUC y IC de cada feature, aciertos por lado, sesión y tercil, y margen bruto frente a costo. Requiere §4.3.
4. **`data_audit`:** por cada parquet de XAU (15m, 1h y 1d), **tras `research_slice`**:
   - número de velas, inicio y fin;
   - número de huecos mayores que el umbral de `mt5_history` y el hueco más largo, con fechas;
   - las constantes de época de `mt5_history` (`SERVER_RULE_SWITCH` y los desfases).
5. **`cfd_carry`:** desde `auditoria_multiactivo_mt5.csv`:
   - por clase, número de símbolos y mediana y rango de `spread_bps`, `swap_largo_anual` y `swap_corto_anual`;
   - **fecha de la foto** = fecha del commit que añadió el CSV (`git log`), dicha explícitamente como foto de una sola fecha.
6. **`etf_audit`:** desde `auditoria_etfs.csv`, `_correlaciones.csv`, `_granularidad.csv` y `auditoria_etfs_manifest.json`: tasas de coincidencia Yahoo–Nasdaq, correlaciones y granularidad.
7. **`ablation`** y **`noise_floor`:** las filas y el resumen de los dos JSON del Bloque 1, verificando su SHA-256.
8. **`mutations`:** los agregados de `mutation_results.json`.

## 4. Parte C — Tablas LaTeX y macros
### 4.1 Tablas
`gold_quant_bot/paper/latex_tables.py` y `paper/scripts/build_tables.py` leen **solo** `metrics_summary.json` y escriben `paper/tables/*.tex`:
- `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), sin líneas verticales;
- un archivo por tabla, **solo el entorno `tabular`**: el `table`, el `\caption` y el `\label` los pone el manuscrito;
- cabecera en comentario con la clave del JSON de la que sale cada columna.

| Archivo | Contenido (`PLAN_PAPER.md` §3) |
|---|---|
| `t01_safeguards_mutations.tex` | Salvaguarda, amenaza, módulo y mutantes (detectados / total, equivalentes aparte) |
| `t02_data_sources.tex` | Series, ventanas, número de velas, huecos y épocas |
| `t03_cfd_carry.tex` | *Carry* por clase |
| `t04_trials.tex` | Ensayos 1–5 |
| `t05_trial5.tex` | Ensayo 5, base y conservador, frente a las dos líneas base, más criterios |
| `t06_trial5_sensitivity.tex` | Sensibilidad |
| `t07_diagnostic.tex` | VR y AUC por feature |
| `t08_ablation_path.tex` | Ablación, camino acumulado |
| `t09_ablation_loo.tex` | Ablación, *leave-one-out* |
| `t10_noise_floor.tex` | Media ± desviación, n_pos/n_neg y p |

**Formato:**
- inglés;
- signo menos `$-$`;
- porcentajes con `\%`;
- decimales fijos por columna (decláralos en el plan);
- escapa `_`, `%`, `&` y `#`;
- NaN se escribe como `--`.

### 4.2 Macros
`paper/tables/macros.tex`: un `\newcommand` por cada escalar que el texto vaya a citar. Mínimo:
- Sharpe, DSR y AUC de cada ensayo;
- Sharpe medio, desviación, rango y percentil del ensayo 4 en la referencia de ruido;
- DSR máximo entre semillas;
- Sharpe de R0, L-K y R6;
- total de mutantes detectados;
- fecha de la foto de *carry*;
- umbral del DSR.

Nombres solo con letras (`\TrialFourSharpe`), únicos y generados a partir de la clave del JSON con una regla documentada. Una prueba verifica la regex `^\\[A-Za-z]+$` y la unicidad.

### 4.3 Excepción permitida: refactorizar el diagnóstico
`experiments/diagnostico_2013_2018.py` es código suelto al nivel del módulo. Conviértelo en funciones (`run_diagnostic(ohlc) -> dict` y `main()`) **sin cambiar su salida**:
- antes de tocarlo, guarda su salida estándar real como referencia;
- después, la salida debe ser **idéntica byte a byte**;
- conserva el orden de las llamadas al generador aleatorio del bootstrap (`default_rng(0)`).

Una prueba con datos reales (`skipif` si faltan) lo comprueba contra la referencia guardada en `tests/fixtures/`.

## 5. Pruebas obligatorias (además de las de la Parte A)
1. **Hold-out:** el extractor, con datos sintéticos que se extienden más allá de un sello sintético, no usa ninguna vela posterior. El número de velas y la fecha final coinciden con los del `research_slice`.
2. **Contrato de reproducción:** si el log se altera en una de las 9 métricas, el extractor aborta sin escribir. Lo mismo con la fila 5.
3. **Log intacto:** el SHA-256 no cambia; `append_log` no se importa (amplía el escaneo AST existente); `ensayo5_tsmom_etf.main` nunca se llama (`monkeypatch` que lanza una excepción).
4. **Tablas:**
   - con un `metrics_summary.json` sintético pequeño, cada `.tex` coincide con una salida de referencia;
   - llaves equilibradas;
   - cero `nan`, `None` o `inf` en el texto;
   - caracteres especiales escapados;
   - solo reglas `booktabs`.
5. **Macros:** regex, unicidad y que cada macro tiene un valor numérico o de fecha.
6. **Trazabilidad:** cada número que aparece en cada `.tex` existe en `metrics_summary.json` (tras aplicar el formato). Una prueba extrae todos los números de las tablas y los busca.
7. **Determinismo:** dos ejecuciones dan el mismo JSON (salvo campos efímeros), y `--verificar` funciona.

## 6. Definición de hecho
- `ruff check .` sin errores. `pytest -q` en verde: las 320 actuales más las nuevas. Los `--verificar` de los Bloques 1 y 1c siguen dando `REPRODUCIDO`.
- **Commits** en `feat/paper-metrics`:
  1. `feat(paper): suite de mutaciones del catálogo`, con el código y las pruebas;
  2. con el árbol limpio, la ejecución real, y luego `docs(paper): resultados de la suite de mutaciones`;
  3. `feat(paper): extractor de métricas y tablas LaTeX`, con el código, las pruebas y la refactorización del diagnóstico;
  4. con el árbol limpio, `docs(paper): metrics_summary, tablas y macros`, con el JSON, el CSV de curvas, las tablas y las macros.
- No fusiones en `main`.

## 7. Autorrevisión (respóndela en el informe)
- ¿Cómo garantizas que ningún mutante toca el árbol de trabajo y que se importa la copia mutada?
- ¿Qué mutantes sobrevivieron? No los arregles: lista cada uno con su módulo.
- ¿Qué cifra de `metrics_summary.json` **no** procede de re-ejecutar código, sino de un CSV o JSON? Enuméralas con su fuente.
- ¿Hay alguna cifra que dependa de datos posteriores al sello? Demuestra que no.
- ¿Qué tolerancia usaste en cada contraste y por qué?

## 8. Informe final
- Resumen del diff.
- Salida literal de `ruff`, `pytest -q`, las ejecuciones reales y los `--verificar`.
- La tabla de mutantes por módulo (detectados / supervivientes / equivalentes).
- La lista de tablas y macros generadas.
- Las respuestas del §7.
