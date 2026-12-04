# Correcciones al Bloque 2 (revisión de Claude Code)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/10b_correcciones_metricas.md`.
> Rama: sigue en `feat/paper-metrics` (no crees otra). El revisor ya añadió en esta rama los cambios del §0.

---

Tu Bloque 2 **es correcto**. Lo que verificó el revisor:
- 333 pruebas en verde;
- `--verificar` de métricas y tablas da `REPRODUCIDO`;
- 96/97 mutantes del catálogo detectados, más el equivalente documentado;
- recálculo independiente: AUC de los ensayos 3 y 4, *carry* por clase y curvas del ensayo 5, todos exactos;
- sin rutas locales.

Quedan las correcciones de abajo. **El usuario decidió declarar, no rehacer**, el problema del límite del hold-out (§2.3): los ensayos registrados y los Bloques 1 y 1c **no se tocan**.

## 0. Cambios que ya hizo el revisor en esta rama (no los modifiques)
1. **`backtest/engine.py`:** nueva columna por operación `cost_execution`, el déficit de ejecución (spread + slippage) en log-retorno. Es el retorno de la misma operación a precio medio (apertura de entrada; a la salida, el equivalente medio del precio de cotización) menos `gross_ret`. No cambia ninguna otra columna; los 5 ensayos se reproducen igual.
2. **`experiments/holdout.py`:** `research_slice(data, seal, bar=...)`. Sin `bar` mantiene el comportamiento registrado (filtra por apertura). Con `bar` es estricto: solo admite velas que **cierran** a más tardar en el sello.
3. **`paper/mutations/catalogue.json`:** 99 mutantes (2 nuevos para los cambios anteriores).

## 1. Pruebas para los 3 mutantes de tu código que sobrevivieron
| Mutante (no detectado) | Prueba que falta |
|---|---|
| `sliced = research_slice(df_full, seal)` → `sliced = df_full` en la auditoría de datos | Con un parquet sintético que se extiende más allá de un sello sintético, `n_bars_total`, `end` y los huecos de la auditoría deben corresponder **solo** a las velas anteriores al sello (valores escritos en la prueba). |
| `sliced = research_slice(ohlc_1h, seal)` → `sliced = ohlc_1h` en el diagnóstico | Con `monkeypatch` sobre `run_diagnostic`, registra el índice recibido y exige `max < holdout_start`. |
| `if expected_sha != abl_sha:` → `if False:` | Si el SHA-256 de `ablation_results.json` no coincide con el registrado en el JSON de ruido, el extractor aborta sin escribir. |

## 2. Contenido nuevo en `metrics_summary.json` y en las tablas
### 2.1 Costo de ejecución por operación (ensayos 1–4)
Con la nueva columna `cost_execution`, añade en `recomputed_metrics`:
- `cost_execution_mean` y `cost_execution_median`, en log-retorno **y** en puntos básicos (×1e4);
- `cost_execution_total` (suma en la ventana fuera de muestra);
- `gross_ret_mean`, el retorno bruto medio por operación, para poder decir qué fracción del margen se come el costo;
- lo mismo para la línea base (todas las señales del primario).

Elimina `mean_cost_per_trade` y su nota. En T04, la columna `MeanCost` pasa a mostrar `cost_execution_mean` en bps. En el ensayo 5 queda `--`, porque ese motor es otro y sus costos ya están en T05.

### 2.2 Macros con signo menos tipográfico
Los valores negativos de `macros.tex` usan hoy un guion (`-0.425`). Cámbialos a `$-$0.425`, igual que las tablas, y añade una prueba: **ningún** valor de macro empieza por `-`.

### 2.3 Sección `holdout_boundary` (declaración del límite del sello)
Sección nueva, generada por código:
1. Por cada parquet de XAU (15m, 1h y 1d), con la duración de vela de cada temporalidad:
   - la última vela de `research_slice(…)` (modo por defecto), su hora de cierre (`índice + duración`), los **minutos posteriores al sello** que contiene y cuántas velas cruzan el sello;
   - la última vela del modo estricto `research_slice(…, bar=…)`.
2. Para los ETF del ensayo 5: la hora de cierre de la última sesión usada (16:00 de Nueva York de esa fecha, con `zoneinfo`), que debe quedar **antes** del sello.
3. **Impacto en el ensayo 4:** re-ejecuta su configuración registrada con `research_slice(…, bar="1h")` y `prior_log` = ensayos 1–3, **sin registrar**. Informa lado a lado, para las 10 métricas del contrato, el valor del log y el valor estricto, con su diferencia.

   Es un diagnóstico: no sustituye al ensayo registrado y así lo dice el campo `note`.
4. **Macros:**
   - `\HoldoutBoundaryMinutesOneHour` (minutos posteriores al sello en la vela de 1h);
   - `\TrialFourStrictSharpe` y `\TrialFourStrictDsr`;
   - `\TrialFourSharpeDelta` (diferencia en notación científica con `$-$`/`$\times 10^{…}$`, o como prefieras, pero sin guion).

Datos de referencia que el revisor midió a mano y que tu resultado debe reproducir:
- se quita **1 vela** de 1h (2025-11-27 19:00);
- n_trades sigue en **198**;
- Sharpe anualizado 0.1161149 → **0.1161157**;
- DSR 0.290596 → **0.290599**.

### 2.4 Tabla T05 dividida en dos
`t05_trial5.tex` mezcla métricas y criterios con cabeceras dobles. Sustitúyela por:
- `t05a_trial5_metrics.tex`: escenario × cartera con Sharpe, Sortino, CAGR, retorno total, MaxDD, Calmar, PSR y DSR;
- `t05b_trial5_criteria.tex`: criterio, umbral y valor y resultado en el escenario base y en el conservador.

Actualiza las pruebas de referencia y de trazabilidad.

## 3. Regeneración
Como el motor y el catálogo cambiaron, hay que regenerarlo todo con el árbol limpio:
1. **Suite de mutaciones completa** (99 mutantes, `--jobs 4`). Resultado esperado: 98 detectados y 1 equivalente. Si alguno sobrevive, **no lo arregles**: infórmalo.
2. `metrics_summary.json`, `trial5_curves.csv`, tablas y macros.
3. `--verificar` de las tres CLI, y de los Bloques 1 y 1c (deben seguir dando `REPRODUCIDO`).

## 4. Reglas
- No cambies `engine.py`, `holdout.py`, el catálogo ni ningún módulo fuera de `gold_quant_bot/paper/`, `paper/` y `tests/test_paper_*`. Si crees que hace falta, **detente y pregunta**.
- **Mutaciones:** aplica tú mismo las 3 mutaciones del §1 y estas dos:
  - el signo `$-$` de las macros sustituido por `-`;
  - `cost_execution_mean` calculado con `gross_ret`.

  Demuestra que cada una hace fallar una prueba. Restaura después de cada una y comprueba que `git status` queda limpio, con atención a los finales de línea.
- `ruff check .` limpio y `pytest -q` en verde.
- **Commits:**
  1. `fix(paper): pruebas de hold-out y SHA, costo de ejecución, límite del sello, macros y T05`, con el código y las pruebas;
  2. con el árbol limpio, la suite de mutaciones, y luego `docs(paper): resultados de la suite de mutaciones (99)`;
  3. `docs(paper): metrics_summary, tablas y macros regenerados`.

  No fusiones.

## 5. Informe final
- La tabla de las 5 mutaciones del §4, con la prueba que detecta cada una.
- Salida literal de `ruff`, `pytest -q`, la suite y los cinco `--verificar`.
- La sección `holdout_boundary` completa.
- El costo de ejecución medio por ensayo, en bps.
