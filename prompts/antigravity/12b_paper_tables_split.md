# Tarea para Antigravity — Partir las tablas de carry y del ensayo 5 y ajustar la de sensibilidad

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/12b_paper_tables_split.md`.

---

## Contexto
Tras el prompt `12`, casi todas las tablas caben en el ancho de página con la clase `sn-jnl`. Tres se siguen saliendo del margen: T03 (*carry* de CFD), T05a (métricas del ensayo 5) y T05b (criterios del ensayo 5). T06 (sensibilidad) se sale ligeramente.

Ocurre sobre todo en la versión en español (`main_esp.tex`): el paquete de idioma español añade un espacio fino antes de cada `%`, lo que ensancha las columnas con porcentajes. El autor decidió **partir T03, T05a y T05b en dos tablas cada una** y **recortar T06**.

Las reglas no cambian:
- toda cifra sale de `paper/metrics_summary.json`;
- las etiquetas legibles salen de `labels.py`;
- ninguna cifra del JSON cambia.

No toques `paper/main.tex` ni `paper/main_esp.tex`: los ajusta el revisor.

## 0. Antes de escribir código
1. Lee `gold_quant_bot/paper/latex_tables.py`, `paper/scripts/build_tables.py`, `tests/test_paper_metrics_summary.py` y las tablas actuales `t03`, `t05a`, `t05b` y `t06`.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-tables-split
   ```
3. Entrega un **plan** con:
   - las columnas exactas de cada tabla nueva y su clave del JSON;
   - el ancho estimado de cada una;
   - las pruebas.

   **Espera mi aprobación.**

## 1. Diseño acordado
### T03 → dos archivos (se **elimina** `t03_cfd_carry.tex`)
- **`t03a_cfd_spreads.tex`**: `Asset class` | `N` | `Spread (bps), median [min, max]`. Una fila por clase más la fila total `All`.
- **`t03b_cfd_swaps.tex`**: `Asset class` | `Long swap (\%/yr), median [min, max]` | `Short swap (\%/yr), median [min, max]`. Mismas filas.
- La fecha de la foto **sale de la tabla**: el revisor la pone en el pie con `\CarrySnapshotDate`. La fila total se llama `All`, no `All (snapshot …)`.

### T05a → dos archivos (se **elimina** `t05a_trial5_metrics.tex`)
- **`t05a_trial5_returns.tex`**: `Scenario` | `Portfolio` | `Sharpe` | `Sortino` | `CAGR` | `Total return`.
- **`t05b_trial5_risk.tex`**: `Scenario` | `Portfolio` | `MaxDD` | `Calmar` | `PSR` | `DSR`.
- Mismas filas que hoy: base y conservador × estrategia, siempre larga y pasiva.

### T05b → dos archivos por escenario (se **elimina** `t05b_trial5_criteria.tex`)
- **`t05c_trial5_criteria_base.tex`**: `Criterion` | `Threshold` | `Value` | `Result`, con los criterios del escenario base.
- **`t05d_trial5_criteria_conservative.tex`**: las mismas columnas, con el escenario conservador.
- Los umbrales (`Threshold`) **se calculan por escenario**: el de MaxDD y el de Calmar dependen de la línea base de cada escenario. Hoy la tabla muestra un único umbral; comprueba en `metrics_summary.json` (`checks[*].threshold_num`) que cada archivo use el suyo. Si en algún criterio difieren, que se vea.

### T06 `t06_trial5_sensitivity.tex` → se recorta
- Elimina la columna `Cons. Drop`: está vacía (`--`) en todas las filas, porque con un Sharpe canónico ≤ 0 la caída no se define.
- No cambies nada más.

## 2. Regla de ancho
Usa la misma regla que en el prompt `12`. Exige ancho estimado **≤ 90** en las seis tablas nuevas y en T06, para dejar margen al espacio que el español añade antes de `%`. Informa del ancho de **todas** las tablas.

## 3. Pruebas
- Actualiza las pruebas de referencia y de trazabilidad: toda cifra de cada `.tex` existe en el JSON.
- **Sin pérdidas:**
  - T03a ∪ T03b contienen todas las cifras de la T03 anterior;
  - T05a ∪ T05b (las nuevas) contienen todas las métricas de la antigua `t05a_trial5_metrics.tex`;
  - T05c ∪ T05d contienen todos los valores, umbrales y resultados de la antigua `t05b_trial5_criteria.tex`.
- **Archivos obsoletos:** `t03_cfd_carry.tex`, `t05a_trial5_metrics.tex` y `t05b_trial5_criteria.tex` dejan de generarse, se borran al regenerar y `--verificar` falla si existen (amplía `LEGACY_TABLE_FILES`).
- **T06:** no contiene `Cons. Drop`.
- **Mutaciones:** aplica tú mismo estas dos, demuestra que cada una hace fallar una prueba y restaura después de cada una:
  - en T05d, usar los umbrales del escenario base;
  - en T03b, intercambiar las columnas de largo y corto.

## 4. Definición de hecho
- `ruff check .` limpio y `pytest -q` en verde. `build_tables.py --verificar` da `REPRODUCIDO`.
- `metrics_summary.json`, las macros y las figuras **no cambian** (`git diff --stat`).
- **Commits** en `feat/paper-tables-split`:
  1. `feat(paper): carry y ensayo 5 en tablas partidas, sensibilidad sin columna vacía`;
  2. con el árbol limpio, `docs(paper): tablas regeneradas`.

  No fusiones.

## 5. Informe final
- El contenido de las tablas nuevas y de T06.
- La tabla de anchos estimados.
- Salida literal de `ruff`, `pytest -q` y `--verificar`.
