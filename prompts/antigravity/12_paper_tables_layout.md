# Tarea para Antigravity — Tablas compactas que caben en vertical

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/12_paper_tables_layout.md`.

---

## Contexto
El manuscrito ya compila en Overleaf con la clase `sn-jnl`. Cuatro tablas no caben en el ancho de la página: T01, T02, T04 y T10. Las tres que hoy van apaisadas (T01, T04 y T10) ocupan una página entera, y T01 y T02 se siguen cortando por la derecha. El autor decidió **rediseñarlas para que quepan en vertical con letra normal**, resumiendo o partiendo, sin páginas apaisadas.

Las reglas no cambian:
- toda cifra sale de `paper/metrics_summary.json`;
- las tablas se generan con `gold_quant_bot/paper/latex_tables.py`;
- las etiquetas legibles salen de `gold_quant_bot/paper/labels.py`.

Ninguna cifra de `metrics_summary.json` cambia. Solo cambia qué columnas se muestran y cómo.

## 0. Antes de escribir código
1. Lee completos `gold_quant_bot/paper/latex_tables.py`, `gold_quant_bot/paper/labels.py`, `tests/test_paper_metrics_summary.py`, las tablas actuales de `paper/tables/` y `paper/main.tex`. Esto último solo para entender cómo se insertan las tablas: **no lo modifiques**, lo ajusta el revisor.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-tables-layout
   ```
3. Entrega un **plan** con:
   - las columnas exactas de cada tabla nueva y la clave del JSON de cada una;
   - el ancho estimado de cada tabla según la regla del §2;
   - las pruebas.

   **Espera mi aprobación.**

## 1. Diseño acordado (no lo cambies sin preguntar)
### T01 `t01_safeguards_mutations.tex` → 4 columnas
| Columna | Contenido |
|---|---|
| Safeguard | Etiqueta legible (`SAFEGUARD_LABELS`). |
| Representative threat | **Una** amenaza: la del primer mutante de esa salvaguarda en el orden de `paper/mutations/catalogue.json`, tal cual (campo `threat`), con mayúscula inicial. |
| Detected | `killed/applicable`, por ejemplo `13/13`. |
| Equiv. | Número de mutantes equivalentes. |

- **Se eliminan** la columna "Modules" y la lista de amenazas con "etc.". Las rutas de los módulos pasan a una sección del README de replicación que genera el revisor; no las pongas en ninguna tabla.
- Se mantienen todas las salvaguardas y la fila **Total**.

### T02 `t02_data_sources.tex` → 5 columnas
| Columna | Contenido |
|---|---|
| Series | `XAU/USD (15m)`, `XAU/USD (1h)`, `XAU/USD (1d)` y `US ETFs (n)`. |
| Research window | `inicio – fin`, con fechas `AAAA-MM-DD` y un *en dash*. |
| Bars | En los ETF, sesiones. |
| Gaps | Huecos mayores que el umbral de `mt5_history`. En los ETF, `--`. |
| Longest gap (days) | Un decimal. En los ETF, `--`. |

- **Se eliminan** "Alignment / Source" y la coincidencia con Nasdaq. El revisor las pondrá en el pie de la tabla con macros.
- Si hace falta para ese pie, añade a `macros.tex` las macros que falten: el umbral de hueco en horas de 15m y 1h, y el de 1d. Reglas de nombre de siempre.

### T04 → se parte en dos archivos (y se **elimina** `t04_trials.tex`)
**`t04a_trials_registry.tex`** (métricas del registro, 10 columnas):
Trial | TF | Events | Trades | Sharpe | Sortino | PF | MaxDD | PSR | DSR

**`t04b_trials_recomputed.tex`** (recalculadas y línea base, 8 columnas):
Trial | AUC | CAGR | Calmar | Exec. cost (bps) | Gross/trade (bps) | Base Sharpe | Base MaxDD

- "Gross/trade (bps)" es `recomputed_metrics.gross_ret_mean_bps`.
- En el ensayo 5, las métricas que no existen son `--`, como ahora.

### T10 `t10_noise_floor.tex` → 7 columnas
Row | Sharpe mean $\pm$ SD | Sharpe signs | Sharpe dist. | AUC mean $\pm$ SD | AUC signs | AUC dist.

- "Signs" es `n_pos/n_neg` (`--` en R5 y R6); "dist." es `Yes`, `No` o `--`.
- **Se eliminan** las columnas de p-valor. El pie explicará la regla de las 18 de 20 semillas.
- Se mantiene la última fila del ensayo 4 registrado, en este formato: `R6 audited (trial 4)` | `registered` con el Sharpe registrado | `rank` con el rango | `--` | el resto `--`. Los valores siguen saliendo de `r6_distribution`.
- Medias con 3 decimales en Sharpe y 4 en AUC, como ahora.

No toques T03, T05a, T05b, T06, T07, T08 ni T09.

## 2. Regla de ancho (prueba obligatoria)
No podemos compilar con `sn-jnl` aquí. Usa esta aproximación como prueba:
- para cada tabla, **ancho estimado** = suma, por columna, de la longitud visible máxima de sus celdas (sin comandos LaTeX: `$-$` cuenta 1, `\%` cuenta 1, `$\pm$` cuenta 1) + 2 por cada columna;
- exige ancho estimado **≤ 100** en T01, T02, T04a, T04b y T10;
- informa del ancho estimado de **todas** las tablas en el informe final.

## 3. Pruebas
- Actualiza las pruebas de referencia y de trazabilidad de las tablas afectadas. Toda cifra de cada `.tex` debe seguir existiendo en `metrics_summary.json`.
- **T01:** la amenaza representativa es exactamente la del primer mutante de la salvaguarda en el catálogo, y los totales coinciden con `mutations.summary.totals`.
- **T04a y T04b:** juntas contienen todas las métricas que mostraba `t04_trials.tex`, sin perder ninguna.
- **Sin rastros de las columnas eliminadas:** `t04_trials.tex` ya no se genera, y ninguna tabla contiene "Modules", "Alignment" ni una columna de p-valor en T10.
- **Mutaciones:** aplica tú mismo estas dos, demuestra que cada una hace fallar una prueba y restaura después de cada una:
  - la amenaza representativa tomada del **último** mutante;
  - `Sharpe signs` con `n_neg/n_pos` invertido.

## 4. Definición de hecho
- `ruff check .` limpio y `pytest -q` en verde. `build_tables.py --verificar` da `REPRODUCIDO` después de regenerar.
- `metrics_summary.json` y las figuras **no cambian**: compruébalo con `git diff --stat`.
- **Commits** en `feat/paper-tables-layout`:
  1. `feat(paper): tablas compactas en vertical (T01, T02, T04a/b, T10)`, con el código y las pruebas;
  2. con el árbol limpio, `docs(paper): tablas regeneradas`.

  No fusiones.

## 5. Informe final
- El contenido de las cinco tablas nuevas.
- La tabla de anchos estimados de todas las tablas.
- Salida literal de `ruff`, `pytest -q` y `--verificar`.
- La lista de macros nuevas, si las hay.
