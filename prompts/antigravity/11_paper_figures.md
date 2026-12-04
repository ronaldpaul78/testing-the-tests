# Tarea para Antigravity — Bloque 3 del artículo: figuras vectoriales

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/11_paper_figures.md`.
> **Versión 2** (2026-11-30): tipografía sin serifa, salida EPS y PNG a 600 DPI, y accesibilidad, según la guía de autores de *Computational Management Science*. Si ya empezaste con la versión 1, aplica estos cambios en el §1.

---

Las figuras siguen la misma regla que las tablas: **ningún número se escribe a mano**. Cada punto, barra, etiqueta numérica o anotación sale de:
- `paper/metrics_summary.json`;
- `paper/data/ablation_noise_floor.json`;
- `paper/data/trial5_curves.csv`.

El revisor comparará los datos dibujados con esas fuentes, abrirá los PDF y mutará tu código.

## 0. Antes de escribir código
1. Lee completos:
   - `paper/PLAN_PAPER.md` (§3, figuras F1–F4);
   - `paper/metrics_summary.json` (secciones `diagnostic`, `ablation`, `noise_floor` y `mutations`);
   - `paper/data/ablation_noise_floor.json`, `paper/data/trial5_curves.csv` y `gold_quant_bot/paper/latex_tables.py` (reutiliza su lectura del JSON; no la dupliques).
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/paper-figures
   ```
3. Entrega un **plan de implementación** con un boceto de cada figura (ejes, paneles, leyenda y qué clave del JSON alimenta cada elemento), las pruebas y cómo garantizas salidas deterministas. **Espera mi aprobación.**

## 1. Estilo común (un solo módulo de estilo)
- **Paleta Okabe–Ito**, apta para daltonismo, definida **una sola vez**. El color nunca es el único canal: usa también marcadores o tipos de línea distintos.
- **Tipografía sin serifa única.** La guía de la revista recomienda Helvetica o Arial para la rotulación: usa `"Arial"` si está disponible en el sistema y, si no, `"DejaVu Sans"` (incluida en matplotlib), con `mathtext.fontset = "dejavusans"`. Tamaño base de 8 pt, sin bajar de 7 pt en ningún texto; la guía pide 8–12 pt a tamaño final y poca variación entre textos. Líneas de al menos 0.3 pt.
- **Accesibilidad (guía de la revista):** el pie de figura no debe depender del color; usa patrones o marcadores además del color, y un contraste del texto de al menos 4.5:1.
- **Tamaños Springer:**
  - una columna: 84 mm de ancho;
  - doble columna: 174 mm.

  Declara el de cada figura en el plan.
- **Salidas:** `paper/figures/fNN_nombre.pdf` (vectorial, para LaTeX), `.eps` (vectorial; es el formato preferido por la revista, con las fuentes incrustadas) y `.png` a 600 DPI (la guía pide 600 DPI para combinaciones de líneas y texto).
- **Determinismo:**
  - `pdf.fonttype = 42` (fuentes TrueType incrustadas, sin Type 3);
  - metadatos sin fecha (`metadata={"CreationDate": None, "ModDate": None}` en PDF; `{"Software": None}` en PNG);
  - `svg.hashsalt` fijo si usas SVG.

  Dos ejecuciones deben dar PDF **idénticos byte a byte**.
- **Etiquetas:** en inglés, el signo menos tipográfico (el de matplotlib por defecto) y sin títulos dentro de la figura (el pie lo pone el manuscrito). Las etiquetas de panel van como "(a)", "(b)".

## 2. Las cuatro figuras
### F1 — `f01_pipeline.pdf` (doble columna): arquitectura anti-fuga
Diagrama de cajas y flechas dibujado con matplotlib (`FancyBboxPatch`, `FancyArrowPatch`), sin imágenes externas. Etapas:
1. Datos (MT5, ETF) y sello del hold-out;
2. features causales (Kalman filtrado, HMM *forward-only*, sesiones con `zoneinfo`);
3. eventos CUSUM;
4. Triple Barrera;
5. walk-forward purgado con embargo;
6. meta-modelo;
7. backtest con ejecución en la apertura siguiente y costos;
8. registro de ensayos y DSR.

Bajo cada etapa, una etiqueta con la salvaguarda y su recuento de mutantes **detectados / aplicables**, tomado de `mutations.summary.by_safeguard`. Excluye `ablation_correctness`, `noise_floor_correctness` y `risk_controls`, que no son parte del pipeline de evaluación; la exclusión va en una constante documentada.

Una banda lateral indica "truncation test f(X[:t]) = f(X)[:t] applied to every feature" con el recuento de `truncation_invariance`.

### F2 — `f02_ablation.pdf` (doble columna): degradación con referencia de ruido
Dos paneles:
- **(a) Sharpe anualizado.** Por fila, en el orden R0…R6 y luego L-K…L-C, separados visualmente:
  - un punto con el valor de la semilla 0 (Bloque 1);
  - una barra horizontal del 5 % al 95 % de las 20 semillas (`summary[id].sharpe_annualized.metric.q05/q95`);
  - un marcador con la media.

  R0 y L-K (≈ 7–8) aplastarían al resto: usa un **eje partido** (dos subejes con marcas de corte) o, si lo justificas en el plan, una escala `symlog` con el umbral declarado.
- **(b) AUC fuera de muestra.** Igual, con una línea vertical en 0.5.

En ambos paneles, las filas **distinguibles del ruido** (`distinguishable == true`) llevan marcador relleno y las no distinguibles, hueco. Leyenda con los dos estilos. R6 resaltado como referencia.

### F3 — `f03_diagnostic.pdf` (doble columna): diagnóstico intradía 2013–2018
- **(a) Ratio de varianzas.** VR(k) frente a k (2–96 h, eje x logarítmico), con una línea en 1 y una banda o marcas de ±1.96 en z: dibuja el z de cada horizonte en un eje secundario o como etiqueta; decide y justifícalo.
- **(b) AUC por feature.** Las 12 features ordenadas por AUC, con su IC 95 % por bootstrap como barra de error y una línea en 0.5. Las features cuyo IC excluye 0.5 (`significant == true`) se distinguen con marcador.

### F4 — `f04_trial5.pdf` (doble columna): ensayo 5
- **(a) Valor de la cartera** (eje y logarítmico) en el escenario base, desde `trial5_curves.csv`: TSMOM, siempre larga con control de volatilidad y pasiva 1/N; y TSMOM conservador en línea discontinua.
- **(b) Drawdown** de las mismas curvas, calculado en tu código como `valor / máximo acumulado − 1`, causal.

Una prueba comprueba que el drawdown máximo de cada curva coincide con el MaxDD de `metrics_summary.json` (tolerancia `1e-9`).

## 3. Archivos
- `gold_quant_bot/paper/figures.py`: funciones puras `build_fNN(data) -> matplotlib.figure.Figure` más un `style` común. Cada una devuelve también un dict con **los datos exactos dibujados**, para poder probarlos.
- `paper/scripts/build_figures.py`: el CLI. Genera las 4 figuras (PDF y PNG); con `--verificar`, regenera en una carpeta temporal y compara los PDF byte a byte y los PNG píxel a píxel.
- `tests/test_paper_figures.py`.
- `paper/figures/*.pdf` y `*.png`.
- `PROGRESS.md`.

No modifiques nada fuera de `gold_quant_bot/paper/`, `paper/` y tus pruebas.

## 4. Pruebas obligatorias
1. **Trazabilidad:** para cada figura, los datos devueltos (puntos, barras, curvas y recuentos) son **iguales** a los de las fuentes, en el mismo orden. En F2 incluye los 12 ids, los q05/q95 y las banderas de distinguible; en F3, los 7 horizontes y las 12 features; en F4, las curvas completas.
2. **F1:** cada recuento de la figura coincide con `by_safeguard`, y la lista de salvaguardas excluidas es exactamente la documentada.
3. **F4:** el MaxDD de cada curva calculado en tu código coincide con `metrics_summary.json`.
4. **PDF:**
   - las fuentes están incrustadas y no hay ninguna Type 3 (inspecciona el PDF con `pypdf` si ya está instalado; si no, busca `/FontFile2` y la ausencia de `/Type3` en los bytes);
   - el tamaño de página corresponde al ancho declarado (±1 mm).
5. **Determinismo:** dos ejecuciones dan PDF idénticos byte a byte, y `--verificar` da `REPRODUCIDO` y `NO COINCIDE` si se altera un dato.
6. **Paleta:** todos los colores usados pertenecen a la paleta Okabe–Ito (inspecciona los artistas de cada figura).
7. **Sin texto prohibido:** en los PDF no aparecen `nan`, `None`, rutas locales ni nombres de usuario.

## 5. Definición de hecho
- `ruff check .` sin errores. `pytest -q` en verde: las 342 actuales más las nuevas.
- **Commits** en `feat/paper-figures`:
  1. `feat(paper): figuras vectoriales del artículo`, con el código y las pruebas;
  2. con el árbol limpio, `docs(paper): figuras F1–F4`, con los PDF y PNG.
- No fusiones.

## 6. Autorrevisión (respóndela en el informe)
- ¿Qué elemento de cada figura no procede directamente de un JSON o CSV (por ejemplo, el texto de F1)? Enuméralos.
- ¿Cómo garantizas que el eje partido o el `symlog` de F2 no distorsionan la lectura? ¿Dónde está la marca de corte?
- ¿Qué cambiarías si la revista exigiera escala de grises?

## 7. Informe final
- Resumen del diff.
- Salida literal de `ruff`, `pytest -q` y `--verificar`.
- Una miniatura PNG de cada figura y las respuestas del §6.
