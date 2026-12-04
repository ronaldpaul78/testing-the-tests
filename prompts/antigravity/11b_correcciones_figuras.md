# Correcciones al Bloque 3 (revisión de Claude Code)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/11b_correcciones_figuras.md`.
> Rama: sigue en `feat/paper-figures` (no crees otra).

---

Tu Bloque 3 **es correcto en datos y en pruebas**. Lo que verificó el revisor:
- 372 pruebas en verde;
- `--verificar` de figuras y tablas da `REPRODUCIDO`;
- fuentes TrueType incrustadas, sin Type 3;
- las curvas de F4 terminan en los retornos totales del reporte, y sus drawdowns máximos coinciden;
- 5 de 5 mutaciones aplicables detectadas.

Lo que falta es **contenido y presentación**, que es lo que verán los revisores de la revista.

## 1. Error de contenido en F3 (obligatorio)
- El eje x de F3(b) dice **"Out-of-sample single-feature AUC"**. Es falso: el diagnóstico se calculó en la **ventana de entrenamiento** del ensayo 4 (2013–2018), precisamente para no tocar el periodo fuera de muestra. Cámbialo a `Single-feature AUC, training window (95% bootstrap CI)`.
- Busca cualquier otro texto de las figuras que diga *out-of-sample* y compruébalo contra la fuente. En F2 sí es correcto: la ablación se evalúa en la ventana fuera de muestra del ensayo 4.

## 2. Solapamiento en F3 (obligatorio)
La etiqueta del eje derecho de F3(a), "Lo–MacKinlay z-statistic", se superpone a la etiqueta `sess_new_york` del panel (b).
- Separa los paneles (`wspace`, o posiciones explícitas con `GridSpec`) hasta que no haya ninguna intersección.
- Añade una prueba: para cada figura, las cajas de texto de las etiquetas de ejes y de marcas de paneles distintos no se intersecan (`Text.get_window_extent()` con el *renderer* del canvas).

## 3. Etiquetas legibles en lugar de identificadores internos (obligatorio)
Las figuras usan nombres del código que un lector no entiende: `data_forensics: 2/2`, `sealed_holdout`, `SEAL.json`, `log.csv`, `fwd HMM`, `block OOS P(take)`, `sess_overlap` o `kf_velocity`. La tabla T01 tiene el mismo problema (`ablation\_correctness`) y T07 probablemente también.

- Crea **un único módulo de etiquetas**, `gold_quant_bot/paper/labels.py`, con dos diccionarios en inglés: `SAFEGUARD_LABELS` (id → etiqueta) y `FEATURE_LABELS` (id → etiqueta). Úsalos en **F1, F3, T01 y T07**, para que figura y tabla digan exactamente lo mismo. Ejemplos de estilo (ajústalos):

  | Salvaguardas | Features |
  |---|---|
  | `data_forensics` → "Data forensics" | `kf_velocity` → "Kalman velocity" |
  | `sealed_holdout` → "Sealed hold-out" | `kf_zscore` → "Kalman innovation z-score" |
  | `forward_only_hmm` → "Forward-only HMM" | `kf_dist_atr` → "Distance to Kalman level (ATR)" |
  | `purged_cv` → "Purged validation" | `hurst_500` → "Hurst exponent (500 bars)" |
  | `truncation_invariance` → "Truncation invariance" | `mom_4` / `mom_16` → "Momentum, 4 / 16 bars" |
  | `realistic_costs` → "Realistic costs" | `atr_pct` → "ATR (% of price)" |
  | `trial_registry_dsr` → "Trial registry and DSR" | `log_ret` → "Log return" |
  | | `sess_london` / `sess_new_york` / `sess_overlap` → "London / New York / overlap session" |
  | | `rollover` → "Rollover hour" |

- **Una prueba** comprueba que todo id que aparece en los datos tiene etiqueta (sin valor por defecto silencioso), y que ninguna figura ni tabla muestra un identificador con guion bajo.
- **En F1:**
  - nada de nombres de archivo: "SEAL.json seal" → "sealed hold-out", "Append-only log.csv" → "append-only trial registry";
  - "fwd HMM" → "forward-only HMM";
  - "block OOS P(take)" → "P(profitable) per walk-forward block".
- **En F3(a):** "RW bounds" → "random-walk bounds" (sin abreviaturas no definidas).

## 4. Tipografía matemática coherente (obligatorio)
F1 y F3 incrustan DejaVu Sans para las fórmulas y Arial para el texto. Configura mathtext con la misma familia del texto (`mathtext.fontset = "custom"`, con `mathtext.rm/it/bf` apuntando a la fuente elegida), para que cada PDF use **una sola familia**. Una prueba lo comprueba sobre los `/BaseFont` del PDF.

## 5. Reglas
- No cambies los datos ni la lógica de cálculo de figuras y tablas. Las cifras de `metrics_summary.json` **no cambian**: solo etiquetas y maquetación.
- Regenera figuras, tablas y macros con el árbol limpio. Los `--verificar` de figuras, tablas y métricas deben dar `REPRODUCIDO`.
- `ruff check .` limpio y `pytest -q` en verde.
- **Commits:**
  1. `fix(paper): etiquetas legibles compartidas, F3 sin solapamiento ni rótulo erróneo, mathtext coherente`, con el código y las pruebas;
  2. `docs(paper): figuras y tablas regeneradas`, con el árbol limpio.

  No fusiones.

## 6. Informe final
- Miniaturas de F1 y F3 regeneradas.
- Las dos tablas de etiquetas.
- Salida literal de `ruff`, `pytest -q` y los tres `--verificar`.
