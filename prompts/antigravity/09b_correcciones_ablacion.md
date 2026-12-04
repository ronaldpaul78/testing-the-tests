# Correcciones al Bloque 1 (revisión de Claude Code)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/09b_correcciones_ablacion.md`.
> Rama: sigue en `feat/paper-ablation` (no crees otra).

---

Tu implementación del Bloque 1 **es correcta**. Lo que verificó el revisor:
- `--verificar` da `REPRODUCIDO`;
- R6 coincide con el ensayo 4 del log;
- `log.csv` está intacto;
- el RTS coincide con la solución por lotes del modelo gaussiano completo (error de 1e-12);
- `hmm_smooth_probs` coincide con un forward-backward independiente (error de 1e-11 en datos reales);
- las filas L-K, L-HF, L-HI y L-C, recalculadas por la ruta oficial `run_experiment` con los componentes inyectados, coinciden **exactamente** con tu JSON.

**Lo que falla son las pruebas.** De 10 mutaciones aplicadas a tu código, **6 no las detecta** `tests/test_paper_ablation.py`. Una prueba que no detecta el error que dice cubrir no sirve para un artículo que presume precisamente de eso.

| Mutación (no detectada) | Qué hace |
|---|---|
| `rts_usa_filtrado_siguiente` | En la recursión RTS usa `x_filt[t+1]` en lugar de `x_smooth[t+1]` |
| `rts_ganancia_transpuesta` | Ganancia RTS sin `F` |
| `dist_atr_con_nivel_filtrado` | Rompe la fórmula de `kf_dist_atr` con fuga |
| `cv_fuga_hf_seguro_ve_futuro` | Con `CV` con fuga y `HF` seguro, el HMM se ajusta con toda la serie |
| `r6_siempre_ok` | `verify_r6_reproduction` devuelve siempre `True` |
| `costo_fuga_ignorado` | La palanca `C` con fuga elimina igualmente `spread_close` |

Tus pruebas actuales solo comprueban que el componente con fuga **difiere** del seguro, no que sea **el correcto**.

## Pruebas que debes añadir (en `tests/test_paper_ablation.py`)
1. **RTS exacto.** En una serie de 200 a 300 puntos con semilla fija:
   - calcula la media posterior exacta resolviendo el sistema normal del modelo gaussiano completo (prior `x0 ~ N([y0,0], diag(r,1))`, transición `F, Q`, observaciones `y1..yn`);
   - exige `max |RTS − lotes| < 1e-8` con dos pares `(q, r)`, incluido `(1e-8, 1e-6)`, que es el del ensayo 4;
   - añade una variante con NaN en mitad de la serie: en esas filas no hay término de observación.
2. **`kf_dist_atr` con fuga.** `build_ablation_features(..., kalman_leaky=True)` debe cumplir:
   - `kf_dist_atr == (log_close − rts.kf_level) / (atr / close)` y `kf_velocity == rts.kf_velocity`, ambos con `check_exact`;
   - el resto de columnas, idénticas a `build_features`.

   Con `kalman_leaky=False`, la salida debe ser idéntica a `build_features`.
3. **`CV` con fuga + `HF` seguro solo ve el pasado del bloque.** Altera los retornos `>= test_start` (por ejemplo, multiplícalos por 10). El `RegimeModel` ajustado y las probabilidades de las filas `< test_start` (inferencia con el filtro) deben quedar **idénticos** con `check_exact`.
4. **El verificador rechaza.** `verify_r6_reproduction` debe devolver `False` en cada caso siguiente, y el mensaje debe nombrar la métrica:
   - una fila con cada una de las 12 métricas comprobadas alterada en `2e-9 · max(1,|x|)`;
   - NaN frente a un número.

   Con la fila exacta devuelve `True`, y con NaN frente a NaN también.
5. **La palanca `C` con fuga usa `spread_close`.** Con datos sintéticos cuyo `spread_close` difiere del `CostModel`:
   - la fila L-C debe ser **igual** a `run_experiment(data, replace(FAST, use_data_spread=True))` (tolerancia `1e-12`) y distinta de la auditada;
   - si los datos no tienen `spread_close`, error.
6. **Equivalencia por la ruta oficial** de L-K, L-HF y L-HI, en datos sintéticos y tolerancia `1e-12`, con `monkeypatch` y sin modificar ningún módulo de `gold_quant_bot`:

   | Fila | Inyección en `run_experiment` |
   |---|---|
   | L-K | `gold_quant_bot.features.pipeline.kalman_trend` sustituido por `kalman_rts_trend` |
   | L-HF | `gold_quant_bot.experiments.run.regime_fold_features` sustituido por una fábrica que ajusta una vez con toda la serie y aplica el filtro |
   | L-HI | `gold_quant_bot.models.meta_model.filter_regime_probs` sustituido por `hmm_smooth_probs` |

   (Así es como el revisor verificó tus filas reales.)

## Reglas
- **No cambies** `leaky.py`, `ablation.py` ni `run_ablation.py` salvo que una prueba nueva destape un error real. Si ocurre, **detente e infórmame** antes de tocar nada.
- `paper/data/ablation_results.json` **no debe cambiar**. Después de tus commits, `run_ablation.py --verificar` debe seguir dando `REPRODUCIDO`.
- **Mutaciones:**
  - aplica tú mismo las 6 mutaciones de la tabla, de una en una, y demuestra que cada una hace fallar al menos una prueba;
  - restaura el archivo después de cada una;
  - cuidado con los finales de línea: comprueba `git status` limpio al terminar.
- `ruff check .` limpio y `pytest -q` en verde (las 298 actuales más las nuevas).
- **Un commit:** `test(paper): pruebas de exactitud de los componentes con fuga y de la ruta oficial (revisión)`. No fusiones.

## Informe final
- La tabla de las 6 mutaciones, con la prueba que detecta cada una.
- Salida literal de `ruff`, `pytest -q` y `--verificar`.
