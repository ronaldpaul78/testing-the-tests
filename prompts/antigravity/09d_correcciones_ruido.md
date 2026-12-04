# Correcciones al Bloque 1c (revisión de Claude Code)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/09d_correcciones_ruido.md`.
> Rama: sigue en `feat/paper-ablation-noise` (no crees otra).

---

Tu implementación del Bloque 1c **es correcta**. Lo que verificó el revisor:
- `ruff` limpio y 317 pruebas en verde;
- `--verificar` del Bloque 1 da `REPRODUCIDO`;
- la semilla 0 coincide con `ablation_results.json`;
- el resumen completo, recalculado de forma independiente con `scipy.stats.binomtest` y NumPy (`ddof=1`, cuantiles lineales), coincide con tu JSON en las 12 filas × 2 métricas;
- `n_events` y `n_predictions_in_window` son constantes entre semillas.

Pero **4 de 11 mutaciones no las detecta** `tests/test_paper_noise_floor.py`:

| Mutación (no detectada) | Qué hace |
|---|---|
| `std_ddof0` | `np.std(arr)` en lugar de `ddof=1` en `summarize_series` |
| `delta_invertida` | Δ = R6 − X en lugar de X − R6 en `summarize_noise_floor` |
| `cuantil_nearest` | `QUANTILE_METHOD = "nearest"` |
| `r5_sin_control` | Elimina el `ValueError` si R5 ≠ R6 |

## Pruebas que debes añadir
1. **`summarize_series` con valores calculados a mano.** Con `[1.0, 2.0, …, 20.0]`:
   - `mean = 10.5`;
   - `std = sqrt(35)` (`ddof=1`);
   - `q05 = 1.95`, `q50 = 10.5` y `q95 = 19.05` (interpolación lineal);
   - `min = 1` y `max = 20`.

   Comparación exacta o con `1e-12`, **con los números escritos en la prueba**, no recalculados con NumPy dentro de ella.
2. **Signo de Δ.** Construye `runs` sintéticos (sin backtest) para las 12 filas × 3 semillas, con `sharpe_annualized` de R0 = R6 + 1 en todas las semillas. Exige para R0:
   - `delta.mean == +1`;
   - `n_pos == 3`, `n_neg == 0`.

   Y el caso contrario (R0 = R6 − 1) da `n_neg == 3`.
3. **Control de R5.** Con `runs` donde R5 difiere de R6 en una semilla, `summarize_noise_floor` lanza `ValueError`.
4. **Método de cuantil** registrado en `meta.quantile_method == "linear"`, y un caso donde `linear` y `nearest` difieren (el del punto 1 sirve).

## Reglas
- No cambies `noise_floor.py` ni `run_ablation_noise.py` salvo que una prueba destape un error real. Si ocurre, **detente e infórmame**.
- Los JSON de los Bloques 1 y 1c **no cambian**.
- Aplica las 4 mutaciones de la tabla, de una en una, y demuestra que cada una hace fallar al menos una prueba. Restaura el archivo después de cada una y comprueba que `git status` queda limpio, con atención a los finales de línea.
- `ruff check .` limpio y `pytest -q` en verde.
- **Un commit:** `test(paper): pruebas de exactitud del resumen de la referencia de ruido (revisión)`. No fusiones.

## Informe final
- La tabla de las 4 mutaciones, con la prueba que detecta cada una.
- Salida literal de `ruff` y `pytest -q`.
