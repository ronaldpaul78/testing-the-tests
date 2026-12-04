# Tarea para Antigravity — Métricas de rendimiento y Deflated Sharpe

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/04_metrics.md`.

---

Eres un Quantitative Developer senior. Tus dos tareas anteriores pasaron la revisión. En la última, el revisor encontró que una excepción imprevista podía tumbar el bot: ten presente ese tipo de casos. Este módulo es el **juez** de todo el proyecto: si una métrica está mal, todas las decisiones posteriores (qué experimento se fusiona y cuándo se pasa a dinero real) estarán mal. El revisor (Claude Code) va a recalcular a mano cada fórmula.

## 0. Antes de escribir código
1. Lee completos `SPEC.md` (sobre todo §6), `AGENTS.md`, `PROGRESS.md` y `gold_quant_bot/models/labeling.py` (la columna `ret` de sus etiquetas es el log-retorno por operación).
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/metrics
   .venv\Scripts\python -m pip install -e ".[dev,broker,models,report]"
   ```
3. Entrega un **plan de implementación** (artefacto) con: archivos, firmas públicas con tipos, la fórmula exacta de cada métrica (en LaTeX o texto) con su referencia, cómo anualizas y la lista de pruebas. **Espera mi aprobación.**

## 1. Alcance
Tarea de `PROGRESS.md`: *"`backtest/metrics.py`: Sharpe, Sortino, Profit Factor, Max Drawdown, Deflated Sharpe; reporte HTML/PNG."*

Archivos: `gold_quant_bot/backtest/__init__.py`, `gold_quant_bot/backtest/metrics.py`, `gold_quant_bot/backtest/report.py`, `tests/test_metrics.py`, `PROGRESS.md`. Nada más sin justificarlo.

## 2. Requisitos

### 2.1 Entradas
- **Retornos por vela:** `pd.Series` de **log-retornos** de la cartera, indexada en UTC. Las velas sin posición valen 0, no NaN.
- **Retornos por operación:** `pd.Series` de log-retornos netos por operación, indexada por la hora de salida.
- Validación estricta: índice `DatetimeIndex` UTC, ordenado y sin duplicados. Cualquier NaN o infinito → `ValueError` con un mensaje claro. **Nunca** devuelvas una métrica calculada en silencio sobre datos rotos.

### 2.2 Anualización (sin suponer calendarios)
- El oro no cotiza 252×96 velas al año: hay fines de semana, pausas diarias y festivos. Calcula `periods_per_year` **a partir de los datos**: número de observaciones dividido entre los años transcurridos (`(último − primero) / 365.25 días`). Permite pasarlo explícitamente como parámetro.
- Si el periodo es menor de 30 días, lanza un aviso (`warnings.warn`) de que la anualización no es fiable.

### 2.3 Métricas (todas con docstring con la fórmula)
- **Sharpe** anualizado y por periodo, con tasa libre de riesgo opcional (por periodo, por defecto 0) y desviación muestral (`ddof=1`).
- **Sortino:** desviación a la baja con objetivo 0, calculada como `sqrt(mean(min(r, 0)²))` sobre **todas** las observaciones (no solo las negativas). Documenta por qué.
- **Profit Factor** sobre operaciones: ganancias brutas / |pérdidas brutas|, en **retorno simple** (`exp(r) − 1`), no en log. Sin operaciones → NaN. Sin pérdidas → `inf`, y el resultado incluye un indicador `no_losses=True`.
- **Max Drawdown** sobre la curva de equity (`exp(cumsum(r))`, empezando en 1.0): magnitud en fracción, fecha del pico, fecha del valle, fecha de recuperación (`None` si no se recuperó) y duración en tiempo.
- **Calmar** (CAGR / |MaxDD|), **CAGR**, **win rate**, **expectancy** por operación, **número de operaciones** y **exposición** (fracción de velas con retorno ≠ 0).
- **Probabilistic Sharpe Ratio** y **Deflated Sharpe Ratio** (Bailey y López de Prado, 2012 y 2014), sobre el Sharpe **por periodo, no anualizado**:
  - `PSR(SR*) = Φ( (ŜR − SR*)·√(T−1) / √(1 − γ₃·ŜR + (γ₄−1)/4 · ŜR²) )`, con γ₃ = asimetría y γ₄ = curtosis **no en exceso** (normal = 3).
  - `SR₀ = √V[ŜR_n] · ( (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )`, con γ = constante de Euler-Mascheroni.
  - `DSR = PSR(SR₀)`.
  - Entradas del DSR: el número de ensayos `N` y la varianza de los Sharpe de todos los ensayos (saldrán de `experiments/log.csv`). Con `N = 1`, `SR₀ = 0` y `DSR = PSR(0)`, documentado.
  - Usa **solo la biblioteca estándar** para Φ y Φ⁻¹ (`statistics.NormalDist`). No añadas `scipy`.
  - Si el denominador de la raíz es ≤ 0 (asimetría extrema), lanza `ValueError` en lugar de devolver basura.
- Un `@dataclass(frozen=True) PerformanceReport` con todas las métricas y un método `to_dict()` serializable a JSON (sin `inf` crudos: usa `None` más un indicador). Lo usará `experiments/log.csv`.

### 2.4 Casos degenerados (cada uno con prueba)
- Retornos todos iguales (varianza 0) → Sharpe, Sortino y PSR = NaN, **nunca** `inf` ni un `ZeroDivisionError`.
- Sin retornos negativos → Sortino = `inf` con indicador, no un error.
- Serie vacía o de 1 elemento → `ValueError`.

### 2.5 Reporte (`report.py`)
- `save_report(report, equity, path_html, path_png)`:
  - PNG con la curva de equity y el drawdown en dos paneles con eje temporal compartido.
  - HTML **autocontenido** (el PNG incrustado en base64, sin enlaces externos) con la tabla de métricas.
- Backend de matplotlib `Agg` (sin pantalla; tiene que funcionar en Docker).
- Escritura atómica, igual que en `oanda_history.py`.

## 3. Pruebas obligatorias (`tests/test_metrics.py`)
1. Sharpe y Sortino contra un cálculo hecho a mano con 6–10 retornos concretos escritos en la prueba (no generados).
2. Anualización: datos sintéticos de 2 años con huecos de fin de semana → `periods_per_year` correcto, y Sharpe anualizado = por periodo × √`periods_per_year`.
3. Max Drawdown en una curva construida a mano, con pico, valle, recuperación y duración exactos; y otra curva que no se recupera.
4. Profit Factor en retorno simple frente a log (demuestra con números que difieren) y los casos sin pérdidas y sin operaciones.
5. PSR: valor calculado a mano para un ejemplo concreto. Monotonía: el DSR baja al aumentar N y al aumentar V[SR]. Con N = 1, DSR = PSR(0).
6. Asimetría negativa: con el mismo Sharpe, una serie con colas izquierdas tiene un PSR menor que una simétrica.
7. Todos los casos degenerados de 2.4 y la validación de entradas de 2.1.
8. `to_dict()` se serializa con `json.dumps` sin errores ni `inf`.
9. El reporte crea un HTML que contiene la imagen en base64 y no contiene `http`, y un PNG válido (empieza por la firma PNG).

## 4. Definición de hecho
- `ruff check .` sin errores; `pytest -q` todo en verde (las 116 actuales y las nuevas). No modifiques pruebas existentes.
- **Un commit** en `feat/metrics`: `feat(backtest): métricas de rendimiento, PSR/DSR y reporte HTML`. No fusiones en `main`.

## 5. Autorrevisión (respóndela en el informe)
- ¿Por qué el DSR usa el Sharpe por periodo y no el anualizado? ¿Qué pasaría si se mezclaran?
- ¿Por qué Profit Factor en retorno simple y no en log?
- ¿Qué devuelve cada métrica con varianza cero y por qué no puede ser `inf`?
- ¿Qué ocurre con la anualización si la serie tiene un hueco de una semana sin datos?
- ¿Alguna fórmula que no pudiste verificar contra un valor de referencia independiente?

## 6. Informe final
Resumen del diff por archivo, salida literal de `ruff` y `pytest -q`, y las respuestas del punto 5.
