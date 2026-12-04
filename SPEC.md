# SPEC.md — BOT DE TRADING ALGORÍTMICO CUANTITATIVO PARA ORO (XAU/USD)

## 1. ROL Y OBJETIVO
Actúa como un Ingeniero de Software Senior y Quantitative Developer especializado en trading algorítmico en Python. Tu objetivo es diseñar, programar, probar y dejar listo para despliegue 24/7 en la nube un bot de trading para **XAU/USD (Oro)** que explote ventajas estadísticas reales (Filtro de Kalman, relación dinámica con DXY, detección de régimen de mercado y filtrado por sesiones), bajo rigor matemático estricto y **cero fuga de datos (data leakage)**.

## 2. CONFIGURACIÓN Y RESTRICCIONES TÉCNICAS
- **Activo principal:** XAU/USD.
- **Activos auxiliares:** Índice Dólar (DXY) y opcionalmente Bono EE. UU. 10 años (US10Y).
  - **DXY sintético obligatorio:** OANDA no cotiza el DXY. Se calcula con la fórmula oficial de ICE a partir de EUR/USD, USD/JPY, GBP/USD, USD/CAD, USD/SEK y USD/CHF, **idéntica en backtest y en vivo**:
    `DXY = 50.14348112 · EURUSD^-0.576 · USDJPY^0.136 · GBPUSD^-0.119 · USDCAD^0.091 · USDSEK^0.042 · USDCHF^0.036`.
  - Verificar antes de la Fase 4 que la cuenta OANDA del país del usuario permite operar XAU/USD.
- **Temporalidad:** `15m` (configurable a `1h`).
- **Fuente de datos históricos (Backtest):** NO depender únicamente de `yfinance` para `15m` (limitado a 60 días). Implementar un cargador modular que soporte:
  1. Archivos locales Parquet/CSV (ej. históricos de Dukascopy o exportados del bróker).
  2. API histórica del bróker principal.
- **Bróker / API de ejecución (Patrón Adapter):**
  - Adaptador principal para Linux/Docker 24/7: **OANDA API (REST/Streaming)**.
  - Adaptador secundario opcional (solo ejecución local en Windows): **MetaTrader 5**.
- **Modo obligatorio por defecto:** `PAPER_TRADING = True` (Cuenta Demo / Practice). El sistema debe impedir operar en real si falta confirmación explícita en `.env`.
- **Gestión de riesgo:**
  - Riesgo máximo por operación: `1.0%` del equity actual.
  - Kill Switch diario: `3.0%` de pérdida máxima diaria (cierra posiciones y bloquea nuevas entradas hasta el **cierre de día del bróker: 17:00 America/New_York**, que en UTC es 21:00 en verano y 22:00 en invierno). El "día de trading" se define siempre con esa frontera.

## 3. REGLAS MATEMÁTICAS Y ANTI-LEAKAGE (INQUEBRANTABLES)
1. **Alineación temporal:** Todas las series deben indexarse en **UTC estricto**. Prohibido usar `bfill()` o interpolación hacia atrás. Solo se permite `ffill()` con un límite máximo de velas (`limit=2`) para datos auxiliares.
2. **Filtro de Kalman (`features/kalman.py`):** Usar exclusivamente **filtering** (estimación recursiva paso a paso usando solo información hasta $t$). **Prohibido usar smoothing** (que utiliza datos futuros).
3. **Detección de régimen (`models/regime.py`):** El modelo HMM (`hmmlearn`) debe entrenarse **únicamente dentro de cada ventana in-sample** del Walk-Forward y predecir estados en *out-of-sample* sin reajustar parámetros con datos futuros.
   - En *out-of-sample* el estado se obtiene por **filtrado forward** (probabilidad del estado en $t$ dada la información hasta $t$), **nunca con Viterbi/`predict()` sobre la secuencia completa**, que usa observaciones futuras.
   - **Orden canónico de estados:** tras cada entrenamiento, los estados se reordenan por volatilidad media ascendente, para que "estado 0" signifique lo mismo en todas las ventanas.
   - El exponente de Hurst se calcula sobre una ventana móvil que termina en $t$.
4. **Triple Barrera y Meta-Labeling (`models/labeling.py`, `models/meta_model.py`):**
   - Aplicar *Purged K-Fold* o *Walk-Forward Validation* con *embargo* temporal para evitar solapamiento de etiquetas entre *train* y *test*.
   - Las etiquetas miran al futuro **por definición**: solo se usan como objetivo de entrenamiento, nunca como feature. La purga elimina del *train* toda muestra cuyo intervalo `[t_entrada, t_salida]` se solape con el *test*, y el embargo es **≥ el horizonte máximo de la barrera vertical**.
5. **Calendario de noticias (`data/news_filter.py`):**
   - Para backtest: leer desde un CSV histórico estructurado de eventos de alto impacto (CPI, NFP, FOMC).
   - Para ejecución en vivo: consumir un feed JSON/API con caché local y manejo de fallos (fail-safe).
   - **Fail-safe = fail-closed:** si el feed no responde y la caché tiene más de 24 h, el bot **no abre posiciones nuevas** y envía una alerta.
6. **Costos reales en backtest (`backtest/engine.py`):** Simular obligatoriamente spread variable (ensanchado durante el rollover, la hora que sigue a las 17:00 America/New_York), comisiones y slippage.
7. **Horario con zona horaria:** sesiones (Londres, Nueva York, solapamiento) y rollover se calculan con `zoneinfo` (`Europe/London`, `America/New_York`), nunca con horas UTC fijas, porque el horario de verano las desplaza una hora.
8. **Ejecución sin look-ahead:** una señal calculada con la vela que cierra en $t$ solo puede ejecutarse al **open de la vela siguiente** (más spread y slippage). Prohibido ejecutar al close de la misma vela que generó la señal.

## 4. ARQUITECTURA MODULAR
Los módulos viven dentro del paquete Python `gold_quant_bot/` (se importan como `gold_quant_bot.features.kalman`, etc.), para no chocar con paquetes genéricos como `config` o `data`. Los archivos de control, `tests/`, Docker y `pyproject.toml` están en la raíz del repositorio.
```text
(raíz del repositorio)
├── SPEC.md                  # Este documento (contrato de arquitectura)
├── AGENTS.md                # Reglas de desarrollo y verificación para los agentes IA
├── CLAUDE.md / GEMINI.md    # Solo remiten a AGENTS.md
├── PROGRESS.md              # Hoja de ruta viva (tareas completadas y pendientes)
├── experiments/log.csv      # Registro de experimentos (ver sección 6)
├── gold_quant_bot/
├── config/
│   ├── settings.py          # Configuración tipada con Pydantic desde .env
│   └── .env.example
├── data/
│   ├── fetcher.py           # Carga histórica (Parquet/CSV/API) y streaming en vivo
│   ├── synchronizer.py      # Alineación estricta UTC sin backward-fill
│   └── news_filter.py       # Bloqueo de noticias macro (CPI, NFP, Fed)
├── features/
│   ├── kalman.py            # Kalman 1D (tendencia/velocidad) y 2D (regresión XAU-DXY)
│   ├── sessions.py          # Sesiones Londres/NY, solapamiento, codificación cíclica y rollover
│   └── volatility.py        # ATR y retornos logarítmicos
├── models/
│   ├── regime.py            # HMM (solo in-sample) + Exponente de Hurst
│   ├── labeling.py          # Triple Barrier Method
│   ├── meta_model.py        # Meta-Labeling (LightGBM/XGBoost) + Walk-Forward con embargo
│   └── retrain.py           # Pipeline de reentrenamiento programado
├── backtest/
│   ├── engine.py            # Simulador out-of-sample (spread variable, comisiones, slippage)
│   └── metrics.py           # Sharpe, Sortino, Profit Factor, Max Drawdown, reporte HTML/PNG
├── execution/
│   ├── broker_base.py       # Interfaz abstracta (Adapter)
│   ├── broker_oanda.py      # Implementación OANDA (compatible con Linux/Docker)
│   ├── broker_mt5.py        # Implementación MT5 (opcional Windows)
│   ├── risk_manager.py      # Lotaje dinámico por ATR, SL/TP, Trailing Stop y Kill Switch
│   └── live_runner.py       # Bucle en tiempo real sincronizado al cierre de vela
├── monitoring/
│   ├── logger.py            # Registro estructurado en SQLite (señales, latencia, slippage)
│   └── notifier.py          # Alertas por Telegram/Webhook
│   (fin de gold_quant_bot/)
├── tests/
│   ├── test_no_leakage.py   # Prueba de truncamiento: f(df[:t]) == f(df)[:t]
│   ├── test_risk.py         # Verificación de lotaje y disparo del Kill Switch
│   └── test_backtest.py     # Verificación de costos y ejecución sin look-ahead
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml           # Dependencias, configuración de pytest y ruff
```

## 5. CRITERIOS DE ACEPTACIÓN (DEFINITION OF DONE)
Ninguna fase se considera terminada si no cumple:

* Código con `type hints` completos y sin errores de linting (`ruff check .`).
* Todas las pruebas unitarias pasan en verde (`pytest -q`).
* La prueba `test_no_leakage.py` confirma que truncar el dataset en cualquier instante $t$ produce exactamente los mismos features y señales en $t$ que procesar el dataset completo.
  - Se aplica a **features y señales**, con los modelos ya entrenados y congelados. No se aplica a las etiquetas de Triple Barrera (que son futuras por definición, ver regla 3.4).
  - Todo módulo nuevo que produzca features o señales debe añadirse a esta prueba.

## 6. PROTOCOLO DE EVALUACIÓN Y EVOLUCIÓN (ANTI-SOBREAJUSTE)
1. **Hold-out final sellado:** los últimos 12 meses de datos disponibles se reservan en `experiments/holdout/` (ignorado por git). Ningún agente ni experimento los usa. Solo se evalúan **una vez**, antes de pasar a dinero real.
2. **Registro de todos los ensayos:** cada backtest añade una fila a `experiments/log.csv`: fecha, rama/commit, hipótesis, parámetros, Sharpe, Sortino, Profit Factor, Max Drawdown, número de operaciones (todos out-of-sample del walk-forward), y el número acumulado de ensayos.
3. **Sharpe deflactado:** una mejora solo se acepta si el *Deflated Sharpe Ratio* (Bailey y López de Prado), que tiene en cuenta el número de ensayos, sigue siendo > 0.95.
4. **Línea base obligatoria:** toda estrategia se compara con una referencia simple (por ejemplo, cruce de medias o comprar y mantener) que pague los mismos costos.
5. **Una hipótesis por ciclo:** cada experimento cambia una sola cosa, en su propia rama `exp/<nombre>`.