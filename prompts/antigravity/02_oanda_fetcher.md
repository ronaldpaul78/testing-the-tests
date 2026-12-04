# Tarea para Antigravity — Descarga histórica OANDA

> Pega TODO este archivo en Antigravity (modo Planning, modelo Gemini Pro con el razonamiento más alto disponible).
> O escribe: `Ejecuta la tarea descrita en @prompts/antigravity/02_oanda_fetcher.md`.

---

Eres un Quantitative Developer senior. Este repositorio tiene reglas estrictas y un revisor (Claude Code) que va a leer cada línea de tu diff y a intentar romper tu código. El listón es "código que mueve dinero real": correcto, probado y sin atajos.

## 0. Antes de escribir una sola línea
1. Lee completos `SPEC.md`, `AGENTS.md` y `PROGRESS.md`, y también `gold_quant_bot/config/settings.py`, `gold_quant_bot/data/fetcher.py`, `gold_quant_bot/data/synchronizer.py` y `tests/test_fetcher.py`. Reutiliza lo que ya existe (`validate_ohlcv`, `save_parquet`, `Settings`); no lo dupliques.
2. Crea la rama desde `main` actualizado:
   ```
   git checkout main
   git checkout -b feat/oanda-fetcher
   ```
3. Instala el extra del bróker en el entorno existente (no crees otro):
   ```
   .venv\Scripts\python -m pip install -e ".[dev,broker]"
   ```
4. Entrega un **plan de implementación** (artefacto) con: archivos que vas a crear o tocar, firmas públicas con tipos, estrategia de paginación, manejo de errores y la lista de pruebas. **Espera mi aprobación** antes de programar.

## 1. Alcance (exactamente esto; nada de otras tareas)
Tarea de `PROGRESS.md`: *"`data/fetcher.py`: descarga histórica OANDA (`instruments/candles`, paginada, solo velas `complete=True`), guardada en Parquet en `data_store/`."*

Implementa en un módulo nuevo `gold_quant_bot/data/oanda_history.py` (no infles `fetcher.py`) y un punto de entrada CLI `gold_quant_bot/data/download.py`.

### Requisitos funcionales
- **API v20 REST** de OANDA con `requests` (ya está en el extra `broker`; no añadas otras dependencias):
  - `GET /v3/instruments/{instrument}/candles`
  - Base URL según `Settings.oanda_environment`: `practice` → `https://api-fxpractice.oanda.com`, `live` → `https://api-fxtrade.oanda.com`.
  - Cabecera `Authorization: Bearer <token>` tomada **solo** de `Settings.oanda_api_token`.
- **Granularidad:** mapear `"15m"→"M15"` y `"1h"→"H1"`; cualquier otra → `ValueError`.
- **Precios:** pedir `price="BA"` (bid y ask). Devolver:
  - `open, high, low, close` = punto medio (bid+ask)/2,
  - `bid_close, ask_close, spread_close` (= ask_close − bid_close) y `volume`.
  - El spread real lo usará el motor de backtest (SPEC §3.6); no lo descartes.
- **Paginación:** máximo 5000 velas por petición. Usa `from` + `count` (OANDA no acepta `from`+`to`+`count` juntos). Avanza desde la última vela recibida, sin duplicar la vela frontera y sin dejar huecos. Termina al llegar a `end` o cuando OANDA devuelva una página vacía.
- **Solo velas cerradas:** descarta cualquier vela con `complete == false`, también en medio de una página.
- **Tiempos:** OANDA devuelve RFC3339 con nanosegundos (`2024-03-01T00:15:00.000000000Z`). Parséalos a UTC sin perder ni desplazar nada. El índice es la **hora de apertura** de la vela (misma convención que el resto del proyecto).
- **Validación:** pasa siempre el resultado por `validate_ohlcv` (con `as_of` = ahora) antes de devolverlo o guardarlo.
- **Descarga incremental:** si `data_store/<INSTRUMENT>_<GRAN>.parquet` existe, continúa desde su última vela, concatena, elimina duplicados por índice quedándose con el dato nuevo y vuelve a validar.
- **Escritura atómica:** escribe en un archivo temporal del mismo directorio y luego `os.replace`, para que un corte no deje un Parquet corrupto.
- **Robustez de red:**
  - `timeout` explícito en cada petición.
  - Reintentos con backoff exponencial y tope solo para 429 y 5xx (respeta `Retry-After` si viene).
  - 400/401/403/404: error inmediato con mensaje claro, sin reintentar.
  - **El token jamás aparece** en logs, excepciones, `repr` ni mensajes de error. Pruébalo.
- **Instrumentos:** la CLI debe poder bajar en una sola orden `XAU_USD` y los seis pares del DXY sintético (`EUR_USD, USD_JPY, GBP_USD, USD_CAD, USD_SEK, USD_CHF`), y opcionalmente `USB10Y_USD`.
- **CLI:**
  ```
  python -m gold_quant_bot.data.download --instruments XAU_USD,EUR_USD --granularity 15m --start 2020-01-01 [--end 2024-12-31]
  ```
  Fechas sin zona horaria se interpretan como UTC **y la CLI lo dice explícitamente en su ayuda**.

### Diseño obligatorio
- Inyección de dependencias: el cliente recibe un objeto sesión (`requests.Session` o compatible) y un reloj/`sleep` inyectables, para que las pruebas no toquen la red ni esperen de verdad.
- Funciones puras separadas de la E/S: `parse_candles(payload) -> DataFrame` no debe hacer red.
- Type hints completos, docstrings en español, sin `pass`, `TODO`, `...`, `print` en la librería (la CLI sí puede imprimir).

## 2. Pruebas obligatorias (`tests/test_oanda_history.py`)
Sin red. Usa una sesión falsa que devuelve JSON construido a mano (velas sintéticas, documentado como tal). Como mínimo:
1. Paginación en **3 páginas**: el resultado tiene todas las velas, en orden, sin duplicar la frontera y sin huecos.
2. Una vela `complete=false` al final **y otra en medio** se descartan.
3. Parseo exacto de marcas con nanosegundos → UTC.
4. Mid, bid, ask y spread calculados correctamente en una vela concreta.
5. 429 con `Retry-After` → reintenta y respeta la espera (con `sleep` falso que registra las esperas).
6. 500 repetido → agota reintentos y lanza un error claro.
7. 401 → error inmediato, **sin reintentos**, y el texto del error **no contiene el token**.
8. Descarga incremental: con un Parquet previo, solo pide desde la última vela y el archivo final no tiene duplicados.
9. Escritura atómica: si la escritura falla a mitad, el Parquet anterior queda intacto.
10. Granularidad inválida y token vacío → error antes de cualquier petición.
11. URL correcta según `PAPER_TRADING` (practice por defecto).
12. Una prueba de integración real marcada `@pytest.mark.skipif` salvo que exista `OANDA_INTEGRATION=1` en el entorno. No debe ejecutarse en la suite normal.

## 3. Definición de hecho (todo, sin excepciones)
- `.venv\Scripts\python -m ruff check .` → sin errores.
- `.venv\Scripts\python -m pytest -q` → **todas** las pruebas en verde (las 44 existentes y las nuevas). No modifiques ni debilites pruebas existentes para que pasen.
- No toques archivos fuera de: `gold_quant_bot/data/oanda_history.py`, `gold_quant_bot/data/download.py`, `tests/test_oanda_history.py`, `tests/fixtures/` (si hace falta), `PROGRESS.md` y, si es imprescindible, `pyproject.toml` (justifícalo).
- `PROGRESS.md`: marca la tarea `[x]` con una línea `↳` de lo hecho.
- **Un solo commit** en `feat/oanda-fetcher`: `feat(data): descarga histórica OANDA paginada con bid/ask y escritura atómica`. No fusiones en `main`: eso lo hace el revisor.

## 4. Autorrevisión antes de entregar
Responde por escrito, punto por punto, en tu informe final:
- ¿Puede alguna vela incompleta llegar al Parquet? ¿Cómo lo garantizas?
- ¿Qué pasa si OANDA devuelve una página con la última vela repetida de la página anterior?
- ¿Qué pasa en el fin de semana (sin velas) entre `from` y `end`? ¿Termina el bucle?
- ¿Dónde podría filtrarse el token y cómo lo has evitado?
- Lista de lo que **no** pudiste verificar sin una cuenta real.
- Cualquier ambigüedad de la SPEC: **pregúntala**, no la inventes.

## 5. Informe final
Resumen del diff por archivo, salida literal de `ruff` y `pytest -q`, y las respuestas del punto 4.
