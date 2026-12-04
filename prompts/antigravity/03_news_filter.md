# Tarea para Antigravity — Filtro de noticias macro (+ 2 correcciones de la revisión anterior)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/03_news_filter.md`.

---

Eres un Quantitative Developer senior. Tu tarea anterior (descarga OANDA) pasó la revisión: buen trabajo. Este módulo es más delicado, porque **decide cuándo el bot NO debe operar** y porque un calendario de noticias es una fuente clásica de fuga de datos. El revisor (Claude Code) va a atacar exactamente esos dos puntos.

## 0. Antes de escribir código
1. Lee completos `SPEC.md` (sobre todo §3.5 y §5), `AGENTS.md`, `PROGRESS.md`, `gold_quant_bot/config/settings.py`, `gold_quant_bot/data/oanda_history.py` (reutiliza su estilo: sesión y reloj inyectables, escritura atómica, errores sin secretos) y `tests/test_no_leakage.py`.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/news-filter
   ```
3. Entrega un **plan de implementación** (artefacto) con archivos, firmas públicas con tipos, el modelo de datos del calendario, la máquina de estados del modo vivo (feed OK / caché válida / caché vencida) y la lista de pruebas. **Espera mi aprobación.**

## 1. Primero: dos correcciones de tu tarea anterior (commit aparte)
Commit: `fix(data): CLI continúa tras fallo por instrumento y avisa de backfill no realizado`
1. `download.py`: si falla un instrumento, **sigue con los demás**, muestra el error de cada uno por `stderr` y al final devuelve código 1 si alguno falló. Prueba: 3 instrumentos, el del medio falla → los otros dos se guardan y la salida es 1.
2. `sync_to_parquet`: si ya existe Parquet y `start` es **anterior** a su primera vela, no lo ignores en silencio. Descarga el tramo `[start, primera_vela)`, fusiónalo y vuelve a validar. Prueba: Parquet con datos desde marzo, petición desde febrero → el archivo final empieza en febrero, sin duplicados ni huecos en la frontera.

## 2. La tarea: `gold_quant_bot/data/news_filter.py`
Tarea de `PROGRESS.md`: *"carga CSV histórico (`timestamp_utc,event,impact,currency`), ventana de bloqueo configurable (±30 min por defecto); modo vivo con caché y fail-closed (SPEC 3.5). Pruebas de bloqueo y de feed caído."*

### 2.1 Modelo de datos
- `NewsEvent` (`@dataclass(frozen=True)`): `timestamp` (UTC, obligatorio con zona horaria), `event: str`, `impact: Literal["high", "medium", "low"]`, `currency: str` (ISO de 3 letras, mayúsculas) y `scheduled: bool = True`.
- `NewsCalendar`: colección inmutable, ordenada por tiempo y **sin duplicados** (mismo `timestamp` + `event` + `currency`).

### 2.2 Regla anti-fuga (la más importante de la tarea)
Una noticia **programada** (CPI, NFP, FOMC) se conoce de antemano, así que bloquear *antes* de ella es legítimo. Una noticia **no programada** (recorte de emergencia de la Fed, por ejemplo) **no se conocía antes de ocurrir**. Bloquear antes de ella en el backtest es usar el futuro y mejoraría artificialmente los resultados.
- Si `scheduled=False`, la ventana es solo `[t_evento, t_evento + after]`. **Nunca** se aplica `before`.
- El CSV admite una columna opcional `scheduled` (`true/false`); si falta, se asume `true`.
- Ni el CSV ni el filtro pueden usar los valores `actual`, `forecast` ni `previous`. Si el CSV trae esas columnas, se ignoran explícitamente; documéntalo y pruébalo.

### 2.3 Carga histórica (backtest)
- `load_calendar_csv(path, *, source_tz=None) -> NewsCalendar`
  - Columnas obligatorias: `timestamp_utc, event, impact, currency`; opcional: `scheduled`.
  - Las marcas sin zona horaria en una columna llamada `timestamp_utc` son UTC. Cualquier otra ambigüedad → error (mismo criterio que `fetcher.py`).
  - Rechaza `impact` desconocido, moneda inválida, marcas nulas o filas mal formadas, con un mensaje que diga la **fila** del error.
- Crea `tests/fixtures/news_sample.csv`, **sintético y documentado como tal**: varios NFP, CPI y FOMC de USD, un evento `medium`, un evento EUR y un evento `scheduled=false`.

### 2.4 Filtro
- Parámetros (añádelos a `Settings` y a `.env.example`): `NEWS_BLOCK_BEFORE_MIN=30`, `NEWS_BLOCK_AFTER_MIN=30`, `NEWS_IMPACTS=high`, `NEWS_CURRENCIES=USD`, `NEWS_CACHE_MAX_AGE_HOURS=24`, `NEWS_FEED_URL`.
- `is_blocked(ts, calendar, cfg) -> bool` para un instante.
- `bar_block_mask(index, bar, calendar, cfg) -> pd.Series[bool]`: la vela que abre en `t` cubre `[t, t+bar)` y está bloqueada si ese intervalo **se solapa** con alguna ventana. Define y prueba los bordes exactos: ventana cerrada `[ev-before, ev+after]`, vela semiabierta.
- **Vectorizado** (`searchsorted` o equivalente): 200.000 velas × 2.000 eventos en menos de 1 s. Incluye esa prueba de rendimiento con datos sintéticos.
- El mask tiene que pasar la **prueba de truncamiento**: añádelo a `FEATURES` en `tests/test_no_leakage.py` con un calendario fijo. Con calendario fijo, `mask(index[:t]) == mask(index)[:t]`.

### 2.5 Modo vivo con caché y fail-closed
- `LiveNewsGuard` con un `fetch_fn` inyectable (sin red en las pruebas), un reloj inyectable, una ruta de caché y un callback `on_alert(msg: str)` inyectable (el notificador de Telegram aún no existe).
- Adaptador de feed por defecto: el JSON semanal público de ForexFactory que indique `NEWS_FEED_URL`. **No supongas su formato**: escribe el parser contra una muestra sintética que reproduzca la estructura documentada, deja la muestra en `tests/fixtures/` y señala en el informe qué campos no pudiste confirmar. Las horas con desplazamiento (`-05:00`) se convierten a UTC correctamente; pruébalo en verano y en invierno.
- La caché se guarda en JSON con `fetched_at` (UTC), con escritura atómica.
- Máquina de estados de `can_open_new_position(now) -> GuardDecision` (`allowed: bool`, `reason: str`, `source: Literal["feed", "cache", "none"]`):
  1. Feed OK → actualiza la caché y decide con el calendario fresco.
  2. Feed falla y la caché tiene ≤ `NEWS_CACHE_MAX_AGE_HOURS` → decide con la caché y emite **una** alerta de feed caído.
  3. Feed falla y la caché está vencida o no existe → `allowed=False` (**fail-closed**) y alerta.
  4. Caché corrupta o ilegible → se trata como inexistente (fail-closed). Nunca una excepción sin capturar que tumbe el bot.
- **Sin spam:** no repitas la misma alerta en cada vela; una vez por cambio de estado.
- Este guard **solo bloquea aperturas nuevas**. No cierra posiciones (eso es del gestor de riesgo). Escríbelo en el docstring.

### 2.6 Pruebas obligatorias (`tests/test_news_filter.py`, sin red)
1. Bordes exactos de la ventana: `ev-30min` bloqueado, `ev-30min-1s` libre, `ev+30min` bloqueado, `ev+30min+1s` libre.
2. Vela de 15 m que solo toca la ventana en su último instante → bloqueada; la vela siguiente a la ventana → libre.
3. `scheduled=False`: libre antes del evento, bloqueado después.
4. Filtros por impacto y moneda: el evento `medium` y el evento EUR no bloquean con la configuración por defecto.
5. CSV con columnas `actual/forecast/previous` → se ignoran y el resultado es idéntico al del mismo CSV sin ellas.
6. Errores de carga con número de fila.
7. Truncamiento (en `test_no_leakage.py`).
8. Rendimiento: 200.000 × 2.000 en < 1 s.
9. Estados 1–4 del modo vivo, cada uno con su prueba, incluida la caché corrupta.
10. Una alerta por cambio de estado, no una por llamada.
11. Conversión de horas del feed a UTC en verano e invierno.

## 3. Definición de hecho
- `ruff check .` sin errores; `pytest -q` todo en verde (las 64 actuales y las nuevas). No modifiques ni debilites pruebas existentes salvo para añadir el mask a `FEATURES`.
- Archivos permitidos: `data/news_filter.py`, `data/download.py`, `data/oanda_history.py` (solo la corrección 2), `config/settings.py`, `config/.env.example`, `tests/test_news_filter.py`, `tests/test_oanda_history.py`, `tests/test_no_leakage.py`, `tests/fixtures/`, `PROGRESS.md`.
- **Dos commits:** el `fix(data): ...` de la sección 1 y `feat(data): filtro de noticias con ventana anti-fuga y modo vivo fail-closed`. No fusiones en `main`.

## 4. Autorrevisión (respóndela en el informe)
- ¿Puede un evento no programado bloquear una vela anterior a él? Demuéstralo con la prueba que lo impide.
- ¿Qué ocurre si el reloj del servidor va adelantado y la caché parece "del futuro"?
- ¿Qué pasa si el feed responde 200 con una lista vacía? ¿Es "feed OK" o un fallo? Justifica tu decisión y pruébala.
- ¿Cómo garantizas que una excepción en `fetch_fn` o en la lectura de caché nunca deja `allowed=True`?
- Qué no pudiste verificar del formato real del feed.

## 5. Informe final
Resumen del diff por archivo, salida literal de `ruff` y `pytest -q`, y las respuestas del punto 4.
