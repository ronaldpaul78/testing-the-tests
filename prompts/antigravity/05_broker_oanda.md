# Tarea para Antigravity — Adaptador de bróker OANDA (cuenta de práctica)

> Modo **Planning**, modelo **Gemini Pro** con el razonamiento más alto.
> Orden: `Ejecuta la tarea descrita en @prompts/antigravity/05_broker_oanda.md`.

---

Eres un Quantitative Developer senior. Tus tres tareas anteriores pasaron la revisión, y en dos de ellas el revisor encontró un caso límite que se te había escapado: un fallo posterior al fetch que tumbaba el bot y un Sortino incoherente con tasa libre de riesgo. **Este es el primer código que envía órdenes.** Un error aquí no estropea un número: duplica una operación, deja una posición sin stop o manda dinero a la cuenta equivocada. El revisor (Claude Code) atacará exactamente esos tres puntos.

## 0. Antes de escribir código
1. Lee completos `SPEC.md` (§2), `AGENTS.md`, `PROGRESS.md`, `config/settings.py`, `data/oanda_history.py` (reutiliza su cliente HTTP, reintentos y saneado del token: **no lo dupliques**, extrae lo común si hace falta) y `execution/risk_manager.py`.
2. Rama nueva desde `main`:
   ```
   git checkout main
   git checkout -b feat/broker-oanda
   ```
3. Entrega un **plan de implementación** (artefacto) con: interfaz abstracta completa, endpoints v20 que usarás para cada método, cómo garantizas la idempotencia de las órdenes, la tabla de errores y reintentos, y la lista de pruebas. **Espera mi aprobación.**

## 1. Alcance
Tarea de `PROGRESS.md`: *"`execution/broker_base.py` y `broker_oanda.py` (entorno practice)."*
Archivos: `gold_quant_bot/execution/broker_base.py`, `gold_quant_bot/execution/broker_oanda.py`, `tests/test_broker_oanda.py`, `PROGRESS.md` y, si extraes código común, `gold_quant_bot/data/oanda_history.py` (sin romper sus pruebas).

## 2. Interfaz (`broker_base.py`)
Clase abstracta `Broker` (patrón Adapter) con tipos de datos inmutables (`@dataclass(frozen=True)`):
- `account() -> AccountState` (equity = NAV, balance, margen usado y disponible, divisa, `is_practice`).
- `quote(instrument) -> Quote` (bid, ask, hora UTC, `tradeable`).
- `open_positions() -> list[Position]` (instrumento, unidades con signo, precio medio, stop y TP actuales, id de las operaciones).
- `market_order(instrument, units, *, stop_loss, take_profit, client_id) -> OrderResult` (id, precio de ejecución, unidades ejecutadas, hora, slippage frente a la cotización previa).
- `modify_stop(trade_id, new_stop) -> None`.
- `close_all(instrument) -> list[OrderResult]`.
- `instrument_spec(instrument) -> InstrumentSpec` (precisión de precio, unidades mínimas y máximas, margen).

## 3. Requisitos de seguridad (no negociables, cada uno con prueba)
1. **Entorno correcto:** con `PAPER_TRADING=true`, el adaptador solo puede hablar con `api-fxpractice.oanda.com`. Al iniciar, consulta la cuenta y **aborta** si la URL o la cuenta no son de práctica, o si `OANDA_ACCOUNT_ID` no coincide con la cuenta del token.
2. **Nunca una posición sin stop:** `market_order` exige `stop_loss` y lo envía **en la misma orden** (`stopLossOnFill`, y `takeProfitOnFill` si hay TP). Sin stop → `ValueError` antes de cualquier petición. Si la respuesta indica que la orden se ejecutó pero el stop fue rechazado, cierra la posición de inmediato y lanza un error.
3. **Idempotencia:** cada orden lleva `clientExtensions.id = client_id`. **Nunca reintentes un POST de orden a ciegas.** Ante un timeout o un error de red, consulta primero si existe una transacción u operación con ese `client_id`. Solo si no existe, puedes reenviar, una vez. Pruébalo con un servidor falso que ejecuta la orden pero "pierde" la respuesta.
4. **Precios y unidades válidos:** redondea stop y TP a la precisión del instrumento (`displayPrecision`), en la dirección **conservadora**: el stop siempre **hacia el precio de entrada** (en un largo, hacia arriba; en un corto, hacia abajo), para que la pérdida máxima nunca supere la que calculó el gestor de riesgo; el TP también hacia la entrada. Documéntalo y pruébalo. Unidades enteras dentro de los límites; si no, `ValueError`.
5. **Stop coherente:** en un largo, el stop debe quedar por debajo del bid y el TP por encima del ask; en un corto, al revés. Si no se cumple, `ValueError` sin enviar nada.
6. **`modify_stop` solo puede apretar el stop**, nunca aflojarlo. Reutiliza la regla de `update_trailing_stop`.
7. **Mercado cerrado** (`tradeable=false`) → no se envía la orden; error claro.
8. **Token:** jamás en logs, excepciones ni `repr`, igual que en `oanda_history.py`.
9. **Reintentos:** solo para GET (429/5xx con backoff). Los POST/PUT siguen la regla 3.

## 4. Pruebas obligatorias (`tests/test_broker_oanda.py`, sin red)
Servidor OANDA falso en memoria que registra cada petición. Como mínimo:
1. Arranque: aborta con URL de producción en modo práctica, con cuenta que no coincide y con cuenta no-practice.
2. `market_order` sin stop → error y **cero** peticiones.
3. El cuerpo JSON de la orden lleva `stopLossOnFill`, `takeProfitOnFill` y `clientExtensions.id` con precios redondeados correctamente.
4. Respuesta perdida: el servidor ejecuta la orden y simula un timeout; el adaptador consulta por `client_id`, encuentra la operación y **no** envía una segunda orden.
5. Timeout real (la orden no llegó): consulta, no la encuentra y reenvía **una sola** vez.
6. Stop rechazado tras la ejecución → cierre inmediato y error.
7. Stop incoherente con el precio → error sin petición.
8. `modify_stop` que afloja → error sin petición; que aprieta → PUT correcto.
9. Mercado cerrado → error sin petición.
10. 429 en un GET → reintento con espera; 429 en el POST de orden → **sin** reintento ciego.
11. `close_all` cierra largos y cortos y devuelve los resultados.
12. El token no aparece en ningún mensaje de error ni en `repr`.
13. Prueba de integración real contra la cuenta de práctica, marcada `skipif` salvo `OANDA_INTEGRATION=1`. Debe abrir y cerrar **1 unidad** con stop, y nada más.

## 5. Definición de hecho
- `ruff check .` sin errores; `pytest -q` todo en verde (las 170 actuales y las nuevas). No debilites pruebas existentes.
- **Un commit** en `feat/broker-oanda`: `feat(execution): adaptador OANDA practice con órdenes idempotentes y stop obligatorio`. No fusiones en `main`.

## 6. Autorrevisión (respóndela en el informe)
- Escenario por escenario: ¿cómo podría quedar una posición abierta sin stop? ¿Cómo lo impides?
- ¿Cómo podría ejecutarse una orden dos veces? ¿Qué prueba lo descarta?
- ¿Hacia qué lado redondeas el stop y el TP en largos y cortos, y por qué?
- ¿Qué pasa si OANDA ejecuta parcialmente la orden?
- Qué endpoints o campos de la API v20 no pudiste confirmar sin cuenta real.

## 7. Informe final
Resumen del diff por archivo, salida literal de `ruff` y `pytest -q`, y las respuestas del punto 6.
