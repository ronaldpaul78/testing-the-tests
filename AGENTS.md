> **Nota del paquete de replicación:** Este archivo se conserva tal como se utilizó en el repositorio de desarrollo. Por ello mantiene referencias a archivos internos omitidos (`CLAUDE.md`, `GEMINI.md`, `PROGRESS.md`) y a componentes operativos ajenos al artículo (monitoreo, notificaciones y Docker). Todos los planes, hipótesis y cambios generados por los agentes estuvieron sujetos a la revisión y aprobación explícita de los autores.

# AGENTS.md — Reglas para todos los agentes IA (Claude Code, Antigravity, Gemini)

Este archivo es el reglamento único. `CLAUDE.md` y `GEMINI.md` solo remiten aquí.
El contrato técnico está en `SPEC.md`; la hoja de ruta, en `PROGRESS.md`.

## Flujo de trabajo obligatorio
1. Lee `SPEC.md`, este archivo y `PROGRESS.md` antes de tocar nada.
2. Trabaja **solo en la primera tarea sin marcar** de `PROGRESS.md` que esté asignada a tu agente (o a "cualquiera"). No adelantes tareas de otras fases.
3. Antes de escribir código, muestra un plan breve (3–6 líneas).
4. Entorno: `.venv\Scripts\python -m pip install -e ".[dev,broker,models]"` (las pruebas usan hmmlearn).
5. Después de cada cambio ejecuta, desde la raíz del repositorio:
   ```
   .venv\Scripts\python -m ruff check .
   .venv\Scripts\python -m pytest -q
   ```
   (En Linux/Docker: `.venv/bin/python -m ...`). Si algo falla, corrígelo y repite hasta que todo esté en verde.
6. Con todo en verde, marca la tarea en `PROGRESS.md` con `[x]`, añade una línea de qué hiciste y haz commit:
   `git commit -m "feat(<modulo>): <qué>"`. Un commit por tarea.

## Reglas de código
- Python ≥ 3.11, type hints completos, sin errores de `ruff`.
- Prohibido dejar `pass`, `TODO`, `...` o funciones vacías. Prohibido inventar datos: si faltan datos reales, la prueba usa datos sintéticos generados con semilla fija y lo dice.
- Todo índice temporal es `DatetimeIndex` con `tz=UTC`. Prohibido `bfill()`, `interpolate()`, `shift(-n)` en features, `center=True` en rolling y cualquier smoothing.
- Toda función que genere features o señales debe cumplir la prueba de truncamiento y añadirse a `tests/test_no_leakage.py`.
- Horarios de sesión y rollover siempre con `zoneinfo`, nunca horas UTC fijas.
- Secretos solo en `.env` (nunca en el código ni en commits). `PAPER_TRADING=True` por defecto.

## Reparto de agentes
| Agente | Responsabilidad |
|---|---|
| **Claude Code** | Base del proyecto, módulos sensibles a fuga de datos (sincronizador, Kalman, régimen, etiquetado, validación purgada, motor de backtest) y revisión de los cambios de los demás antes de fusionar. |
| **Antigravity** | Tareas marcadas `[Antigravity]` o `[cualquiera]`: cargadores de datos, adaptadores de bróker, monitoreo, notificaciones, Docker. |
| **Gemini** | Análisis de `experiments/log.csv` y propuesta de **una** hipótesis por ciclo; segundas opiniones de revisión. No modifica código de `main`. |

- Solo un agente escribe a la vez. Experimentos en ramas `exp/<nombre>`; tareas grandes en `feat/<nombre>`.
- Nadie lee ni usa `experiments/holdout/` (ver SPEC §6).
