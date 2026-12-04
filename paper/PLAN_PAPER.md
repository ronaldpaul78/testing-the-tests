# Plan del artículo — *Computational Management Science* (Springer)

> **Base congelada:** etiqueta `v1.0-cierre-solo-precio` sobre `e2384e3`.
> **Reglas:**
> - no se toca el hold-out (desde 2025-11-27 19:30 UTC);
> - la ablación **no** es un ensayo y no escribe en `experiments/log.csv`;
> - `broker_mt5`, `live_runner` y monitoreo siguen congelados;
> - **ninguna cifra del manuscrito se escribe a mano**: todas salen de `paper/metrics_summary.json` o de las tablas `.tex` generadas.

## 1. Título y mensaje central

**Título de trabajo:**
*Auditing look-ahead, frictions and selection bias in price-only trading research: a reproducible computational framework with pre-registered negative evidence*

**Alternativa corta:** *What leakage-free evaluation leaves of price-only trading strategies: a computational audit*

**Tesis (una frase):** cuando una evaluación prohíbe por construcción las fugas temporales, modela los costos minoristas reales y descuenta el número de ensayos, las estrategias solo-precio estudiadas no muestran ventaja. La ablación cuantifica cuánto rendimiento aparente fabrica cada salvaguarda que se relaja.

**Contribuciones:**
1. **Marco auditable** con cuatro piezas:
   - invariancia exacta por truncamiento, $f(X_{[:t]}) = f(X)_{[:t]}$, comprobada bit a bit;
   - pruebas de mutación que demuestran que esas pruebas detectan fugas;
   - inferencia de régimen *forward-only*;
   - registro de ensayos con sello de hold-out y DSR acumulado.
2. **Auditoría forense de datos y fricciones:**
   - épocas de huso horario del servidor MT5 y el hueco de 2021;
   - spread mínimo registrado;
   - *carry* de 28 CFDs;
   - retorno total hacia delante en ETFs;
   - asimetría fiscal entre largos y cortos.
3. **Evidencia negativa reproducible:** 5 ensayos pre-registrados en 15m, 1h y D1, más un diagnóstico.
4. **Ablación de sesgos:** medición del Sharpe, PF y AUC ficticios que aparecen al relajar cada salvaguarda (camino acumulado más *leave-one-out*).

## 2. Estructura (plantilla `sn-jnl`)

0. **Abstract**, de 150 a 250 palabras (confirmar el límite en las instrucciones de la revista), y 4–6 *keywords*. Códigos JEL (C52, C53, G11, G17) si la revista los pide.
1. **Introduction:** problema (fugas, costos y multiplicidad en la investigación cuantitativa minorista), contribuciones y hoja de ruta.
2. **Related work:**
   - sobreajuste de backtests y DSR/PSR;
   - fugas en aprendizaje automático;
   - validación cruzada en series temporales;
   - momentum de series temporales;
   - fricciones minoristas.
3. **A leakage-auditable computational framework:**
   - 3.1 invariantes de diseño (UTC, prohibiciones, sesiones con `zoneinfo`);
   - 3.2 invariancia por truncamiento exacta y el caso del orden de reducción en BLAS (Hurst);
   - 3.3 estimación de estado causal: filtro de Kalman y HMM *forward-only* frente a `predict_proba` (forward-backward);
   - 3.4 Triple Barrera, CUSUM y validación purgada con embargo;
   - 3.5 pruebas de mutación;
   - 3.6 protocolo: registro, sello del hold-out, DSR con ensayos acumulados (opción 2) y regla de parada.
4. **Data and friction forensics:**
   - 4.1 XAU/USD en MT5;
   - 4.2 *carry* de CFDs (28 símbolos, foto de una fecha);
   - 4.3 ETFs: retorno total hacia delante, retención del 30 % frente a *payment in lieu*, préstamo de títulos y verificación cruzada con Nasdaq.
5. **Pre-registered trials:**
   - 5.1 criterios de aceptación;
   - 5.2 ensayos 1–4 intradía;
   - 5.3 diagnóstico 2013–2018 (ratios de varianza y AUC por feature);
   - 5.4 ensayo 5 (TSMOM): escenarios, líneas base, sensibilidad y años.
6. **Bias ablation:** diseño (palancas, orden y métrica), camino acumulado, *leave-one-out* y lectura.
7. **Discussion:** implicaciones para la gestión y la evaluación de estrategias, y limitaciones:
   - un bróker con datos demo;
   - swaps como foto de una fecha;
   - fiscalidad de un país concreto;
   - un solo pipeline en la ablación;
   - atribución dependiente del orden.
8. **Conclusion.**
9. **Declarations** (Springer): Funding, Competing interests, Data availability, Code availability, Author contributions y **declaración de uso de IA** (política de Springer Nature: un LLM no puede ser autor y su uso se documenta en Methods). Aquí el uso es amplio (código, revisión y redacción asistidos por Claude Code y Antigravity/Gemini), así que debe constar con detalle.
10. **Apéndices:**
    - A. comandos de reproducción;
    - B. catálogo de mutaciones;
    - C. sensibilidad y tablas completas;
    - D. detalle del modelo de costos.

## 3. Inventario de tablas y figuras

Fuentes: **G** = ya está en un artefacto del repositorio; **R** = se recalcula ejecutando código determinista y se contrasta con **G**; **F** = falta y hay que producirlo.

| ID | Contenido | Fuente de cada cifra | Estado | Bloque |
|---|---|---|---|---|
| T1 | Salvaguarda → amenaza → prueba → mutaciones (detectadas/total) | `paper/data/mutation_results.json` | **F** (ver hueco 1) | 2 |
| T2 | Datos: fuentes, ventanas, épocas de huso, huecos, cruce Yahoo–Nasdaq | `auditoria_d1.py`, `auditoria_etfs*.csv`, `mt5_history` | G/R | 2 |
| T3 | *Carry* de CFDs por clase (28 símbolos; swap anual largo/corto, spread) | `auditoria_multiactivo_mt5.csv` | G | 2 |
| T4 | Ensayos 1–5: Sharpe, Sortino, PF, MaxDD, operaciones, PSR, DSR y línea base | `log.csv` | G | 2 |
| T4b | Columnas extra de T4: AUC del meta-modelo, CAGR, Calmar, costo medio por operación (ensayos 1–4) | re-ejecución sin registro | **F/R** | 2 |
| T5 | Ensayo 5 base y conservador frente a las dos líneas base; los 8 criterios | `ensayo5_tsmom_etf.run_all` | R (contra el reporte) | 2 |
| T6 | Sensibilidad ±20 % del ensayo 5 | `run_all` | R | 2 |
| T7 | Diagnóstico: VR de Lo–MacKinlay (7 horizontes) y AUC de 12 features con IC | `diagnostico_2013_2018.py` | R (salida estructurada **F**) | 2 |
| T8 | Ablación, camino acumulado | `paper/data/ablation_results.json` | **F** | 1 |
| T9 | Ablación, *leave-one-out* | ídem | **F** | 1 |
| T10 | Referencia de ruido: distribución en 20 semillas de cada fila, Δ emparejada frente a R6, test de signos (≥ 18/20, Bonferroni 20) y distribución del ensayo 4 auditado | `paper/data/ablation_noise_floor.json` | **F** | 1c |
| F1 | Arquitectura del pipeline anti-fuga y pruebas | diagrama (sin cifras, o con cifras de T1) | **F** | 3 |
| F2 | Degradación de Sharpe y AUC paso a paso, con la banda 5–95 % de las 20 semillas por fila | T8/T9/T10 | **F** | 3 |
| F3 | Diagnóstico: VR por horizonte y AUC por feature con IC | T7 | **F** | 3 |
| F4 | Capital y drawdown del ensayo 5 (MOP base/conservador, siempre larga, 1/N) | `run_all` | **F** | 3 |

## 4. Auditoría de métricas: qué existe y qué falta

**Ya existe:**
- **`experiments/log.csv` (ensayos 1–5):** Sharpe por periodo y anualizado, Sortino, PF, MaxDD, operaciones, *win rate*, PSR y DSR; para la línea base, Sharpe, MaxDD y operaciones; y la configuración completa.
  - Corrección al encargo: **el MaxDD de las estrategias meta de los ensayos 1–4 ya está registrado** (0.0316, 0.0600, 0.1134 y 0.1440).
  - En el ensayo 5, PF y *win rate* son NaN por diseño: es una cartera sin operaciones cerradas.
- **`ensayo5_reporte.md`:** las dos líneas base completas (Sharpe, Sortino, CAGR, retorno, MaxDD, Calmar, PSR, DSR), años, sensibilidad, costos y exposición. Está en Markdown: el Bloque 2 lo **recalcula** con `run_all` (determinista) y solo usa el Markdown para contrastar.
- **`diagnostico_2013_2018.md`:** VR, z, AUC con IC, acierto por sesión y tercil, y margen bruto frente a costo. El script solo imprime, así que falta una salida JSON.
- **`auditoria_multiactivo_mt5.csv` (28 filas, 27 columnas):** spread, swaps brutos y anualizados, contrato y nocionales. Es una **foto de una fecha**: el artículo debe decirlo.
- **`auditoria_etfs*.csv` y `auditoria_etfs_manifest.json`:** cruce con Nasdaq, correlaciones, granularidad y SHA-256 de cada archivo.

**Falta (huecos que el plan cubre):**
1. **Catálogo de mutaciones no reproducible.** Las 4–19 mutaciones por módulo se aplicaron con comandos *ad hoc* durante las revisiones. En el repositorio solo quedan los recuentos, en `PROGRESS.md`. Una cifra de T1 tomada de ahí sería una transcripción a mano. **Solución:**
   - Claude redacta el catálogo: archivo, sustitución exacta y prueba que debe fallar;
   - el Bloque 2 implementa `mutation_suite.py`, que aplica cada mutante en una copia temporal, ejecuta las pruebas indicadas y escribe `paper/data/mutation_results.json`.
2. **AUC del meta-modelo por ensayo (1–4).** No está en el log. Se recalcula re-ejecutando la configuración registrada, sin escribir en el log, y se exige que las 9 métricas reproducidas coincidan con el log a 1e-9 antes de aceptar el AUC.
3. **CAGR, Calmar y costo medio por operación de los ensayos 1–4.** Se recalculan igual que el punto 2.
4. **Curvas de capital del ensayo 5.** Se obtienen de `run_all`. El ejecutor se niega a registrar dos veces, así que el Bloque 3 llama a las funciones, **nunca** a `main()`.
5. **Hallazgo de Hurst.** Corrección de redacción: **no es no-determinismo**. El resultado es determinista entre ejecuciones, pero el producto `@` (BLAS) cambia el orden de reducción según el número de filas, y el último bit difiere al truncar. Hace falta un script de evidencia que muestre la discrepancia (versión con `@`) y su ausencia (suma fila a fila) en esta máquina, y que registre la versión de NumPy y el BLAS (OpenBLAS de scipy). El fenómeno depende de la plataforma y así se dirá.
6. **Ablación completa:** es el Bloque 1.

## 5. Bloques de código (Antigravity) y revisión (Claude)

| Bloque | Prompt | Rama | Salida principal |
|---|---|---|---|
| 1. Ablación de sesgos | `prompts/antigravity/09_paper_ablation_study.md` | `feat/paper-ablation` | `paper/data/ablation_results.json` (**fusionado**) |
| 1c. Referencia de ruido | `09c_paper_ablation_noise_floor.md` | `feat/paper-ablation-noise` | `paper/data/ablation_noise_floor.json` |
| 2. Métricas, mutaciones y tablas | `10_paper_metrics_tables.md` | `feat/paper-metrics` | `paper/metrics_summary.json`, `paper/data/mutation_results.json`, `paper/tables/*.tex` (booktabs) |
| 3. Figuras | `11_paper_figures.md` | `feat/paper-figures` | `paper/figures/*.pdf` y `*.png` a 300 DPI |

> Ya existe un `09_hipotesis_ensayo5.md`. Mantengo los nombres pedidos: comparten el número 09, pero no se pisan.

**Código:**
- en el paquete `gold_quant_bot/paper/` (importable y probado);
- los CLI, en `paper/scripts/`;
- las pruebas, en `tests/test_paper_*.py`.

Los componentes **deliberadamente con fuga** viven aislados en `gold_quant_bot/paper/leaky.py`. Una prueba prohíbe importarlo fuera de `gold_quant_bot/paper/`, y otra prueba de control negativo exige que **fallen** la prueba de truncamiento.

**Revisión de Claude en cada rama:**
- lectura del diff, `ruff` y `pytest`;
- recálculo independiente de las cifras clave;
- mutaciones del propio código del paper;
- comprobación de que el hold-out y `log.csv` quedan intactos (SHA-256 antes y después).

Después, fusión por fast-forward.

## 6. Plan de citas verificables

**Regla:** ninguna referencia entra en `references.bib` sin DOI (o ISBN, para libros) **resuelto en Crossref** y con título, autores, año y revista comprobados. Claude escribirá `paper/scripts/verify_references.py`, que consulta cada DOI y falla si algún metadato no coincide. Ese script no envía ningún dato personal: usa un User-Agent genérico. Las candidatas siguientes son obras conocidas, pero **todas están pendientes de verificación**:

| Tema | Candidatas |
|---|---|
| Sobreajuste y selección | Bailey & López de Prado (2014), *The deflated Sharpe ratio*, J. Portfolio Management. Bailey & López de Prado (2012), *The Sharpe ratio efficient frontier*, J. Risk. Bailey, Borwein, López de Prado & Zhu (2014), *Pseudo-mathematics and financial charlatanism*, Notices AMS. Bailey et al. (2017), *The probability of backtest overfitting*, J. Computational Finance. Harvey, Liu & Zhu (2016), *…and the cross-section of expected returns*, RFS. Harvey & Liu (2015), *Backtesting*, JPM. Harvey (2017), *Presidential address: the scientific outlook in financial economics*, J. Finance. White (2000), *A reality check for data snooping*, Econometrica. Hansen (2005), *A test for superior predictive ability*, JBES. Sullivan, Timmermann & White (1999), J. Finance. Lo (2002), *The statistics of Sharpe ratios*, FAJ. |
| Aprendizaje financiero y validación | López de Prado (2018), *Advances in Financial Machine Learning*, Wiley. Bergmeir & Benítez (2012), Information Sciences. Arlot & Celisse (2010), Statistics Surveys. |
| Fugas en ML | Kaufman, Rosset, Perlich & Stitelman (2012), *Leakage in data mining*, ACM TKDD. Kapoor & Narayanan (2023), *Leakage and the reproducibility crisis in ML-based science*, Patterns. |
| Estado y régimen | Kalman (1960), J. Basic Engineering. Rauch, Tung & Striebel (1965), AIAA J. Rabiner (1989), Proc. IEEE. Hamilton (1989), Econometrica. Page (1954), *Continuous inspection schemes*, Biometrika. Hurst (1951), Trans. ASCE. |
| Contrastes de paseo aleatorio | Lo & MacKinlay (1988), RFS. |
| Momentum y diversificación | Moskowitz, Ooi & Pedersen (2012), JFE. Hurst, Ooi & Pedersen (2017), JPM. DeMiguel, Garlappi & Uppal (2009), RFS. |
| Fricciones minoristas | Barber & Odean (2000), *Trading is hazardous to your wealth*, J. Finance. |
| Software y numérica | Ke et al. (2017), LightGBM, NeurIPS. Harris et al. (2020), *Array programming with NumPy*, Nature. Goldberg (1991), *What every computer scientist should know about floating-point arithmetic*, ACM Computing Surveys. Demmel & Nguyen (2015), *Parallel reproducible summation*, IEEE Trans. Computers. Jia & Harman (2011), *An analysis and survey of the development of mutation testing*, IEEE TSE. |
| Encaje en la revista | Buscar 2–3 artículos de *Computational Management Science* sobre evaluación de estrategias o reproducibilidad (por verificar). |

Pendiente de confirmar en la web de la revista antes de redactar:
- *aims & scope*;
- límite del abstract;
- estilo de referencias de `sn-jnl` (`sn-basic`, `sn-mathphys-num` o `sn-mathphys-ay`);
- política de IA vigente;
- obligatoriedad de *data and code availability*.

## 7. Paquete de replicación (GitHub + Zenodo)

**Se incluye:**
- el código y las pruebas;
- `experiments/log.csv`, los reportes y las auditorías;
- `paper/` completo: scripts, JSON, tablas, figuras y `.tex`;
- los manifiestos SHA-256 de cada archivo de datos;
- `README_REPLICATION.md`, con el orden exacto de comandos y el tiempo estimado;
- `pyproject.toml` con las versiones fijadas (añadir un archivo *lock*);
- la etiqueta de la versión publicada y la licencia del código (por decidir: MIT o BSD-3).

**Se excluye o se sanea:**
- `.env`;
- `data_store/`: los datos de MT5 y Yahoo **probablemente no se pueden redistribuir**, así que se publican el script de descarga y el SHA-256 esperado (hay que confirmar los términos de cada fuente);
- `experiments/holdout/`;
- números de cuenta y servidores demo;
- rutas `C:\Users\…`, usuario y correo;
- prompts con rutas locales;
- `CONTEXTO_PROYECTO.md` (saneado o fuera).

**Control:** Claude escribirá `paper/scripts/check_replication_package.py`. El script construye el paquete en una carpeta temporal y **falla** si encuentra rutas de Windows, correos, cadenas con forma de token o clave, identificadores de cuenta o archivos de `data_store/` o `holdout/`.

## 8. Calendario y puertas de control

1. **Bloque 1:**
   - Antigravity entrega el plan de implementación y lo apruebas tú;
   - Antigravity implementa;
   - Claude revisa;
   - fusión.
2. **Bloque 2:** el mismo ciclo. Claude entrega antes el catálogo de mutaciones.
3. **Bloque 3:** el mismo ciclo.
4. **Claude:**
   - verificación de referencias;
   - redacción de `main.tex` y `references.bib`;
   - comprobación de que cada número del `.tex` procede de una macro generada (`\input{tables/…}` o `\newcommand` desde `metrics_summary.json`);
   - compilación en Overleaf;
   - control del paquete de replicación.
5. **Usuario:**
   - autoría y afiliación;
   - declaración de IA;
   - licencia;
   - envío.
