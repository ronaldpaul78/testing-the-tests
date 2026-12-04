# Auditoría técnica previa al ensayo 5 — ETFs líquidos de EE. UU. (NO es un ensayo)

> 2026-11-29. `experiments/log.csv` sigue con 4 ensayos. Datos solo hasta la sesión del **2025-11-26** (el 27 fue festivo en EE. UU.); nada del hold-out se ha descargado ni inspeccionado. Script: `experiments/auditoria_etfs.py`. Salidas: `auditoria_etfs.csv`, `auditoria_etfs_correlaciones.csv`, `auditoria_etfs_granularidad.csv`, `auditoria_etfs_manifest.json`.

## Marco congelado (sin cambios)
DSR opción 2 (V[SR] de los ensayos 1–4, umbral ≈ 1.17). Especificación MOP (252 sesiones, largo/corto, volatilidad EWMA com=60 con √252, objetivo 15 %, tope 1×, rebalanceo mensual, sensibilidad ±20 %). Línea base de igual exposición con `mean(|exposición|)`. Infraestructura de producción congelada.

## 1. Fuente de datos reproducible
| Fuente | Uso | Resultado de la prueba |
|---|---|---|
| **Yahoo, API de gráficos v8** (sin clave) | **Principal.** Devuelve OHLC ajustado **solo por splits**, `adjclose` (ajuste total) y los **eventos de dividendos y splits por separado**, con su fecha ex. | Accesible. Historia completa de los 8 ETFs. |
| Nasdaq, API de históricos (sin clave) | **Verificación cruzada del cierre**, 2016-11-28 → 2025-11-26. No da dividendos y solo cubre ~10 años. | Accesible. 2 263 sesiones por ETF. |
| Stooq | Descartada | Exige ejecutar JavaScript para "verificar el navegador": es una protección antibot y **no se elude**. |
| Tiingo (clave gratuita del usuario) | **Opcional, recomendada** como segunda fuente independiente para 2014–2016 y para los dividendos | No probada: necesita que crees una clave tú. |

**Reproducibilidad:** cada respuesta cruda se guarda en `data_store/etf/raw/*.json` (fuera de git) y su SHA-256, URL y fecha de descarga en `data_store/etf/manifest.json`, con copia versionada en `experiments/auditoria_etfs_manifest.json`. Las ejecuciones siguientes verifican la huella y reutilizan la copia local (`--refresh` para volver a descargar). *Advertencia:* la API de Yahoo no es oficial y sus condiciones de uso restringen el uso automatizado. Para uso personal de investigación se usa ampliamente, pero puede cambiar sin aviso. De ahí la copia local con huella y la recomendación de Tiingo como respaldo.

### Calidad de los datos (2014-01-02 → 2025-11-26)
| ETF | Inicio | Sesiones | Mín./año | Huecos > 4 días | NaN | Velas incoherentes | Splits | Dividendos (2014→) | Cierre Yahoo = Nasdaq (±0.011 USD) | Dif. máx. |
|---|---|---|---|---|---|---|---|---|---|---|
| GLD | 2004-11-18 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 0 | 99.96 % | 0.055 |
| SPY | 2000-01-03 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 47 (trimestral) | 99.96 % | 0.070 |
| EFA | 2001-08-27 | 2995 | 250 | ninguno | 0 | 0 | 2005-06-09 ×3 (fuera de la ventana) | 24 (semestral) | 100.00 % | 0.004 |
| TLT | 2002-07-30 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 142 (mensual) | 99.96 % | 0.090 |
| IEF | 2002-07-30 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 142 (mensual) | 99.96 % | 0.020 |
| DBC | 2006-02-06 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 5 | 100.00 % | 0.002 |
| FXE | 2005-12-12 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 36 | 100.00 % | 0.005 |
| UUP | 2007-03-01 | 2995 | 250 | ninguno | 0 | 0 | ninguno | 6 | 100.00 % | 0.002 |

**Los 8 candidatos tienen historia limpia y continua desde antes de 2014-01**, con las mismas 2 995 sesiones (calendario de NYSE), sin huecos ni velas incoherentes. Movimientos diarios máximos plausibles (p. ej. SPY −10.9 % el 2020-03-16).

## 2. Retorno total sin fuga de datos
**Método propuesto (implementado en la auditoría):** índice de retorno total construido **hacia delante** a partir del cierre ajustado solo por splits *C* y del dividendo *D* con fecha ex en *t*:

  r_t = (C_t + D_t) / C_{t−1} − 1,  TR_t = TR_{t−1} · (1 + r_t)

- **Por qué no usar `adjclose` directamente:** la serie ajustada se **reescala hacia atrás** cada vez que hay un dividendo nuevo. Sus *niveles* pasados cambian según la fecha de descarga, y el resultado dependería del día en que se bajaron los datos. Los cocientes se conservan si el factor de ajuste es multiplicativo, pero el método hacia delante no depende de eso ni de redondeos del proveedor.
- **Sin look-ahead:** la fecha ex se conoce antes de que ocurra (los dividendos se anuncian previamente) y el dividendo se suma en su propia sesión, nunca antes.
- **Verificado:**
  - la señal de 252 sesiones calculada sobre el TR cumple la **prueba de truncamiento exacta** (`equals`) en los 8 ETFs;
  - el retorno diario del TR difiere del de `adjclose` de Yahoo en una mediana de **0.000–0.002 bps** y un máximo de **4.6 bps** (EFA). La diferencia se explica por el ajuste aditivo frente al multiplicativo en días de dividendo.
- **Para el P&L** (pendiente de implementar en el ejecutor): los largos **cobran** el dividendo y los **cortos lo pagan** en la fecha ex, sobre las unidades mantenidas al cierre anterior. Los splits se aplican a las unidades. El *expense ratio* ya está descontado en el precio.

## 3. Modelo de costos propuesto (dos escenarios, a aprobar)
| Componente | Base | Conservador | Notas |
|---|---|---|---|
| Comisión + spread + slippage, por lado | 5 bps | 15 bps | Spreads típicos: SPY/GLD < 1 bp, TLT/IEF/EFA ~1–2 bps, DBC/FXE/UUP ~3–10 bps. Ejecución en la apertura (subasta) de *t+1*. |
| Préstamo de títulos (cortos) | 1.0 %/año | 2.5 %/año | Se devenga por día natural sobre el nocional corto. DBC/UUP/FXE pueden ser más caros de prestar: **verificar con el bróker**. |
| Dividendos en cortos | se pagan | se pagan | Obligatorio (los cortos de TLT/IEF pagan ~4 %/año en cupones). |
| Efectivo ocioso y garantía de los cortos | 0 % | 0 % | Igual en estrategia y líneas base. |
| **Retención fiscal sobre dividendos** | **30 %** | **30 %** | **Hallazgo nuevo:** para un residente en Perú (sin convenio fiscal con EE. UU.), los dividendos de ETFs domiciliados en EE. UU. suelen sufrir una **retención del 30 %**. Se aplica a los largos de la estrategia **y** de las líneas base. Los cortos pagan el dividendo completo. **Verificar con el bróker y un asesor fiscal.** Como escenario informativo: 0 %. |

*Otras advertencias fiscales para revisar fuera del backtest:* DBC y UUP son *commodity pools* con un tratamiento fiscal particular. Para no residentes, existe además un posible impuesto de sucesiones de EE. UU. sobre activos situados allí por encima de 60 000 USD.

## 4. Granularidad con 10 000 USD (último cierre antes del hold-out, 2025-11-26)
| ETF | Precio | Acciones con 1 429 USD (N = 7) | Error máx. de redondeo con acciones enteras |
|---|---|---|---|
| GLD | 383.12 | 3.7 | ±13 % de la posición |
| SPY | 679.68 | 2.1 | **±24 %** |
| EFA | 94.87 | 15.1 | ±3 % |
| TLT | 90.64 | 15.8 | ±3 % |
| IEF | 97.67 | 14.6 | ±3 % |
| DBC | 22.76 | 62.8 | ±1 % |
| FXE | 106.99 | 13.4 | ±4 % |
| UUP | 28.23 | 50.6 | ±1 % |

**Conclusión:** con acciones enteras, el escalado por volatilidad de SPY y GLD queda muy distorsionado (±13–24 %). **Hacen falta acciones fraccionarias** (habituales en brókers de EE. UU. con acceso internacional; **verificar la disponibilidad desde Perú**) o un capital de ≥ 50 000 USD. El backtest supondrá fraccionarias, para no mezclar el efecto del redondeo con el de la señal.

## 5. Composición de la cesta y línea base de cartera (propuesta, a aprobar)
**Correlaciones** de retornos mensuales del TR (2014-01 → 2025-11, descriptivas; no se usa ningún rendimiento para elegir):

|  | GLD | SPY | EFA | TLT | IEF | DBC | FXE | UUP |
|---|---|---|---|---|---|---|---|---|
| GLD | 1 | 0.07 | 0.19 | 0.38 | 0.41 | 0.12 | 0.45 | −0.46 |
| SPY |  | 1 | **0.84** | 0.12 | 0.11 | 0.39 | 0.26 | −0.33 |
| TLT |  |  |  | 1 | **0.93** | −0.33 | 0.17 | −0.24 |
| FXE |  |  |  |  |  |  | 1 | **−0.96** |

TLT/IEF (0.93) y FXE/UUP (−0.96) son prácticamente duplicados: **solo se elige uno de cada par**. Así la cesta queda en **6 ETFs**. Criterios a priori, sin mirar rendimientos:
- **Bonos: TLT.** Su volatilidad (~13–15 %) está cerca del objetivo del 15 %, así que el escalado actúa. Con IEF (~6–7 %), el tope de 1× dejaría el activo casi siempre **por debajo del riesgo objetivo**, que es lo mismo que hace MOP con futuros de bonos escalados por volatilidad.
- **Divisas: UUP** (cesta del dólar, más diversificada que el euro aislado). Alternativa equivalente: FXE. Hay que fijar una antes del ensayo.
- Cesta propuesta: **GLD, SPY, EFA, TLT, DBC, UUP** (N = 6). SPY/EFA siguen correlacionados (0.84), pero representan las dos regiones de renta variable de MOP.

**Regla de cartera (concreción necesaria de la especificación MOP para N activos):** peso del activo *i* = signo_i × mín(15 % / σ_i, 1) / N. Exposición bruta ≤ 1, sin apalancamiento, resto en efectivo al 0 %. El 15 % es un objetivo **por activo**; la volatilidad de la cartera será menor por diversificación.

**Líneas base:**
1. **Buy & Hold de cartera (la de los criterios):** la **misma cesta y el mismo tamaño por activo** |w_i| = mín(15 %/σ_i, 1)/N, **siempre largo**, con los mismos días de rebalanceo, costos, dividendos y retenciones (sin cortos, así que sin préstamo). Es exactamente "la estrategia sin el signo", y aísla el valor predictivo de la señal temporal.
2. **Igual exposición:** la línea base 1 escalada por *k* = media(Σ|w_estrategia|) / media(Σ|w_base|) en el periodo fuera de muestra (≈ 1 por construcción).
3. **Informativa (no entra en los criterios):** cartera equiponderada 1/N, totalmente invertida y rebalanceada mensualmente.

## 5bis. APROBADO por el usuario (2026-11-29), con tres ajustes, antes de escribir el código del ensayo 5
- **Cesta fija:** GLD, SPY, EFA, TLT, DBC, UUP (N = 6). No se elimina ningún activo a posteriori.
- **Fuente:** Yahoo + verificación cruzada con Nasdaq (2016–2025) + huellas SHA-256. No hace falta esperar a Tiingo.
- **Costos:** escenario base (5 bps por lado, préstamo 1.0 %/año) y conservador (15 bps, 2.5 %/año), efectivo al 0 %, acciones fraccionarias.
- **Ajuste 1, asimetría fiscal:** los **largos** cobran **+0.70 × D_t** (retención del 30 %); los **cortos** pagan el *payment in lieu* **completo, −1.00 × D_t**.
- **Ajuste 2, líneas base de los criterios:**
  1. **Valor de la señal:** la misma cesta con el mismo escalado por volatilidad, **siempre larga**. Tiene la misma exposición bruta diaria que la estrategia, porque el signo es siempre +1 o −1. Sustituye al "Buy & Hold" en los criterios de Sharpe, MaxDD, Calmar y CAGR.
  2. **Pasiva de igual exposición:** cartera **equiponderada 1/N**, rebalanceada en las mismas fechas y escalada a `mean(|exposición|)` de la estrategia.
- **Ajuste 3, operabilidad:** **DBC y UUP son *publicly traded partnerships* (PTP) que emiten K-1** y, para no residentes en EE. UU., están sujetas a la retención del IRS §1446(f) sobre los ingresos brutos de la venta. **Son válidas para esta evaluación de investigación, pero no son operables directamente en una cuenta real desde Perú.** Si el ensayo se aprobara, habría que sustituirlas por vehículos equivalentes operables, lo que exigiría una nueva verificación.
- **Motor de cartera agnóstico al activo** (se reutilizará en una fase posterior sobre cripto al contado).

## 6. Lo que falta antes del ensayo 5 (tras aprobar este documento)
1. Fijar UUP o FXE.
2. Aprobar los costos (incluida la retención del 30 %), las fraccionarias, la regla de cartera y las líneas base.
3. Construir el **backtest de cartera multi-activo** (capital compartido, dividendos con signo, retención, préstamo de títulos y efectivo al 0 %), el ejecutor del ensayo 5 y el **comprobador automático de todos los criterios** (incluida la sensibilidad ±20 % y los años positivos), con pruebas de truncamiento y mutaciones, **antes** de ver ningún resultado.
4. Periodo fuera de muestra previsto: ~2015-01 → 2025-11-26 (calentamiento de 252 sesiones desde 2014-01-02).
