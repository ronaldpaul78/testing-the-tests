# Diagnóstico previo al ensayo 5 (no cuenta como ensayo)

**Ventana:** XAU/USD en velas de 1 hora, 2013-01-02 → 2018-04-17 (31 760 velas): solo la ventana de entrenamiento inicial del ensayo 4. Ninguna etiqueta cierra después del corte (comprobado con `assert`). No se tocó el periodo fuera de muestra (2018-04 → 2025-11) ni el hold-out.
**Reproducir:** `.venv\Scripts\python experiments\diagnostico_2013_2018.py`

## 1. ¿Tendencia o reversión? → Ninguna de las dos
Ratio de varianzas de Lo-MacKinlay (>1 tendencia, <1 reversión), con z robusto:

| Horizonte | 2 h | 4 h | 8 h | 12 h | 24 h | 48 h | 96 h |
|---|---|---|---|---|---|---|---|
| VR | 1.008 | 1.004 | 1.011 | 1.018 | 1.040 | 1.038 | 1.043 |
| z | +0.64 | +0.19 | +0.36 | +0.49 | +0.79 | +0.57 | +0.48 |

Ningún horizonte es significativo (|z| < 1). **En 1 hora, el oro de 2013-2018 se comporta como un paseo aleatorio** entre 2 horas y 4 días. No hay ni tendencia ni reversión que explotar a esas escalas.

## 2. ¿Alguna feature informa sobre el resultado? → No
4 731 eventos CUSUM; resultado de la operación del lado Kalman (TP 4 / SL 2 ATR, 48 velas).
- Acierto: lado Kalman 37.5 %, siempre largo 33.8 %, azar con 2:1 ≈ 33 %.
- AUC de cada feature (0.50 = sin información), con IC 95 % por bootstrap: **todas entre 0.482 y 0.511.**
- Solo `hurst_500` tiene un IC que excluye 0.5 (AUC 0.482), y **en sentido contrario** a la hipótesis del ensayo 3: más persistencia → algo peor. Con 12 features se esperan ~0.6 falsos positivos al 5 %, así que es compatible con el azar.

Esto explica por qué el meta-modelo dio AUC 0.50-0.53 en los cuatro ensayos: **las features no contienen la información**, no es un problema del modelo.

## 3. ¿Sesión, volatilidad o lado? → Diferencias pequeñas o sesgadas
- Acierto por sesión de entrada: entre 35.7 % y 40.1 % (error estándar ≈ 1.3-2.6 puntos según el grupo): dentro del ruido.
- Por tercil de volatilidad: 36.4 % / 36.4 % / 39.6 % (alta): diferencia pequeña.
- Retorno medio antes de costos: **cortos +0.127 R, largos −0.032 R.** Refleja el mercado bajista de 2013-2015 de esta ventana; elegir el lado por esto sería sesgo retrospectivo (lo contrario de lo que ocurrió después).
- Beneficio bruto medio ≈ +0.05 R por operación frente a un costo conservador ≈ 0.064 R: **el margen antes de costos es menor que los costos.**

## Conclusión
Con las features actuales (todas derivadas del precio intradía), en horizontes de 2 horas a 4 días, **no hay estructura explotable** en el oro: ni tendencia, ni reversión, ni variables con poder predictivo. Ajustar barreras, filtros, umbrales o la temporalidad intradía **no puede arreglar** una ausencia de información. El ensayo 5 debe cambiar **la fuente de la ventaja**, no los parámetros.

Direcciones con fundamento a priori (no derivadas de estos datos):
1. **Momentum de series temporales en horizontes largos** (de 1 a 12 meses, en velas diarias). Está documentado en materias primas, incluido el oro, en la literatura académica (p. ej. Moskowitz, Ooi y Pedersen, 2012). Los costos serían despreciables frente al tamaño de las operaciones. Implica un bot de baja frecuencia, no intradía.
2. **Información no derivada del precio:** tipos reales de EE. UU. (bono a 10 años menos inflación esperada), dólar, posicionamiento (COT), flujos de ETF. Hoy no tenemos estas series con historia suficiente en MT5.
3. **Aceptar que no hay ventaja** con el enfoque actual y no operar con dinero real hasta encontrarla.
