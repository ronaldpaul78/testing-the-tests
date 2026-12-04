# Ensayo 5 — Reporte (momentum de series temporales, 6 ETFs, D1)

Fuera de muestra: **2015-01-05 14:30:00+00:00 → 2025-11-26 14:30:00+00:00** (2742 sesiones). Primera decisión: 2015-01-02 14:30:00+00:00. V[SR] diario (ensayos 1–4): 0.001286; n_trials = 5.

## Veredicto: RECHAZADO

## Escenario base

| Métrica | Estrategia | Valor de la señal (siempre larga) | Pasiva 1/N igual exposición |
|---|---|---|---|
| Sharpe anualizado | 0.121 | 0.736 | 0.823 |
| Sortino anualizado | 0.165 | 1.013 | 1.144 |
| CAGR | 0.77% | 5.05% | 6.05% |
| Retorno total | 8.74% | 70.98% | 89.61% |
| Máx. drawdown | 17.79% | 15.34% | 15.00% |
| Calmar | 0.043 | 0.329 | 0.403 |
| PSR | 0.655 | 0.991 | 0.996 |
| DSR | 0.033 | 0.991 | 0.996 |

Exposición bruta media: 0.926; operaciones: 786; decisiones: 130; fracción de tiempo en largo: 64.1%.
Costos acumulados (fracción del capital inicial): negociación 0.0158, préstamo 0.0340, distribuciones netas +0.0079.

| Criterio | Valor | Umbral | ¿Cumple? |
|---|---|---|---|
| DSR | 0.033 | > 0.95 | ❌ |
| Sharpe vs valor de la señal | 0.121 vs 0.736 | mayor | ❌ |
| Sharpe vs pasiva igual exposición | 0.121 vs 0.823 | mayor | ❌ |
| MaxDD | 17.79% vs 15.34% | ≤ 11.51% | ❌ |
| Calmar | 0.043 vs 0.329 | ≥ 0.411 | ❌ |
| CAGR | 0.77% vs 5.05% | ≥ 2.52% y > 0 | ❌ |
| Años positivos | 7/11 = 63.6% | ≥ 60% | ✅ |
| Sensibilidad ±20 % | caída máx. 179.9% | < 25% en las 8 | ❌ |

| Sensibilidad | Sharpe canónico (misma ventana) | Sharpe perturbado | Caída |
|---|---|---|---|
| L = 202 | 0.121 | 0.059 | +51.2% |
| L = 302 | 0.109 | 0.158 | -45.6% |
| com = 48 | 0.121 | 0.130 | -7.6% |
| com = 72 | 0.121 | 0.114 | +5.5% |
| σ* = 0.12 | 0.121 | 0.123 | -1.7% |
| σ* = 0.18 | 0.121 | 0.123 | -1.6% |
| cada 17 sesiones | 0.121 | -0.097 | +179.9% |
| cada 25 sesiones | 0.121 | 0.159 | -31.2% |

| Año | Estrategia | Valor de la señal | Pasiva |
|---|---|---|---|
| 2015 | +3.17% | -5.69% | -5.43% |
| 2016 | -8.24% | +6.31% | +7.15% |
| 2017 | +1.49% | +10.05% | +9.27% |
| 2018 | -3.65% | -4.52% | -4.30% |
| 2019 | +1.44% | +15.46% | +15.19% |
| 2020 | -4.42% | +0.49% | +9.41% |
| 2021 | +2.37% | +10.33% | +11.35% |
| 2022 | +3.49% | -5.47% | -6.24% |
| 2023 | -0.10% | +7.11% | +8.08% |
| 2024 | +5.77% | +9.40% | +8.50% |
| 2025 | +8.22% | +14.45% | +15.97% |

## Escenario conservador

| Métrica | Estrategia | Valor de la señal (siempre larga) | Pasiva 1/N igual exposición |
|---|---|---|---|
| Sharpe anualizado | -0.004 | 0.728 | 0.817 |
| Sortino anualizado | -0.005 | 1.001 | 1.136 |
| CAGR | -0.02% | 4.99% | 6.01% |
| Retorno total | -0.26% | 69.93% | 88.86% |
| Máx. drawdown | 21.10% | 15.35% | 15.01% |
| Calmar | -0.001 | 0.325 | 0.401 |
| PSR | 0.495 | 0.991 | 0.996 |
| DSR | 0.012 | 0.991 | 0.996 |

Exposición bruta media: 0.926; operaciones: 786; decisiones: 130; fracción de tiempo en largo: 64.1%.
Costos acumulados (fracción del capital inicial): negociación 0.0454, préstamo 0.0816, distribuciones netas +0.0075.

| Criterio | Valor | Umbral | ¿Cumple? |
|---|---|---|---|
| DSR | 0.012 | > 0.95 | ❌ |
| Sharpe vs valor de la señal | -0.004 vs 0.728 | mayor | ❌ |
| Sharpe vs pasiva igual exposición | -0.004 vs 0.817 | mayor | ❌ |
| MaxDD | 21.10% vs 15.35% | ≤ 11.51% | ❌ |
| Calmar | -0.001 vs 0.325 | ≥ 0.406 | ❌ |
| CAGR | -0.02% vs 4.99% | ≥ 2.49% y > 0 | ❌ |
| Años positivos | 7/11 = 63.6% | ≥ 60% | ✅ |
| Sensibilidad ±20 % | Sharpe canónico ≤ 0 | < 25% en las 8 | ❌ |

| Sensibilidad | Sharpe canónico (misma ventana) | Sharpe perturbado | Caída |
|---|---|---|---|
| L = 202 | -0.004 | -0.074 | +nan% |
| L = 302 | -0.014 | 0.033 | +nan% |
| com = 48 | -0.004 | 0.005 | +nan% |
| com = 72 | -0.004 | -0.010 | +nan% |
| σ* = 0.12 | -0.004 | -0.005 | +nan% |
| σ* = 0.18 | -0.004 | -0.000 | +nan% |
| cada 17 sesiones | -0.004 | -0.230 | +nan% |
| cada 25 sesiones | -0.004 | 0.038 | +nan% |

| Año | Estrategia | Valor de la señal | Pasiva |
|---|---|---|---|
| 2015 | +2.08% | -5.82% | -5.54% |
| 2016 | -9.21% | +6.25% | +7.12% |
| 2017 | +0.55% | +10.03% | +9.25% |
| 2018 | -4.27% | -4.54% | -4.32% |
| 2019 | +0.56% | +15.42% | +15.16% |
| 2020 | -4.96% | +0.40% | +9.36% |
| 2021 | +1.59% | +10.29% | +11.32% |
| 2022 | +2.56% | -5.52% | -6.28% |
| 2023 | -0.86% | +7.06% | +8.05% |
| 2024 | +5.28% | +9.36% | +8.48% |
| 2025 | +7.58% | +14.38% | +15.95% |
