"""Filtros de Kalman causales (SPEC §3.2): solo filtering, nunca smoothing.

Cada salida en t usa observaciones hasta t inclusive. Si una observación falta
(NaN), el filtro solo predice y sus salidas de innovación quedan en NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_trend(
    series: pd.Series,
    process_var: float = 1e-4,
    obs_var: float = 1e-2,
) -> pd.DataFrame:
    """Modelo de tendencia local lineal: estado [nivel, velocidad].

    x_t = F x_{t-1} + w,  F = [[1, 1], [0, 1]],  w ~ N(0, q·Q_ca)
    y_t = nivel_t + v,    v ~ N(0, r)

    Salidas: nivel y velocidad filtrados, innovación (y_t - ŷ_t|t-1), su
    desviación típica y el z-score de la innovación.
    """
    if process_var <= 0 or obs_var <= 0:
        raise ValueError("Las varianzas deben ser positivas")
    y = series.to_numpy(dtype=float)
    n = y.size
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = process_var * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]])
    H = np.array([1.0, 0.0])

    level = np.full(n, np.nan)
    velocity = np.full(n, np.nan)
    innovation = np.full(n, np.nan)
    innovation_std = np.full(n, np.nan)

    x: np.ndarray | None = None
    P = np.eye(2)
    for t in range(n):
        if x is None:
            if np.isnan(y[t]):
                continue
            # Inicialización con la primera observación disponible.
            x = np.array([y[t], 0.0])
            P = np.diag([obs_var, 1.0])
            level[t], velocity[t] = x
            continue
        x = F @ x
        P = F @ P @ F.T + Q
        if not np.isnan(y[t]):
            s = float(H @ P @ H + obs_var)
            resid = y[t] - float(H @ x)
            gain = (P @ H) / s
            x = x + gain * resid
            P = P - np.outer(gain, H @ P)
            innovation[t] = resid
            innovation_std[t] = np.sqrt(s)
        level[t], velocity[t] = x

    out = pd.DataFrame(
        {
            "kf_level": level,
            "kf_velocity": velocity,
            "kf_innov": innovation,
            "kf_innov_std": innovation_std,
        },
        index=series.index,
    )
    out["kf_zscore"] = out["kf_innov"] / out["kf_innov_std"]
    return out


def kalman_regression(
    y: pd.Series,
    x: pd.Series,
    delta: float = 1e-5,
    obs_var: float = 1e-3,
) -> pd.DataFrame:
    """Regresión dinámica y_t = alfa_t + beta_t · x_t + e_t (p. ej. log XAU ~ log DXY).

    Estado [alfa, beta] como paseo aleatorio con covarianza delta/(1-delta)·I.
    El residuo se calcula con el estado previo (innovación), para que no use y_t
    en su propia predicción.
    """
    if not 0 < delta < 1 or obs_var <= 0:
        raise ValueError("delta debe estar en (0, 1) y obs_var ser positiva")
    if not y.index.equals(x.index):
        raise ValueError("y y x deben compartir índice (alinéalos antes)")
    ys = y.to_numpy(dtype=float)
    xs = x.to_numpy(dtype=float)
    n = ys.size
    Q = delta / (1.0 - delta) * np.eye(2)

    alpha = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    spread = np.full(n, np.nan)
    spread_std = np.full(n, np.nan)

    state = np.zeros(2)
    P = np.eye(2)
    started = False
    for t in range(n):
        if started:
            P = P + Q
        if np.isnan(ys[t]) or np.isnan(xs[t]):
            if started:
                alpha[t], beta[t] = state
            continue
        h = np.array([1.0, xs[t]])
        s = float(h @ P @ h + obs_var)
        resid = ys[t] - float(h @ state)
        gain = (P @ h) / s
        state = state + gain * resid
        P = P - np.outer(gain, h @ P)
        if started:
            # La primera innovación procede de un estado arbitrario: se descarta.
            spread[t] = resid
            spread_std[t] = np.sqrt(s)
        started = True
        alpha[t], beta[t] = state

    out = pd.DataFrame(
        {
            "kr_alpha": alpha,
            "kr_beta": beta,
            "kr_spread": spread,
            "kr_spread_std": spread_std,
        },
        index=y.index,
    )
    out["kr_zscore"] = out["kr_spread"] / out["kr_spread_std"]
    return out
