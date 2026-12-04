"""DELIBERATELY LEAKY — methodological ablation only. Never import outside gold_quant_bot/paper.

Componentes con fuga temporal deliberada usados únicamente para medir cuánto
rendimiento ficticio fabrica cada salvaguarda anti-fuga al relajarla:
- `kalman_rts_trend`: suavizador Rauch-Tung-Striebel (mira t+1..T hacia atrás).
- `hmm_smooth_probs`: inferencia forward-backward (`GaussianHMM.predict_proba`).
- `UnpurgedKFold`: K-Fold secuencial sin purga ni embargo.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.model_selection import KFold

from gold_quant_bot.models.regime import RegimeModel


class UnpurgedKFold:
    """K-Fold sin purga ni embargo que entrena con eventos solapados y futuros."""

    def __init__(self, n_splits: int = 5) -> None:
        if n_splits < 2:
            raise ValueError("n_splits debe ser >= 2")
        self.n_splits = n_splits

    def split(self, intervals: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Devuelve pares `(train_idx, test_idx)` cronológicos sin purgar el futuro."""
        n = len(intervals)
        if n < self.n_splits:
            raise ValueError("Hay menos muestras que particiones")
        splitter = KFold(n_splits=self.n_splits, shuffle=False)
        for train_idx, test_idx in splitter.split(np.arange(n)):
            yield np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)


def kalman_rts_trend(
    series: pd.Series,
    process_var: float = 1e-4,
    obs_var: float = 1e-2,
) -> pd.DataFrame:
    """Suavizador Rauch-Tung-Striebel del modelo lineal local [nivel, velocidad].

    La pasada hacia delante replica bit a bit a `features.kalman.kalman_trend`; la
    pasada hacia atrás propaga observaciones futuras hasta el primer dato válido.
    Las innovaciones (`kf_innov`, `kf_innov_std`, `kf_zscore`) se conservan del filtro.
    """
    if process_var <= 0 or obs_var <= 0:
        raise ValueError("Las varianzas deben ser positivas")
    y = series.to_numpy(dtype=float)
    n = y.size
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = process_var * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]])
    H = np.array([1.0, 0.0])

    x_pred = np.full((n, 2), np.nan)
    x_filt = np.full((n, 2), np.nan)
    x_smooth = np.full((n, 2), np.nan)
    p_pred = np.full((n, 2, 2), np.nan)
    p_filt = np.full((n, 2, 2), np.nan)
    innovation = np.full(n, np.nan)
    innovation_std = np.full(n, np.nan)

    x: np.ndarray | None = None
    P = np.eye(2)
    first_obs = -1
    for t in range(n):
        if x is None:
            if np.isnan(y[t]):
                continue
            first_obs = t
            x = np.array([y[t], 0.0])
            P = np.diag([obs_var, 1.0])
            x_filt[t] = x
            p_filt[t] = P
            continue
        x = F @ x
        P = F @ P @ F.T + Q
        x_pred[t] = x
        p_pred[t] = P
        if not np.isnan(y[t]):
            s = float(H @ P @ H + obs_var)
            resid = y[t] - float(H @ x)
            gain = (P @ H) / s
            x = x + gain * resid
            P = P - np.outer(gain, H @ P)
            innovation[t] = resid
            innovation_std[t] = np.sqrt(s)
        x_filt[t] = x
        p_filt[t] = P

    if first_obs >= 0:
        x_smooth[n - 1] = x_filt[n - 1]
        p_smooth_next = p_filt[n - 1]
        for t in range(n - 2, first_obs - 1, -1):
            c_t = np.linalg.solve(p_pred[t + 1].T, F @ p_filt[t].T).T
            x_smooth[t] = x_filt[t] + c_t @ (x_smooth[t + 1] - x_pred[t + 1])
            p_smooth_next = p_filt[t] + c_t @ (p_smooth_next - p_pred[t + 1]) @ c_t.T

    out = pd.DataFrame(
        {
            "kf_level": x_smooth[:, 0],
            "kf_velocity": x_smooth[:, 1],
            "kf_innov": innovation,
            "kf_innov_std": innovation_std,
        },
        index=series.index,
    )
    out["kf_zscore"] = out["kf_innov"] / out["kf_innov_std"]
    return out


def hmm_smooth_probs(model: RegimeModel, X: pd.DataFrame) -> pd.DataFrame:
    """Inferencia forward-backward (`GaussianHMM.predict_proba`) usando toda la serie.

    Reconstruye un `GaussianHMM(covariance_type="diag")` a partir de un `RegimeModel`
    ya ajustado y ordenado. Las filas con NaN se omiten en `predict_proba` y conservan NaN.
    """
    Z = model.scale(X)
    n, k = Z.shape[0], model.n_states
    valid = ~np.isnan(Z).any(axis=1)

    probs = np.full((n, k), np.nan, dtype=float)
    states = np.full(n, np.nan, dtype=float)
    if bool(valid.any()):
        hmm = GaussianHMM(n_components=k, covariance_type="diag")
        hmm.startprob_ = model.startprob
        hmm.transmat_ = model.transmat
        hmm.means_ = model.means
        hmm.covars_ = model.covars
        probs[valid] = hmm.predict_proba(Z[valid])
        states[valid] = probs[valid].argmax(axis=1).astype(float)

    out = pd.DataFrame(probs, index=X.index, columns=[f"regime_p{i}" for i in range(k)])
    out["regime_state"] = states
    return out
