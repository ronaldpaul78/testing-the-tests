"""Detección de régimen: HMM gaussiano y exponente de Hurst (SPEC §3.3).

Reglas anti-fuga:
- El HMM se ENTRENA solo con la ventana in-sample que recibe `fit_regime_hmm`
  (incluido el escalado: media y desviación se calculan solo con esos datos).
- La INFERENCIA usa exclusivamente el filtro forward:
  P(estado_t | x_1..x_t). Nunca `predict()` (Viterbi) ni `predict_proba()`
  (forward-backward) de hmmlearn, que usan observaciones futuras.
- Los estados se reordenan por varianza ascendente de la columna de referencia,
  para que "estado 0" signifique "baja volatilidad" en todas las ventanas.
- Hurst se calcula en una ventana móvil que termina en t.

Elección de variables: el HMM es gaussiano, así que conviene alimentarlo con
variables aproximadamente gaussianas (retornos logarítmicos). Medido con datos
sintéticos de dos regímenes: solo con retornos acierta el 99 % fuera de muestra;
añadiendo |retorno| (distribución plegada, asimétrica) baja al 84 % y el modelo
cambia de estado constantemente. No uses |retorno| ni ATR crudo sin transformar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

MIN_SAMPLES_PER_STATE = 20


@dataclass(frozen=True)
class RegimeModel:
    """Parámetros congelados de un HMM ya entrenado, con estados en orden canónico."""

    columns: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray  # (n_states, n_features), en espacio escalado
    covars: np.ndarray  # (n_states, n_features), varianzas diagonales escaladas

    @property
    def n_states(self) -> int:
        return int(self.startprob.size)

    def scale(self, X: pd.DataFrame) -> np.ndarray:
        """Escala con la media/desviación del entrenamiento (nunca con datos nuevos)."""
        values = X[list(self.columns)].to_numpy(dtype=float)
        return (values - self.mean) / self.std

    def state_variance(self, column: str) -> np.ndarray:
        """Varianza de `column` en cada estado, en unidades originales."""
        j = self.columns.index(column)
        return self.covars[:, j] * self.std[j] ** 2


def fit_regime_hmm(
    X: pd.DataFrame,
    n_states: int = 2,
    *,
    order_by: str | None = None,
    seed: int = 0,
    n_iter: int = 200,
) -> RegimeModel:
    """Entrena un HMM gaussiano diagonal sobre la ventana in-sample `X`.

    Las filas con NaN se descartan. `order_by` (por defecto, la primera columna)
    define el orden canónico de los estados por varianza ascendente.
    """
    if n_states < 2:
        raise ValueError("n_states debe ser >= 2")
    clean = X.dropna()
    if len(clean) < MIN_SAMPLES_PER_STATE * n_states:
        raise ValueError(
            f"Se necesitan al menos {MIN_SAMPLES_PER_STATE * n_states} filas sin NaN"
        )
    columns = tuple(str(c) for c in clean.columns)
    reference = order_by if order_by is not None else columns[0]
    if reference not in columns:
        raise KeyError(f"order_by={reference!r} no está entre las columnas")

    values = clean.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    if (std <= 0).any():
        raise ValueError("Hay columnas constantes en la ventana de entrenamiento")
    Z = (values - mean) / std

    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        random_state=seed,
    )
    hmm.fit(Z)
    variances = np.diagonal(hmm.covars_, axis1=1, axis2=2)
    order = np.argsort(variances[:, columns.index(reference)], kind="stable")

    return RegimeModel(
        columns=columns,
        mean=mean,
        std=std,
        startprob=hmm.startprob_[order].copy(),
        transmat=hmm.transmat_[np.ix_(order, order)].copy(),
        means=hmm.means_[order].copy(),
        covars=variances[order].copy(),
    )


def filter_regime_probs(model: RegimeModel, X: pd.DataFrame) -> pd.DataFrame:
    """Probabilidades filtradas P(estado_t | x_1..x_t) y estado más probable.

    Una fila con NaN no aporta evidencia: solo se propaga la transición.
    """
    Z = model.scale(X)
    n, k = Z.shape[0], model.n_states
    log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * model.covars), axis=1)
    inv_var = 1.0 / model.covars

    probs = np.empty((n, k))
    alpha: np.ndarray | None = None
    for t in range(n):
        prior = model.startprob if alpha is None else alpha @ model.transmat
        row = Z[t]
        if np.isnan(row).any():
            alpha = prior
        else:
            log_emission = log_norm - 0.5 * np.sum((row - model.means) ** 2 * inv_var, axis=1)
            with np.errstate(divide="ignore"):
                weights = np.log(prior) + log_emission
            weights -= weights.max()
            unnorm = np.exp(weights)
            alpha = unnorm / unnorm.sum()
        probs[t] = alpha

    out = pd.DataFrame(probs, index=X.index, columns=[f"regime_p{i}" for i in range(k)])
    out["regime_state"] = probs.argmax(axis=1)
    return out


def rolling_hurst(series: pd.Series, window: int = 500, max_lag: int = 20) -> pd.Series:
    """Exponente de Hurst móvil por el método de la varianza de diferencias.

    Para cada retardo k, sigma_k = desviación de (x_t - x_{t-k}); H es la pendiente
    de log(sigma_k) frente a log(k). Cada valor usa solo las `window` observaciones
    que terminan en t. Aplícalo a log-precios (niveles), no a retornos.
    """
    if max_lag < 2:
        raise ValueError("max_lag debe ser >= 2")
    if window <= max_lag + 10:
        raise ValueError("window debe ser bastante mayor que max_lag")
    lags = np.arange(2, max_lag + 1)
    span = window - max_lag
    log_std = np.column_stack(
        [
            (series - series.shift(int(lag)))
            .rolling(span, min_periods=span)
            .std()
            .to_numpy(dtype=float)
            for lag in lags
        ]
    )
    x = np.log(lags)
    x_centered = x - x.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(np.where(log_std > 0, log_std, np.nan))
        # Suma fila a fila (no `@`): BLAS reparte el cálculo según el número de filas y
        # el resultado cambiaría en el último bit al truncar la serie.
        y_centered = y - y.mean(axis=1, keepdims=True)
        slope = (y_centered * x_centered).sum(axis=1) / float((x_centered**2).sum())
    return pd.Series(slope, index=series.index, name=f"hurst_{window}")
