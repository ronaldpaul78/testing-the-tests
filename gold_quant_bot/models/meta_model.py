"""Meta-labeling (López de Prado) con LightGBM dentro del walk-forward (SPEC §3.4).

Un modelo primario decide el lado (largo/corto) y la Triple Barrera etiqueta cada
evento. El meta-modelo aprende P(la operación termina en ganancia | features en t)
y solo se opera cuando esa probabilidad supera un umbral.

Reglas anti-fuga:
- Cada bloque fuera de muestra se predice con un modelo entrenado solo con
  eventos cuyas etiquetas se resolvieron antes de `inicio_test − embargo`
  (`models.cv.WalkForward`).
- Los features que necesitan ajuste (p. ej. el HMM de régimen) se recalculan por
  bloque mediante `fold_features`, que solo recibe los eventos de entrenamiento.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from gold_quant_bot.models.cv import WalkForward, label_intervals
from gold_quant_bot.models.regime import filter_regime_probs, fit_regime_hmm

FoldFeatures = Callable[[pd.DatetimeIndex, pd.Timestamp], pd.DataFrame]


@dataclass(frozen=True)
class MetaModelConfig:
    """Hiperparámetros del meta-modelo. Cambiarlos es un experimento (SPEC §6)."""

    threshold: float = 0.55
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold debe estar en (0, 1)")


@dataclass(frozen=True)
class MetaModel:
    """Meta-modelo entrenado y congelado."""

    columns: tuple[str, ...]
    estimator: LGBMClassifier

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidad de ganancia por fila, con las mismas columnas del entrenamiento."""
        return self.estimator.predict_proba(X[list(self.columns)])[:, 1]


def fit_meta_model(X: pd.DataFrame, y: pd.Series, config: MetaModelConfig) -> MetaModel:
    """Entrena LightGBM de forma determinista sobre la ventana de entrenamiento."""
    if not X.index.equals(y.index):
        raise ValueError("X e y deben compartir índice")
    classes = set(np.unique(y.to_numpy()))
    if classes != {0, 1}:
        raise ValueError("El entrenamiento necesita ejemplos de las dos clases (0 y 1)")
    estimator = LGBMClassifier(
        objective="binary",
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        min_child_samples=config.min_child_samples,
        subsample=config.subsample,
        subsample_freq=1,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        random_state=config.seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
    )
    estimator.fit(X, y.astype(int))
    return MetaModel(columns=tuple(str(c) for c in X.columns), estimator=estimator)


def walk_forward_meta(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    splitter: WalkForward,
    config: MetaModelConfig,
    fold_features: FoldFeatures | None = None,
) -> pd.DataFrame:
    """Predicciones fuera de muestra del meta-modelo, bloque a bloque.

    Parámetros:
        features: features causales indexadas por vela (incluye las de los eventos).
        labels: salida de `triple_barrier_labels` (necesita `t_exit` y `ret`).
        fold_features: función opcional (eventos_train, inicio_test) -> DataFrame
            de features extra, ajustadas solo con el pasado.

    Devuelve, por evento de prueba: `prob`, `take` (prob >= umbral), `meta_label`
    real y `fold`.
    """
    for col in ("t_exit", "ret"):
        if col not in labels.columns:
            raise ValueError(f"Las etiquetas necesitan la columna {col!r}")
    missing = labels.index.difference(features.index)
    if len(missing) > 0:
        raise ValueError(f"Hay {len(missing)} eventos etiquetados sin features")

    events = labels.index
    X = features.loc[events]
    y = (labels["ret"] > 0).astype(int)
    intervals = label_intervals(labels)

    parts: list[pd.DataFrame] = []
    for fold, (train, test) in enumerate(splitter.split(intervals)):
        X_fold = X
        if fold_features is not None:
            extra = fold_features(events[train], events[test[0]])
            clash = set(extra.columns) & set(X.columns)
            if clash:
                raise ValueError(f"fold_features repite columnas existentes: {sorted(clash)}")
            X_fold = X.join(extra.reindex(events))
        model = fit_meta_model(X_fold.iloc[train], y.iloc[train], config)
        prob = model.predict_proba(X_fold.iloc[test])
        parts.append(
            pd.DataFrame(
                {
                    "prob": prob,
                    "take": prob >= config.threshold,
                    "meta_label": y.iloc[test].to_numpy(),
                    "fold": fold,
                },
                index=events[test],
            )
        )
    return pd.concat(parts)


def regime_fold_features(returns: pd.Series, n_states: int = 2, seed: int = 0) -> FoldFeatures:
    """Crea un `fold_features` que entrena el HMM de régimen solo con el pasado.

    El HMM se ajusta con los retornos hasta el último evento de entrenamiento y
    luego se aplica el filtro forward (causal) a toda la serie.
    """

    def build(train_events: pd.DatetimeIndex, test_start: pd.Timestamp) -> pd.DataFrame:
        if train_events.max() >= test_start:
            raise ValueError("Hay eventos de entrenamiento posteriores al inicio del test")
        frame = returns.to_frame("log_ret")
        model = fit_regime_hmm(frame.loc[: train_events.max()], n_states=n_states, seed=seed)
        return filter_regime_probs(model, frame)

    return build
