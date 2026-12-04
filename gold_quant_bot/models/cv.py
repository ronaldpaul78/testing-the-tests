"""Validación cruzada purgada con embargo (López de Prado), SPEC §3.4.

Cada muestra i tiene un intervalo de información [t0_i, t1_i]: t0 es la vela en que
se decide (índice del evento) y t1 la salida de su etiqueta (`t_exit`). Dos
muestras comparten información si sus intervalos se solapan.

- Purga: se quita del entrenamiento toda muestra cuyo intervalo se solape con el
  bloque de prueba.
- Embargo: además se quita lo que empieza justo después del bloque de prueba, en
  `(fin_test, fin_test + embargo]`, para cubrir la correlación serial de features.
  Debe ser >= barrera vertical (`embargo_for`).

Los índices devueltos son posiciones (enteros) sobre la serie de intervalos.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from gold_quant_bot.models.labeling import BarrierConfig

Split = tuple[np.ndarray, np.ndarray]


def embargo_for(config: BarrierConfig, bar: pd.Timedelta) -> pd.Timedelta:
    """Embargo mínimo exigido por la SPEC: la duración de la barrera vertical."""
    return config.max_holding * pd.Timedelta(bar)


def label_intervals(labels: pd.DataFrame) -> pd.Series:
    """Serie t0 -> t1 a partir de la salida de `triple_barrier_labels`."""
    if "t_exit" not in labels.columns:
        raise ValueError("Las etiquetas deben incluir la columna 't_exit'")
    return pd.Series(labels["t_exit"].to_numpy(), index=labels.index, name="t_exit")


def _validated(intervals: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    index = intervals.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("El índice debe ser un DatetimeIndex con zona horaria UTC")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("El índice debe estar ordenado y sin duplicados")
    t1 = pd.DatetimeIndex(intervals.to_numpy())
    if t1.isna().any():
        raise ValueError("Hay intervalos sin fecha de salida (NaT)")
    if t1.tz is None:
        t1 = t1.tz_localize("UTC")
    t0_ns = index.tz_convert("UTC").as_unit("ns").asi8
    t1_ns = t1.tz_convert("UTC").as_unit("ns").asi8
    if (t1_ns < t0_ns).any():
        raise ValueError("Hay etiquetas cuya salida es anterior a su entrada")
    return t0_ns, t1_ns


def _embargo_ns(embargo: pd.Timedelta) -> int:
    value = pd.Timedelta(embargo)
    if value < pd.Timedelta(0):
        raise ValueError("El embargo no puede ser negativo")
    return int(value.as_unit("ns").value)


class PurgedKFold:
    """K-Fold con bloques de prueba contiguos, purga y embargo posterior."""

    def __init__(self, n_splits: int, embargo: pd.Timedelta) -> None:
        if n_splits < 2:
            raise ValueError("n_splits debe ser >= 2")
        self.n_splits = n_splits
        self._embargo_ns = _embargo_ns(embargo)

    def split(self, intervals: pd.Series) -> Iterator[Split]:
        t0, t1 = _validated(intervals)
        n = len(t0)
        if n < self.n_splits:
            raise ValueError("Hay menos muestras que particiones")
        positions = np.arange(n)
        for test in np.array_split(positions, self.n_splits):
            test_start = t0[test[0]]
            test_end = t1[test].max()
            overlapping = (t0 <= test_end) & (t1 >= test_start)
            embargoed = (t0 > test_end) & (t0 <= test_end + self._embargo_ns)
            train_mask = ~(overlapping | embargoed)
            train_mask[test] = False
            yield positions[train_mask], test


class WalkForward:
    """Walk-forward: se entrena solo con etiquetas ya resueltas antes del test.

    El conjunto posterior al primer bloque de entrenamiento (`min_train` muestras)
    se divide en `n_splits` bloques de prueba consecutivos. Para cada bloque, el
    entrenamiento son las muestras anteriores cuya etiqueta terminó antes de
    `inicio_test - embargo`. Con `max_train` la ventana es móvil; si no, expansiva.
    """

    def __init__(
        self,
        n_splits: int,
        min_train: int,
        embargo: pd.Timedelta,
        max_train: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits debe ser >= 1")
        if min_train < 1:
            raise ValueError("min_train debe ser >= 1")
        if max_train is not None and max_train < 1:
            raise ValueError("max_train debe ser >= 1")
        self.n_splits = n_splits
        self.min_train = min_train
        self.max_train = max_train
        self._embargo_ns = _embargo_ns(embargo)

    def split(self, intervals: pd.Series) -> Iterator[Split]:
        t0, t1 = _validated(intervals)
        n = len(t0)
        if n - self.min_train < self.n_splits:
            raise ValueError("No hay datos suficientes tras min_train para los bloques de prueba")
        positions = np.arange(n)
        for test in np.array_split(positions[self.min_train :], self.n_splits):
            cutoff = t0[test[0]] - self._embargo_ns
            train = positions[: test[0]][t1[: test[0]] < cutoff]
            if self.max_train is not None:
                train = train[-self.max_train :]
            if len(train) == 0:
                raise ValueError(
                    "Un bloque quedó sin entrenamiento: aumenta min_train o reduce el embargo"
                )
            yield train, test
