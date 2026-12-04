"""Experimento completo walk-forward y registro en `experiments/log.csv` (SPEC §6).

Cadena (todo fuera de muestra, sin tocar el hold-out sellado):
1. Features causales (`build_features`).
2. Eventos con el filtro CUSUM (umbral = `cusum_mult` × volatilidad móvil).
3. Modelo primario: el lado es el signo de la velocidad del Kalman en el evento.
4. Se descartan eventos cuya entrada (open de t+1) cae en una ventana de noticias.
5. Triple Barrera → meta-modelo LightGBM en walk-forward purgado, con el HMM de
   régimen reentrenado en cada bloque solo con el pasado.
6. Backtest con costos de los eventos que el meta-modelo acepta y, como línea base,
   de todos los eventos del modelo primario con los mismos costos.
7. Métricas, PSR y Deflated Sharpe con el número acumulado de ensayos del log.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gold_quant_bot.backtest.engine import CostModel, run_backtest, signals_from_predictions
from gold_quant_bot.backtest.metrics import PerformanceReport, evaluate_performance
from gold_quant_bot.data.news_filter import NewsCalendar, NewsFilterConfig, bar_block_mask
from gold_quant_bot.experiments.holdout import HoldoutSeal, assert_outside_holdout
from gold_quant_bot.features.pipeline import FeatureConfig, build_features
from gold_quant_bot.features.volatility import atr, log_returns
from gold_quant_bot.models.cv import WalkForward, embargo_for
from gold_quant_bot.models.events import cusum_events
from gold_quant_bot.models.labeling import BarrierConfig, triple_barrier_labels
from gold_quant_bot.models.meta_model import (
    MetaModelConfig,
    regime_fold_features,
    walk_forward_meta,
)
from gold_quant_bot.models.regime import rolling_hurst

DEFAULT_LOG_PATH = Path("experiments/log.csv")
DATA_SPREAD_COLUMNS = ("spread_close", "bid_close", "ask_close")
# Métricas que deben coincidir al reproducir un ensayo registrado.
REPRODUCED_METRICS = (
    "n_events",
    "n_trades",
    "sharpe_per_period",
    "profit_factor",
    "max_drawdown",
    "psr",
    "dsr",
    "baseline_sharpe_annualized",
    "baseline_n_trades",
)
LOG_COLUMNS = [
    "run_at",
    "git_commit",
    "git_dirty",
    "hypothesis",
    "data_start",
    "data_end",
    "oos_start",
    "n_events",
    "n_trials",
    "sharpe_per_period",
    "sharpe_annualized",
    "sortino_annualized",
    "profit_factor",
    "max_drawdown",
    "n_trades",
    "win_rate",
    "psr",
    "dsr",
    "baseline_sharpe_annualized",
    "baseline_max_drawdown",
    "baseline_n_trades",
    "config",
]


@dataclass(frozen=True)
class ExperimentConfig:
    """Todo lo que define un experimento. Cambiar un campo es una hipótesis (SPEC §6.5)."""

    hypothesis: str
    bar: pd.Timedelta = field(default_factory=lambda: pd.Timedelta("15min"))
    features: FeatureConfig = field(default_factory=FeatureConfig)
    barrier: BarrierConfig = field(default_factory=BarrierConfig)
    meta: MetaModelConfig = field(default_factory=MetaModelConfig)
    costs: CostModel = field(default_factory=CostModel)
    cusum_mult: float = 2.0
    vol_window: int = 96
    n_splits: int = 5
    min_train_frac: float = 0.4
    use_regime: bool = True
    regime_states: int = 2
    # Filtro de persistencia (ensayo 3): solo se operan eventos con Hurst > hurst_min.
    # None = desactivado, para que los ensayos anteriores sean reproducibles tal cual.
    hurst_min: float | None = None
    hurst_window: int = 500
    hurst_max_lag: int = 20
    # False (por defecto, como en los ensayos 1-4): se descartan spread_close/bid_close/
    # ask_close de los datos y el motor usa el CostModel conservador. El spread que
    # registra MT5 es el mínimo de la vela (o 0) y subestimaría los costos.
    use_data_spread: bool = False

    def __post_init__(self) -> None:
        if not self.hypothesis.strip():
            raise ValueError("Cada experimento necesita una hipótesis escrita")
        if self.hurst_min is not None and not 0.0 < self.hurst_min < 1.0:
            raise ValueError("hurst_min debe estar en (0, 1)")
        if not 0.1 <= self.min_train_frac <= 0.8:
            raise ValueError("min_train_frac debe estar entre 0.1 y 0.8")
        if self.cusum_mult <= 0 or self.vol_window < 10:
            raise ValueError("cusum_mult debe ser positivo y vol_window >= 10")

    def to_json(self) -> str:
        def default(obj: object) -> object:
            if isinstance(obj, pd.Timedelta):
                return str(obj)
            raise TypeError(type(obj).__name__)

        return json.dumps(dataclasses.asdict(self), default=default, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ExperimentConfig:
        """Reconstruye la configuración registrada en el log.

        Los campos que no existían cuando se registró un ensayo toman su valor por
        defecto, que está elegido para reproducir el comportamiento de entonces.
        """
        raw = json.loads(text)
        if "pipeline" in raw:
            raise ValueError(
                f"Este ensayo usa el pipeline {raw['pipeline']!r}: reprodúcelo con "
                f"{raw.get('script', 'su propio script')} --verificar"
            )
        nested = {
            "features": FeatureConfig,
            "barrier": BarrierConfig,
            "meta": MetaModelConfig,
            "costs": CostModel,
        }
        kwargs: dict[str, Any] = {}
        known = {f.name for f in dataclasses.fields(cls)}
        for key, value in raw.items():
            if key not in known:
                raise ValueError(f"Campo desconocido en la configuración: {key}")
            if key in nested:
                sub = nested[key]
                sub_known = {f.name for f in dataclasses.fields(sub)}
                unknown = set(value) - sub_known
                if unknown:
                    raise ValueError(f"Campos desconocidos en {key}: {sorted(unknown)}")
                fixed = {k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
                kwargs[key] = sub(**fixed)
            elif key == "bar":
                kwargs[key] = pd.Timedelta(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)


@dataclass(frozen=True)
class ExperimentResult:
    report: PerformanceReport
    baseline: PerformanceReport
    trades: pd.DataFrame
    bar_returns: pd.Series
    predictions: pd.DataFrame
    row: dict[str, Any]


def primary_side(features: pd.DataFrame, events: pd.DatetimeIndex) -> pd.Series:
    """Modelo primario: +1 si la tendencia de Kalman sube en el evento, −1 si baja."""
    velocity = features.loc[events, "kf_velocity"]
    return np.sign(velocity).astype(int).rename("side")


def _git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


def _trade_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    series = pd.Series(
        trades["net_ret"].to_numpy(dtype=float), index=pd.DatetimeIndex(trades["t_exit"])
    )
    return series.groupby(level=0).sum()


def _evaluate(
    bar_returns: pd.Series, trades: pd.DataFrame, n_trials: int, sharpe_variance: float
) -> PerformanceReport:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return evaluate_performance(
            bar_returns,
            _trade_series(trades),
            n_trials=n_trials,
            sharpe_variance=sharpe_variance,
        )


def run_experiment(
    ohlc: pd.DataFrame,
    config: ExperimentConfig,
    *,
    seal: HoldoutSeal,
    prior_log: pd.DataFrame | None = None,
    calendar: NewsCalendar | None = None,
    news_config: NewsFilterConfig | None = None,
) -> ExperimentResult:
    """Ejecuta el experimento completo sobre datos de investigación (fuera del hold-out)."""
    assert_outside_holdout(ohlc.index, seal)
    if not config.use_data_spread:
        ohlc = ohlc.drop(columns=list(DATA_SPREAD_COLUMNS), errors="ignore")
    features = build_features(ohlc, config.features)
    returns = log_returns(ohlc["close"])
    volatility = returns.rolling(config.vol_window, min_periods=config.vol_window).std()
    events = cusum_events(returns, config.cusum_mult * volatility)

    side = primary_side(features, events)
    events = events[side.to_numpy() != 0]
    if config.hurst_min is not None:
        # Hurst en la ventana que termina en t (causal). NaN (sin ventana completa) se descarta.
        hurst = rolling_hurst(
            np.log(ohlc["close"]), window=config.hurst_window, max_lag=config.hurst_max_lag
        )
        at_events = hurst.reindex(events).to_numpy()
        events = events[np.isfinite(at_events) & (at_events > config.hurst_min)]
    if calendar is not None:
        # La entrada ocurre al abrir la vela siguiente: se evalúa la vela que empieza en t+bar.
        entry_blocked = bar_block_mask(
            events + config.bar, config.bar, calendar, news_config or NewsFilterConfig()
        )
        events = events[~entry_blocked.to_numpy()]
    side = side.reindex(events)

    atr_series = atr(ohlc, config.features.atr_period)
    labels = triple_barrier_labels(ohlc, events, atr_series, config.barrier, side=side)
    if len(labels) < 100:
        raise ValueError(f"Solo hay {len(labels)} eventos etiquetados: datos insuficientes")
    splitter = WalkForward(
        n_splits=config.n_splits,
        min_train=int(len(labels) * config.min_train_frac),
        embargo=embargo_for(config.barrier, config.bar),
    )
    fold_features = (
        regime_fold_features(returns, n_states=config.regime_states, seed=config.meta.seed)
        if config.use_regime
        else None
    )
    predictions = walk_forward_meta(features, labels, splitter, config.meta, fold_features)

    oos_start = predictions.index.min()
    oos_bars = ohlc.loc[oos_start:]
    signals = signals_from_predictions(predictions, side, atr_series, config.barrier)
    result = run_backtest(oos_bars, signals, config.costs, config.barrier.max_holding)
    take_all = predictions.assign(take=True)
    baseline_signals = signals_from_predictions(take_all, side, atr_series, config.barrier)
    baseline = run_backtest(oos_bars, baseline_signals, config.costs, config.barrier.max_holding)

    previous = prior_log if prior_log is not None else pd.DataFrame(columns=LOG_COLUMNS)
    n_trials = len(previous) + 1
    first = _evaluate(result.bar_returns, result.trades, 1, 0.0)
    sharpes = pd.to_numeric(previous.get("sharpe_per_period"), errors="coerce").dropna().tolist()
    sharpes.append(first.sharpe_per_period)
    finite = [s for s in sharpes if np.isfinite(s)]
    variance = float(np.var(finite, ddof=1)) if len(finite) >= 2 else 0.0
    report = _evaluate(result.bar_returns, result.trades, n_trials, variance)
    baseline_report = _evaluate(baseline.bar_returns, baseline.trades, 1, 0.0)

    commit, dirty = _git_info()
    row: dict[str, Any] = {
        "run_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "hypothesis": config.hypothesis,
        "data_start": ohlc.index.min().isoformat(),
        "data_end": ohlc.index.max().isoformat(),
        "oos_start": oos_start.isoformat(),
        "n_events": len(labels),
        "n_trials": n_trials,
        "sharpe_per_period": report.sharpe_per_period,
        "sharpe_annualized": report.sharpe_annualized,
        "sortino_annualized": report.sortino_annualized,
        "profit_factor": report.profit_factor,
        "max_drawdown": report.max_drawdown,
        "n_trades": report.n_trades,
        "win_rate": report.win_rate,
        "psr": report.psr,
        "dsr": report.dsr,
        "baseline_sharpe_annualized": baseline_report.sharpe_annualized,
        "baseline_max_drawdown": baseline_report.max_drawdown,
        "baseline_n_trades": baseline_report.n_trades,
        "config": config.to_json(),
    }
    return ExperimentResult(
        report=report,
        baseline=baseline_report,
        trades=result.trades,
        bar_returns=result.bar_returns,
        predictions=predictions,
        row=row,
    )


def read_log(path: Path = DEFAULT_LOG_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path)


def append_log(row: dict[str, Any], path: Path = DEFAULT_LOG_PATH) -> pd.DataFrame:
    """Añade la fila al log (escritura atómica) y devuelve el log completo."""
    missing = set(LOG_COLUMNS) - set(row)
    if missing:
        raise ValueError(f"Faltan columnas en la fila del log: {sorted(missing)}")
    log_path = Path(path)
    current = read_log(log_path)
    updated = pd.concat([current, pd.DataFrame([row])[LOG_COLUMNS]], ignore_index=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=log_path.parent, prefix=".log.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        updated.to_csv(tmp_path, index=False)
        os.replace(tmp_path, log_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return updated


def reproduce_trial(
    ohlc: pd.DataFrame,
    log: pd.DataFrame,
    trial: int,
    *,
    seal: HoldoutSeal,
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Vuelve a ejecutar el ensayo `trial` del log y compara sus métricas.

    Usa la configuración registrada y solo los ensayos anteriores como `prior_log`,
    para que el DSR se calcule con el mismo número de ensayos. No escribe en el log.
    Devuelve una tabla métrica → registrado, reproducido, coincide.
    """
    rows = log.loc[log["n_trials"] == trial]
    if len(rows) != 1:
        raise ValueError(f"El log no contiene exactamente un ensayo n.º {trial}")
    logged = rows.iloc[0]
    config = ExperimentConfig.from_json(str(logged["config"]))
    prior = log.loc[log["n_trials"] < trial].reset_index(drop=True)
    result = run_experiment(ohlc, config, seal=seal, prior_log=prior)
    table = []
    for metric in REPRODUCED_METRICS:
        expected = float(logged[metric])
        got = float(result.row[metric])
        both_nan = np.isnan(expected) and np.isnan(got)
        ok = both_nan or abs(expected - got) <= tolerance * max(1.0, abs(expected))
        table.append({"metrica": metric, "registrado": expected, "reproducido": got, "ok": ok})
    return pd.DataFrame(table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI de experimentos.

    Nuevo ensayo:  --xau datos.parquet --hypothesis "..." [--config-json cfg.json] [--bar 1h]
    Reproducir:    --xau datos.parquet --reproduce 3   (compara con el log; no escribe)
    """
    from gold_quant_bot.data.fetcher import load_ohlcv
    from gold_quant_bot.data.news_filter import load_calendar_csv
    from gold_quant_bot.data.synchronizer import align_auxiliary, synthetic_dxy
    from gold_quant_bot.experiments.holdout import research_slice, seal_holdout

    parser = argparse.ArgumentParser(prog="python -m gold_quant_bot.experiments.run")
    parser.add_argument("--xau", type=Path, required=True, help="Parquet/CSV de XAU_USD")
    parser.add_argument("--dxy-dir", type=Path, help="Carpeta con los 6 pares del DXY")
    parser.add_argument("--news", type=Path, help="CSV histórico de noticias")
    parser.add_argument("--hypothesis", help="Qué cambia y por qué (obligatorio en ensayos nuevos)")
    parser.add_argument(
        "--config-json",
        type=Path,
        help="Archivo JSON con la configuración completa (mismo formato que la columna config)",
    )
    parser.add_argument("--bar", help="Temporalidad para ensayos nuevos, p. ej. 15min, 1h, 1D")
    parser.add_argument(
        "--use-data-spread",
        action="store_true",
        help="Usar el spread de los datos (no recomendado con MT5: es el mínimo)",
    )
    parser.add_argument("--reproduce", type=int, help="Reproducir el ensayo n.º N del log")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    args = parser.parse_args(list(argv) if argv is not None else None)

    ohlc = load_ohlcv(args.xau)
    seal = seal_holdout(ohlc.index)
    ohlc = research_slice(ohlc, seal)

    if args.reproduce is not None:
        table = reproduce_trial(
            ohlc, read_log(args.log), args.reproduce, seal=seal, tolerance=args.tolerance
        )
        print(table.to_string(index=False))
        print("REPRODUCIDO" if table["ok"].all() else "NO COINCIDE")
        return 0 if table["ok"].all() else 1

    if args.config_json is not None:
        config = ExperimentConfig.from_json(args.config_json.read_text(encoding="utf-8"))
        if args.hypothesis:
            config = dataclasses.replace(config, hypothesis=args.hypothesis)
    elif args.hypothesis:
        config = ExperimentConfig(hypothesis=args.hypothesis)
    else:
        parser.error("Un ensayo nuevo necesita --hypothesis o --config-json")
    if args.bar:
        config = dataclasses.replace(config, bar=pd.Timedelta(args.bar))
    if args.use_data_spread:
        config = dataclasses.replace(config, use_data_spread=True)
    if args.dxy_dir is not None:
        pairs = {
            name: load_ohlcv(args.dxy_dir / f"{name[:3]}_{name[3:]}_15m.parquet")["close"]
            for name in ("EURUSD", "USDJPY", "GBPUSD", "USDCAD", "USDSEK", "USDCHF")
        }
        aligned = {k: align_auxiliary(ohlc.index, v, bar=config.bar) for k, v in pairs.items()}
        ohlc = ohlc.assign(dxy=synthetic_dxy(aligned))
    calendar = load_calendar_csv(args.news) if args.news is not None else None

    result = run_experiment(
        ohlc, config, seal=seal, prior_log=read_log(args.log), calendar=calendar
    )
    append_log(result.row, args.log)
    print(json.dumps({k: v for k, v in result.row.items() if k != "config"}, default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
