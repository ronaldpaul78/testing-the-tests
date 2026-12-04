"""Meta-labeling con LightGBM dentro del walk-forward. Datos sintéticos con semilla fija."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from gold_quant_bot.models.cv import WalkForward
from gold_quant_bot.models.meta_model import (
    MetaModelConfig,
    fit_meta_model,
    regime_fold_features,
    walk_forward_meta,
)

BAR = pd.Timedelta("15min")
EMBARGO = 16 * BAR
FAST = MetaModelConfig(n_estimators=60, num_leaves=7, min_child_samples=30)


def synthetic(
    n: int = 1600, signal: bool = True, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eventos cada 15 min. Con `signal`, f_signal sube la probabilidad de acierto."""
    rng = np.random.default_rng(seed)
    events = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    feats = pd.DataFrame(
        {
            "f_signal": rng.normal(0, 1, n),
            "f_noise1": rng.normal(0, 1, n),
            "f_noise2": rng.normal(0, 1, n),
        },
        index=events,
    )
    p_win = 1 / (1 + np.exp(-2.0 * feats["f_signal"].to_numpy())) if signal else np.full(n, 0.5)
    win = rng.random(n) < p_win
    ret = np.where(win, 0.002, -0.001)
    holding = rng.integers(1, 17, n)
    labels = pd.DataFrame(
        {
            "t_exit": events + pd.to_timedelta(holding * 15, unit="min"),
            "side": 1,
            "ret": ret,
        },
        index=events,
    )
    return feats, labels


def oos(feats: pd.DataFrame, labels: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
    splitter = WalkForward(n_splits=4, min_train=400, embargo=EMBARGO)
    return walk_forward_meta(feats, labels, splitter, FAST, **kwargs)  # type: ignore[arg-type]


def test_learns_real_signal_out_of_sample() -> None:
    feats, labels = synthetic(signal=True)
    pred = oos(feats, labels)
    assert roc_auc_score(pred["meta_label"], pred["prob"]) > 0.70


def test_no_fake_skill_on_pure_noise() -> None:
    """Canario de fuga: sin señal real, el AUC fuera de muestra debe rondar 0.5."""
    feats, labels = synthetic(signal=False, seed=3)
    pred = oos(feats, labels)
    assert 0.44 < roc_auc_score(pred["meta_label"], pred["prob"]) < 0.56


def test_predictions_cover_only_test_blocks_once() -> None:
    feats, labels = synthetic()
    pred = oos(feats, labels)
    assert not pred.index.has_duplicates
    assert pred.index.min() == feats.index[400]
    assert set(pred["fold"]) == {0, 1, 2, 3}
    assert pred["take"].equals(pred["prob"] >= FAST.threshold)


def test_future_data_cannot_change_past_predictions() -> None:
    feats, labels = synthetic()
    base = oos(feats, labels)
    fold0_end = base.index[base["fold"] == 0].max()
    tampered_f, tampered_l = feats.copy(), labels.copy()
    after = feats.index > fold0_end
    tampered_f.loc[after] = 99.0
    tampered_l.loc[after, "ret"] = -tampered_l.loc[after, "ret"]
    again = oos(tampered_f, tampered_l)
    fold0 = base["fold"] == 0
    pd.testing.assert_series_equal(again.loc[fold0, "prob"], base.loc[fold0, "prob"])


def test_fold_features_hook_only_sees_resolved_training_events() -> None:
    feats, labels = synthetic()
    seen: list[tuple[pd.DatetimeIndex, pd.Timestamp]] = []

    def hook(train_events: pd.DatetimeIndex, test_start: pd.Timestamp) -> pd.DataFrame:
        seen.append((train_events, test_start))
        return pd.DataFrame({"f_extra": 0.0}, index=feats.index)

    oos(feats, labels, fold_features=hook)
    assert len(seen) == 4
    for train_events, test_start in seen:
        assert (labels.loc[train_events, "t_exit"] < test_start - EMBARGO).all()


def test_model_is_trained_only_on_purged_and_embargoed_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prueba estructural: el AUC no basta para detectar la falta de purga, porque en
    datos sintéticos con etiquetas independientes el solape no regala información."""
    import gold_quant_bot.models.meta_model as mm

    feats, labels = synthetic()
    trained: list[pd.DatetimeIndex] = []
    real_fit = mm.fit_meta_model

    def spy(X: pd.DataFrame, y: pd.Series, config: MetaModelConfig) -> object:
        trained.append(X.index)
        return real_fit(X, y, config)

    monkeypatch.setattr(mm, "fit_meta_model", spy)
    pred = oos(feats, labels)
    assert len(trained) == 4
    for fold, train_index in enumerate(trained):
        test_start = pred.index[pred["fold"] == fold].min()
        assert (labels.loc[train_index, "t_exit"] < test_start - EMBARGO).all()


def test_deterministic_with_same_seed() -> None:
    feats, labels = synthetic()
    pd.testing.assert_frame_equal(oos(feats, labels), oos(feats, labels))


def test_regime_hook_fits_only_on_past_returns() -> None:
    rng = np.random.default_rng(5)
    index = pd.date_range("2024-01-01", periods=2000, freq="15min", tz="UTC")
    returns = pd.Series(
        np.concatenate([rng.normal(0, 5e-4, 1000), rng.normal(0, 2e-3, 1000)]), index=index
    )
    hook = regime_fold_features(returns, n_states=2)
    train = index[:600]
    out = hook(train, index[700])
    tampered = returns.copy()
    tampered.iloc[700:] *= 10
    out_t = regime_fold_features(tampered, n_states=2)(train, index[700])
    # El modelo se entrenó solo con el pasado y el filtro es causal: hasta t=699 nada cambia.
    pd.testing.assert_frame_equal(out.iloc[:700], out_t.iloc[:700])
    assert set(out.columns) == {"regime_p0", "regime_p1", "regime_state"}


def test_input_validation() -> None:
    feats, labels = synthetic(300)
    model = fit_meta_model(feats.iloc[:200], (labels["ret"].iloc[:200] > 0).astype(int), FAST)
    assert model.predict_proba(feats.iloc[200:]).shape == (100,)
    with pytest.raises(KeyError):
        model.predict_proba(feats[["f_signal"]])
    with pytest.raises(ValueError, match="eventos"):
        walk_forward_meta(
            feats.iloc[:100], labels, WalkForward(2, min_train=50, embargo=EMBARGO), FAST
        )
    with pytest.raises(ValueError, match="ret"):
        walk_forward_meta(
            feats, labels.drop(columns=["ret"]), WalkForward(2, min_train=50, embargo=EMBARGO), FAST
        )
    with pytest.raises(ValueError):
        fit_meta_model(feats.iloc[:50], pd.Series(1, index=feats.index[:50]), FAST)
