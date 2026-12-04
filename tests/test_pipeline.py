from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.features.pipeline import build_features


def test_pipeline_columns_and_index(ohlc_xau: pd.DataFrame, dxy_series: pd.Series) -> None:
    feats = build_features(ohlc_xau.assign(dxy=dxy_series))
    assert feats.index.equals(ohlc_xau.index)
    for col in ("log_ret", "atr_pct", "mom_4", "mom_16", "kf_velocity", "kf_zscore",
                "kf_dist_atr", "kr_beta", "kr_zscore", "sess_overlap", "rollover"):
        assert col in feats.columns
    assert not feats.columns.has_duplicates


def test_pipeline_without_dxy_skips_regression(ohlc_xau: pd.DataFrame) -> None:
    feats = build_features(ohlc_xau)
    assert "kr_beta" not in feats.columns


def test_pipeline_features_are_finite_after_warmup(
    ohlc_xau: pd.DataFrame, dxy_series: pd.Series
) -> None:
    feats = build_features(ohlc_xau.assign(dxy=dxy_series))
    tail = feats.iloc[100:].dropna()
    # Las velas sin cotización (y su vecindad) quedan fuera; el resto debe ser finito.
    assert len(tail) > 1200
    assert np.isfinite(tail.to_numpy(dtype=float)).all()


def test_pipeline_rejects_naive_index(ohlc_xau: pd.DataFrame) -> None:
    naive = ohlc_xau.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="UTC"):
        build_features(naive)
