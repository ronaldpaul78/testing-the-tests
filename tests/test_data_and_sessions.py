from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.config.settings import LIVE_CONFIRM_PHRASE, Settings
from gold_quant_bot.data.synchronizer import (
    DXY_CONSTANT,
    align_auxiliary,
    ensure_utc_index,
    synthetic_dxy,
)
from gold_quant_bot.features.sessions import broker_trading_day, session_features

BAR = pd.Timedelta("15min")


# --- Sincronizador ---------------------------------------------------------------


def test_naive_index_is_rejected() -> None:
    s = pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01 00:00"]))
    with pytest.raises(ValueError, match="zona horaria"):
        ensure_utc_index(s)


def test_align_never_uses_future_and_respects_limit() -> None:
    base = pd.date_range("2024-01-02 10:00", periods=6, freq="15min", tz="UTC")
    aux = pd.Series([1.0, 5.0], index=[base[0], base[5]])
    out = align_auxiliary(base, aux, bar=BAR, limit=2)
    # Velas 1 y 2 heredan el valor anterior; la 3 y la 4 superan el límite.
    expected = [1.0, 1.0, 1.0, np.nan, np.nan, 5.0]
    np.testing.assert_array_equal(out.to_numpy(), expected)


def test_align_limit_zero_only_exact_matches() -> None:
    base = pd.date_range("2024-01-02 10:00", periods=3, freq="15min", tz="UTC")
    aux = pd.Series([1.0], index=[base[0]])
    out = align_auxiliary(base, aux, bar=BAR, limit=0)
    np.testing.assert_array_equal(out.to_numpy(), [1.0, np.nan, np.nan])


def test_align_rejects_limit_above_spec() -> None:
    base = pd.date_range("2024-01-02", periods=3, freq="15min", tz="UTC")
    with pytest.raises(ValueError):
        align_auxiliary(base, pd.Series([1.0], index=base[:1]), bar=BAR, limit=3)


def test_align_converts_other_timezones() -> None:
    base = pd.date_range("2024-01-02 15:00", periods=2, freq="15min", tz="UTC")
    aux_idx = pd.DatetimeIndex(["2024-01-02 10:00"], tz="America/New_York")  # = 15:00 UTC
    out = align_auxiliary(base, pd.Series([3.0], index=aux_idx), bar=BAR)
    np.testing.assert_array_equal(out.to_numpy(), [3.0, 3.0])


def test_synthetic_dxy_formula() -> None:
    idx = pd.date_range("2024-01-02", periods=2, freq="15min", tz="UTC")
    ones = {
        k: pd.Series(1.0, index=idx)
        for k in ("EURUSD", "USDJPY", "GBPUSD", "USDCAD", "USDSEK", "USDCHF")
    }
    np.testing.assert_allclose(synthetic_dxy(ones).to_numpy(), DXY_CONSTANT)

    realistic = {
        "EURUSD": 1.08,
        "USDJPY": 150.0,
        "GBPUSD": 1.27,
        "USDCAD": 1.36,
        "USDSEK": 10.5,
        "USDCHF": 0.88,
    }
    pairs = {k: pd.Series(v, index=idx) for k, v in realistic.items()}
    value = float(synthetic_dxy(pairs).iloc[0])
    assert 100.0 < value < 110.0


def test_synthetic_dxy_requires_all_pairs() -> None:
    idx = pd.date_range("2024-01-02", periods=1, freq="15min", tz="UTC")
    with pytest.raises(KeyError):
        synthetic_dxy({"EURUSD": pd.Series(1.0, index=idx)})


# --- Sesiones y día de trading ---------------------------------------------------


def test_rollover_follows_new_york_dst() -> None:
    summer = pd.DatetimeIndex(["2024-07-10 21:00", "2024-07-10 22:00"], tz="UTC")
    winter = pd.DatetimeIndex(["2024-01-10 21:00", "2024-01-10 22:00"], tz="UTC")
    assert session_features(summer)["rollover"].tolist() == [1, 0]
    assert session_features(winter)["rollover"].tolist() == [0, 1]


def test_london_new_york_overlap() -> None:
    idx = pd.DatetimeIndex(["2024-07-10 13:00", "2024-07-10 06:00"], tz="UTC")
    feats = session_features(idx)
    assert feats["sess_overlap"].tolist() == [1, 0]


def test_broker_trading_day_boundary() -> None:
    idx = pd.DatetimeIndex(["2024-07-10 20:45", "2024-07-10 21:00"], tz="UTC")
    days = broker_trading_day(idx)
    assert [str(d) for d in days] == ["2024-07-10", "2024-07-11"]


# --- Configuración ---------------------------------------------------------------


def test_settings_default_to_paper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAPER_TRADING", raising=False)
    s = Settings(_env_file=None)
    assert s.paper_trading is True
    assert s.oanda_environment == "practice"


def test_live_requires_explicit_confirmation() -> None:
    with pytest.raises(ValueError, match="dinero real"):
        Settings(_env_file=None, paper_trading=False)
    s = Settings(_env_file=None, paper_trading=False, live_trading_confirm=LIVE_CONFIRM_PHRASE)
    assert s.oanda_environment == "live"
