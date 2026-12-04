"""Gestor de riesgo: lotaje, SL/TP, trailing stop y Kill Switch (SPEC §2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.execution.risk_manager import (
    KillSwitch,
    PositionSizer,
    bracket_prices,
    update_trailing_stop,
)

UTC = "UTC"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=UTC)


# --- Lotaje -----------------------------------------------------------------------


def test_size_risks_at_most_one_percent() -> None:
    sizer = PositionSizer(risk_per_trade=0.01, max_leverage=20.0, cost_buffer=0.5)
    size = sizer.units(equity=10_000.0, price=2000.0, sl_dist=5.0)
    # 100 USD de riesgo / (5 + 0.5) por onza = 18.18 -> 18 onzas.
    assert size.units == 18
    assert size.risk_amount == pytest.approx(18 * 5.5)
    assert size.risk_amount <= 100.0


def test_size_never_exceeds_risk_budget_property() -> None:
    rng = np.random.default_rng(0)
    sizer = PositionSizer(risk_per_trade=0.01, max_leverage=20.0, cost_buffer=0.3)
    for _ in range(2000):
        equity = float(rng.uniform(500, 1e6))
        sl = float(rng.uniform(0.5, 60))
        price = float(rng.uniform(1500, 3500))
        size = sizer.units(equity=equity, price=price, sl_dist=sl)
        assert size.units >= 0
        assert size.units * (sl + 0.3) <= equity * 0.01 + 1e-9
        assert size.units * price <= equity * 20.0 + 1e-9


def test_leverage_cap_limits_tight_stops() -> None:
    sizer = PositionSizer(risk_per_trade=0.01, max_leverage=10.0, cost_buffer=0.0)
    size = sizer.units(equity=10_000.0, price=2000.0, sl_dist=0.1)
    assert size.units == 50  # 100 000 USD nocionales / 2000
    assert size.capped_by_leverage


def test_zero_units_when_stop_too_wide() -> None:
    sizer = PositionSizer(risk_per_trade=0.01, max_leverage=20.0, cost_buffer=0.0)
    size = sizer.units(equity=1_000.0, price=2000.0, sl_dist=50.0)
    assert size.units == 0
    assert "riesgo" in size.reason


@pytest.mark.parametrize(
    ("equity", "price", "sl"), [(0.0, 2000.0, 5.0), (1e4, 0.0, 5.0), (1e4, 2000.0, 0.0)]
)
def test_sizer_rejects_invalid_inputs(equity: float, price: float, sl: float) -> None:
    with pytest.raises(ValueError):
        PositionSizer().units(equity=equity, price=price, sl_dist=sl)


def test_sizer_limits_come_from_spec() -> None:
    with pytest.raises(ValueError):
        PositionSizer(risk_per_trade=0.03)
    sizer = PositionSizer.from_settings(Settings(_env_file=None))
    assert sizer.risk_per_trade == 0.01


# --- SL/TP y trailing -------------------------------------------------------------


def test_bracket_prices_long_and_short() -> None:
    assert bracket_prices(2000.0, 1, tp_dist=10.0, sl_dist=5.0) == (2010.0, 1995.0)
    assert bracket_prices(2000.0, -1, tp_dist=10.0, sl_dist=5.0) == (1990.0, 2005.0)
    with pytest.raises(ValueError):
        bracket_prices(2000.0, 0, tp_dist=10.0, sl_dist=5.0)


def test_trailing_stop_only_tightens_long() -> None:
    stop = 1995.0
    path = [2001.0, 2008.0, 2004.0, 2012.0, 2000.0]
    stops = []
    for extreme in path:
        stop = update_trailing_stop(1, stop, extreme, trail_dist=5.0)
        stops.append(stop)
    assert stops == [1996.0, 2003.0, 2003.0, 2007.0, 2007.0]


def test_trailing_stop_only_tightens_short() -> None:
    stop = 2005.0
    stops = []
    for extreme in [1999.0, 1992.0, 1996.0]:
        stop = update_trailing_stop(-1, stop, extreme, trail_dist=5.0)
        stops.append(stop)
    assert stops == [2004.0, 1997.0, 1997.0]


def test_trailing_activation_threshold() -> None:
    # No se mueve hasta que el precio avance al menos 6 a favor desde la entrada.
    kw = {"trail_dist": 5.0, "entry": 2000.0, "activation": 6.0}
    assert update_trailing_stop(1, 1995.0, 2004.0, **kw) == 1995.0
    assert update_trailing_stop(1, 1995.0, 2006.0, **kw) == 2001.0


# --- Kill Switch ------------------------------------------------------------------


def test_kill_switch_triggers_at_three_percent_once(tmp_path: Path) -> None:
    ks = KillSwitch(max_daily_loss=0.03, state_path=tmp_path / "ks.json")
    d1 = ks.update(ts("2024-03-06 14:00"), 10_000.0)
    assert d1.allow_new_entries and not d1.close_all
    d2 = ks.update(ts("2024-03-06 15:00"), 9_701.0)
    assert d2.allow_new_entries
    d3 = ks.update(ts("2024-03-06 16:00"), 9_700.0)  # exactamente -3 %
    assert d3.close_all and not d3.allow_new_entries
    d4 = ks.update(ts("2024-03-06 17:00"), 9_900.0)  # recuperar no desbloquea
    assert not d4.close_all and not d4.allow_new_entries
    d5 = ks.update(ts("2024-03-06 18:00"), 9_500.0)  # seguir perdiendo no repite la orden
    assert not d5.close_all and not d5.allow_new_entries


def test_kill_switch_resets_at_new_york_close_with_dst(tmp_path: Path) -> None:
    for day, boundary in (("2024-07-10", "21:00"), ("2024-01-10", "22:00")):
        ks = KillSwitch(max_daily_loss=0.03, state_path=tmp_path / f"{day}.json")
        ks.update(ts(f"{day} 12:00"), 10_000.0)
        assert ks.update(ts(f"{day} 13:00"), 9_600.0).close_all
        before = ts(f"{day} {boundary}") - pd.Timedelta(minutes=1)
        assert not ks.update(before, 9_600.0).allow_new_entries
        after = ks.update(ts(f"{day} {boundary}"), 9_600.0)
        assert after.allow_new_entries
        # El nuevo día parte del equity actual.
        assert after.day_start_equity == 9_600.0


def test_kill_switch_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "ks.json"
    ks = KillSwitch(max_daily_loss=0.03, state_path=path)
    ks.update(ts("2024-03-06 12:00"), 10_000.0)
    ks.update(ts("2024-03-06 13:00"), 9_000.0)
    restarted = KillSwitch(max_daily_loss=0.03, state_path=path)
    decision = restarted.update(ts("2024-03-06 13:15"), 9_950.0)
    assert not decision.allow_new_entries
    assert not decision.close_all  # ya se ordenó cerrar antes del reinicio
    # Tras reiniciar, el día sigue midiéndose desde el equity de inicio original.
    other_day = KillSwitch(max_daily_loss=0.03, state_path=path)
    assert other_day.update(ts("2024-03-07 12:00"), 9_950.0).allow_new_entries


def test_restart_keeps_original_day_start(tmp_path: Path) -> None:
    path = tmp_path / "ks.json"
    KillSwitch(0.03, state_path=path).update(ts("2024-03-06 12:00"), 10_000.0)
    # Reinicio tras perder un 2 %: un 1.5 % más debe disparar (total 3.5 % del día).
    restarted = KillSwitch(0.03, state_path=path)
    restarted.update(ts("2024-03-06 13:00"), 9_800.0)
    assert restarted.update(ts("2024-03-06 14:00"), 9_650.0).close_all


def test_corrupt_state_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "ks.json"
    path.write_text("{no es json", encoding="utf-8")
    ks = KillSwitch(0.03, state_path=path)
    decision = ks.update(ts("2024-03-06 12:00"), 10_000.0)
    assert not decision.allow_new_entries
    assert "estado" in decision.reason
    # Al día siguiente vuelve a operar con un estado nuevo y válido.
    assert ks.update(ts("2024-03-07 12:00"), 10_000.0).allow_new_entries
    assert json.loads(path.read_text(encoding="utf-8"))["triggered"] is False


def test_kill_switch_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        KillSwitch(0.2)
    ks = KillSwitch(0.03, state_path=tmp_path / "k.json")
    with pytest.raises(ValueError):
        ks.update(ts("2024-03-06 12:00"), -1.0)
    with pytest.raises(ValueError):
        ks.update(pd.Timestamp("2024-03-06 12:00"), 1.0)
    ks.update(ts("2024-03-06 12:00"), 10_000.0)
    with pytest.raises(ValueError, match="atrás"):
        ks.update(ts("2024-03-06 11:00"), 10_000.0)


def test_kill_switch_from_settings(tmp_path: Path) -> None:
    ks = KillSwitch.from_settings(Settings(_env_file=None), state_path=tmp_path / "k.json")
    assert ks.max_daily_loss == 0.03
