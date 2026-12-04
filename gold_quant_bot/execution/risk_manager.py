"""Gestión de riesgo: lotaje por stop, SL/TP, trailing stop y Kill Switch diario (SPEC §2).

- Riesgo por operación: como máximo `risk_per_trade` (1 %) del equity actual,
  contando la distancia al stop más un colchón de costos (spread + slippage).
- Apalancamiento máximo: el nocional nunca supera `max_leverage` × equity.
- Kill Switch: si el equity (con lo no realizado) cae `max_daily_loss` (3 %) desde el
  inicio del día de trading del bróker (17:00 America/New_York), ordena cerrar todo
  una vez y bloquea entradas hasta el siguiente día de trading.
- El estado del Kill Switch se guarda en disco: un reinicio del bot no lo desactiva.
  Si el estado no se puede leer, se bloquean entradas ese día (fail-closed).
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.features.sessions import broker_trading_day

MAX_RISK_PER_TRADE = 0.02
MAX_DAILY_LOSS = 0.10
DEFAULT_STATE_PATH = Path("data_store/kill_switch.json")

logger = logging.getLogger(__name__)


# --- Lotaje -----------------------------------------------------------------------


@dataclass(frozen=True)
class SizeDecision:
    units: int
    risk_amount: float  # pérdida estimada si salta el stop, con el colchón de costos
    capped_by_leverage: bool
    reason: str


@dataclass(frozen=True)
class PositionSizer:
    """Calcula unidades (onzas en XAU_USD) para arriesgar como máximo un % del equity."""

    risk_per_trade: float = 0.01
    max_leverage: float = 20.0
    cost_buffer: float = 0.30  # precio por unidad: medio spread de ida y vuelta + slippage

    def __post_init__(self) -> None:
        if not 0 < self.risk_per_trade <= MAX_RISK_PER_TRADE:
            raise ValueError(f"risk_per_trade debe estar en (0, {MAX_RISK_PER_TRADE}]")
        if self.max_leverage <= 0 or self.cost_buffer < 0:
            raise ValueError("max_leverage debe ser positivo y cost_buffer no negativo")

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> PositionSizer:
        return cls(risk_per_trade=settings.risk_per_trade, **kwargs)

    def units(self, *, equity: float, price: float, sl_dist: float) -> SizeDecision:
        for name, value in (("equity", equity), ("price", price), ("sl_dist", sl_dist)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} debe ser positivo y finito")
        loss_per_unit = sl_dist + self.cost_buffer
        by_risk = math.floor(equity * self.risk_per_trade / loss_per_unit)
        by_leverage = math.floor(equity * self.max_leverage / price)
        units = max(0, min(by_risk, by_leverage))
        if units == 0:
            reason = "riesgo por operación insuficiente para 1 unidad con este stop"
        elif by_leverage < by_risk:
            reason = "limitado por apalancamiento máximo"
        else:
            reason = "limitado por riesgo por operación"
        return SizeDecision(
            units=units,
            risk_amount=units * loss_per_unit,
            capped_by_leverage=by_leverage < by_risk,
            reason=reason,
        )


# --- SL/TP y trailing -------------------------------------------------------------


def bracket_prices(
    entry: float, side: int, *, tp_dist: float, sl_dist: float
) -> tuple[float, float]:
    """Devuelve (take_profit, stop_loss) para una entrada."""
    if side not in (1, -1):
        raise ValueError("side debe ser 1 o -1")
    if tp_dist <= 0 or sl_dist <= 0:
        raise ValueError("Las distancias deben ser positivas")
    return entry + side * tp_dist, entry - side * sl_dist


def update_trailing_stop(
    side: int,
    current_stop: float,
    favorable_extreme: float,
    *,
    trail_dist: float,
    entry: float | None = None,
    activation: float = 0.0,
) -> float:
    """Nuevo stop tras ver un nuevo extremo favorable. Nunca afloja el stop.

    `favorable_extreme` es el máximo (largos) o mínimo (cortos) alcanzado. Con
    `entry` y `activation`, el trailing solo actúa tras avanzar `activation` a favor.
    """
    if side not in (1, -1):
        raise ValueError("side debe ser 1 o -1")
    if trail_dist <= 0 or activation < 0:
        raise ValueError("trail_dist debe ser positivo y activation no negativo")
    if entry is not None and side * (favorable_extreme - entry) < activation:
        return current_stop
    candidate = favorable_extreme - side * trail_dist
    return max(current_stop, candidate) if side > 0 else min(current_stop, candidate)


# --- Kill Switch ------------------------------------------------------------------


@dataclass(frozen=True)
class KillSwitchDecision:
    allow_new_entries: bool
    close_all: bool  # True solo en la actualización que dispara el Kill Switch
    reason: str
    day_start_equity: float
    daily_return: float


class KillSwitch:
    """Kill Switch diario persistente, con frontera de día a las 17:00 de Nueva York."""

    def __init__(
        self, max_daily_loss: float = 0.03, *, state_path: Path = DEFAULT_STATE_PATH
    ) -> None:
        if not 0 < max_daily_loss <= MAX_DAILY_LOSS:
            raise ValueError(f"max_daily_loss debe estar en (0, {MAX_DAILY_LOSS}]")
        self.max_daily_loss = max_daily_loss
        self._path = Path(state_path)
        self._state: dict[str, Any] | None = None
        self._corrupt = False
        self._load()

    @classmethod
    def from_settings(
        cls, settings: Settings, *, state_path: Path = DEFAULT_STATE_PATH
    ) -> KillSwitch:
        return cls(settings.daily_kill_switch, state_path=state_path)

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._state = {
                "trading_day": str(raw["trading_day"]),
                "day_start_equity": float(raw["day_start_equity"]),
                "triggered": bool(raw["triggered"]),
                "last_update": str(raw["last_update"]),
            }
            if not (
                math.isfinite(self._state["day_start_equity"])
                and self._state["day_start_equity"] > 0
            ):
                raise ValueError("day_start_equity inválido")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error("Estado del Kill Switch ilegible (%s): bloqueo preventivo", exc)
            self._state = None
            self._corrupt = True

    def _save(self) -> None:
        assert self._state is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".ks.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            tmp_path.write_text(json.dumps(self._state), encoding="utf-8")
            os.replace(tmp_path, self._path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def update(self, now: pd.Timestamp, equity: float) -> KillSwitchDecision:
        """Registra el equity actual (incluido lo no realizado) y decide."""
        if now.tzinfo is None:
            raise ValueError("now debe tener zona horaria")
        if not (math.isfinite(equity) and equity > 0):
            raise ValueError("equity debe ser positivo y finito")
        now_utc = now.tz_convert("UTC")
        day = str(broker_trading_day(pd.DatetimeIndex([now_utc]))[0])

        if self._state is not None and now_utc < pd.Timestamp(self._state["last_update"]):
            raise ValueError("El reloj fue hacia atrás respecto a la última actualización")

        if self._corrupt:
            # No sabemos cuánto se perdió hoy: se bloquea el día actual.
            self._corrupt = False
            self._state = {
                "trading_day": day,
                "day_start_equity": equity,
                "triggered": True,
                "last_update": now_utc.isoformat(),
            }
            self._save()
            return KillSwitchDecision(
                False,
                False,
                "estado del Kill Switch ilegible; bloqueo preventivo del día",
                equity,
                0.0,
            )

        if self._state is None or self._state["trading_day"] != day:
            self._state = {
                "trading_day": day,
                "day_start_equity": equity,
                "triggered": False,
                "last_update": now_utc.isoformat(),
            }

        start = float(self._state["day_start_equity"])
        daily_return = equity / start - 1.0
        close_all = False
        if not self._state["triggered"] and daily_return <= -self.max_daily_loss + 1e-12:
            self._state["triggered"] = True
            close_all = True
            logger.warning("Kill Switch disparado: %.2f %% en el día %s", 100 * daily_return, day)
        self._state["last_update"] = now_utc.isoformat()
        self._save()

        if self._state["triggered"]:
            reason = f"Kill Switch activo hasta el próximo cierre de Nueva York (día {day})"
            return KillSwitchDecision(False, close_all, reason, start, daily_return)
        return KillSwitchDecision(True, False, "dentro del límite diario", start, daily_return)
