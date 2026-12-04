"""Interfaz abstracta de ejecución (patrón Adapter) y tipos inmutables de bróker."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


class BrokerError(RuntimeError):
    """Error base en operaciones del adaptador de bróker (sin secretos)."""


class BrokerConfigError(BrokerError, ValueError):
    """Error de configuración, cuenta o entorno incorrecto."""


class MarketClosedError(BrokerError, ValueError):
    """El instrumento no está disponible para operar en este momento."""


class BrokerOrderError(BrokerError):
    """Error al ejecutar, proteger o cerrar una orden en el bróker."""


@dataclass(frozen=True)
class AccountState:
    """Instantánea del estado financiero de la cuenta."""

    account_id: str
    equity: float
    balance: float
    margin_used: float
    margin_available: float
    currency: str
    is_practice: bool


@dataclass(frozen=True)
class Quote:
    """Cotización instantánea bid/ask en UTC."""

    instrument: str
    bid: float
    ask: float
    timestamp: pd.Timestamp
    tradeable: bool

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class Position:
    """Posición agregada abierta para un instrumento."""

    instrument: str
    units: float
    average_price: float
    stop_loss: float | None
    take_profit: float | None
    trade_ids: tuple[str, ...]


@dataclass(frozen=True)
class OrderResult:
    """Resultado de una orden ejecutada (apertura o cierre)."""

    order_id: str
    trade_id: str | None
    instrument: str
    units: float
    price: float
    timestamp: pd.Timestamp
    slippage: float
    stop_loss: float | None = None
    take_profit: float | None = None


@dataclass(frozen=True)
class InstrumentSpec:
    """Especificaciones operativas y límites de un instrumento."""

    instrument: str
    display_precision: int
    min_units: float
    max_units: float
    margin_rate: float


class Broker(ABC):
    """Interfaz abstracta para brókers de ejecución (OANDA, MT5, simulador)."""

    @abstractmethod
    def account(self) -> AccountState:
        """Devuelve el estado actual de la cuenta."""

    @abstractmethod
    def quote(self, instrument: str) -> Quote:
        """Devuelve la cotización bid/ask actual del instrumento."""

    @abstractmethod
    def open_positions(self) -> list[Position]:
        """Lista las posiciones abiertas actuales con sus identificadores de operación."""

    @abstractmethod
    def market_order(
        self,
        instrument: str,
        units: int,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        client_id: str | None = None,
    ) -> OrderResult:
        """Envía una orden a mercado con stop loss obligatorio."""

    @abstractmethod
    def modify_stop(self, trade_id: str, new_stop: float) -> None:
        """Ajusta el stop loss de una operación abierta (solo puede apretarlo)."""

    @abstractmethod
    def close_all(self, instrument: str) -> list[OrderResult]:
        """Cierra todas las operaciones abiertas de un instrumento."""

    @abstractmethod
    def instrument_spec(self, instrument: str) -> InstrumentSpec:
        """Consulta precisión y límites de tamaño/margen de un instrumento."""
