"""Configuración tipada cargada desde `.env` (SPEC §2)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LIVE_CONFIRM_PHRASE = "I_ACCEPT_REAL_MONEY_RISK"


class Settings(BaseSettings):
    """Parámetros del bot. Por defecto todo apunta a una cuenta de práctica."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # Mercado
    symbol: str = "XAU_USD"
    timeframe: Literal["15m", "1h"] = "15m"

    # Modo de operación
    paper_trading: bool = True
    live_trading_confirm: str = ""

    # Riesgo
    risk_per_trade: float = Field(default=0.01, gt=0, le=0.02)
    daily_kill_switch: float = Field(default=0.03, gt=0, le=0.10)

    # Datos auxiliares
    aux_ffill_limit: int = Field(default=2, ge=0, le=2)

    # Bróker OANDA
    oanda_account_id: str = ""
    oanda_api_token: str = ""

    # Notificaciones
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Noticias macro (SPEC §3.5)
    news_block_before_min: int = Field(default=30, ge=0)
    news_block_after_min: int = Field(default=30, ge=0)
    news_impacts: str = "high"
    news_currencies: str = "USD"
    news_cache_max_age_hours: float = Field(default=24.0, gt=0)
    news_feed_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    @model_validator(mode="after")
    def _guard_live_trading(self) -> Settings:
        if not self.paper_trading and self.live_trading_confirm != LIVE_CONFIRM_PHRASE:
            raise ValueError(
                "Operar con dinero real exige PAPER_TRADING=false y "
                f"LIVE_TRADING_CONFIRM={LIVE_CONFIRM_PHRASE} en .env"
            )
        return self

    @property
    def oanda_environment(self) -> Literal["practice", "live"]:
        return "practice" if self.paper_trading else "live"
