"""Pruebas del adaptador de bróker OANDA (`broker_base.py` y `broker_oanda.py`).

Todas las pruebas unitarias operan sin red contra un servidor OANDA v20 falso
en memoria con datos sintéticos. La prueba de integración real solo se ejecuta
cuando `OANDA_INTEGRATION=1` está definido en el entorno.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pandas as pd
import pytest
import requests

from gold_quant_bot.config.settings import LIVE_CONFIRM_PHRASE, Settings
from gold_quant_bot.data.oanda_history import OandaClientError, OandaServerError
from gold_quant_bot.execution.broker_base import (
    Broker,
    BrokerConfigError,
    BrokerOrderError,
    MarketClosedError,
)
from gold_quant_bot.execution.broker_oanda import OandaBroker, round_price_conservative

SECRET_TOKEN = "oanda-secret-broker-token-xyz"
PRACTICE_ID = "101-004-1234567-001"


@dataclass
class FakeHttpResponse:
    status_code: int
    payload: Any = None
    headers: Mapping[str, str] | None = None
    text: str = ""

    def __post_init__(self) -> None:
        if self.headers is None:
            self.headers = {}

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeOandaServer:
    """Servidor v20 OANDA falso en memoria que registra cada petición."""

    def __init__(
        self,
        *,
        account_id: str = PRACTICE_ID,
        listed_accounts: list[dict[str, Any]] | None = None,
        summary_extra: dict[str, Any] | None = None,
        bid: float = 2000.00,
        ask: float = 2000.40,
        tradeable: bool = True,
        display_precision: int = 2,
        min_units: float = 1.0,
        max_units: float = 10000.0,
    ) -> None:
        self.account_id = account_id
        self.listed_accounts = (
            listed_accounts if listed_accounts is not None else [{"id": account_id, "tags": []}]
        )
        self.summary_extra = summary_extra or {}
        self.bid = bid
        self.ask = ask
        self.tradeable = tradeable
        self.display_precision = display_precision
        self.min_units = min_units
        self.max_units = max_units

        self.calls: list[dict[str, Any]] = []
        self.open_trades: dict[str, dict[str, Any]] = {}
        self.transactions: list[dict[str, Any]] = []
        self._next_id = 100

        # Hooks opcionales para simular fallos por ruta/método.
        self.post_order_hook: Any = None
        self.get_pricing_hook: Any = None
        self.put_close_hooks: dict[str, Any] = {}

    def _next_str_id(self) -> str:
        self._next_id += 1
        return str(self._next_id)

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        params: Mapping[str, str | int],
        timeout: float,
    ) -> FakeHttpResponse:
        self.calls.append(
            {
                "method": "GET",
                "url": url,
                "headers": dict(headers),
                "params": dict(params),
                "timeout": timeout,
            }
        )
        if url.endswith("/v3/accounts"):
            return FakeHttpResponse(200, {"accounts": self.listed_accounts})
        if url.endswith(f"/v3/accounts/{self.account_id}/summary"):
            acct = {
                "id": self.account_id,
                "NAV": "10250.50",
                "balance": "10000.00",
                "marginUsed": "500.00",
                "marginAvailable": "9750.50",
                "currency": "USD",
                **self.summary_extra,
            }
            return FakeHttpResponse(200, {"account": acct})
        if url.endswith(f"/v3/accounts/{self.account_id}/instruments"):
            inst = str(params.get("instruments", "XAU_USD"))
            return FakeHttpResponse(
                200,
                {
                    "instruments": [
                        {
                            "name": inst,
                            "displayPrecision": self.display_precision,
                            "minimumTradeSize": str(self.min_units),
                            "maximumOrderUnits": str(self.max_units),
                            "marginRate": "0.05",
                        }
                    ]
                },
            )
        if url.endswith(f"/v3/accounts/{self.account_id}/pricing"):
            if self.get_pricing_hook is not None:
                resp = self.get_pricing_hook(self.calls[-1])
                if resp is not None:
                    return resp
            inst = str(params.get("instruments", "XAU_USD"))
            return FakeHttpResponse(
                200,
                {
                    "prices": [
                        {
                            "instrument": inst,
                            "time": "2024-03-01T14:00:00.000000000Z",
                            "tradeable": self.tradeable,
                            "bids": [{"price": f"{self.bid:.{self.display_precision}f}"}],
                            "asks": [{"price": f"{self.ask:.{self.display_precision}f}"}],
                        }
                    ]
                },
            )
        if url.endswith(f"/v3/accounts/{self.account_id}/openTrades"):
            return FakeHttpResponse(200, {"trades": list(self.open_trades.values())})
        if f"/v3/accounts/{self.account_id}/trades/@" in url:
            cid = url.split("/trades/@", 1)[1]
            for tr in self.open_trades.values():
                if tr.get("clientExtensions", {}).get("id") == cid:
                    return FakeHttpResponse(200, {"trade": tr})
            return FakeHttpResponse(404, {"errorMessage": "TRADE_DOESNT_EXIST"})
        if f"/v3/accounts/{self.account_id}/trades/" in url:
            tid = url.rsplit("/", 1)[1]
            if tid in self.open_trades:
                return FakeHttpResponse(200, {"trade": self.open_trades[tid]})
            return FakeHttpResponse(404, {"errorMessage": "TRADE_DOESNT_EXIST"})
        if url.endswith(f"/v3/accounts/{self.account_id}/transactions"):
            return FakeHttpResponse(200, {"transactions": self.transactions})
        return FakeHttpResponse(404, {"errorMessage": f"Ruta no mockeada: {url}"})

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: Mapping[str, Any],
        timeout: float,
    ) -> FakeHttpResponse:
        call = {
            "method": "POST",
            "url": url,
            "headers": dict(headers),
            "json": dict(json),
            "timeout": timeout,
        }
        self.calls.append(call)
        if self.post_order_hook is not None:
            hooked = self.post_order_hook(call, self)
            if hooked is not None:
                return hooked
        return self.execute_order_payload(json)

    def execute_order_payload(self, body: Mapping[str, Any]) -> FakeHttpResponse:
        order = body["order"]
        units = int(order["units"])
        inst = str(order["instrument"])
        fill_price = self.ask if units > 0 else self.bid
        tid = self._next_str_id()
        oid = self._next_str_id()
        sl_price = order["stopLossOnFill"]["price"]
        tp_spec = order.get("takeProfitOnFill")
        cid = order.get("clientExtensions", {}).get("id")

        trade_obj: dict[str, Any] = {
            "id": tid,
            "instrument": inst,
            "currentUnits": str(units),
            "initialUnits": str(units),
            "price": f"{fill_price:.{self.display_precision}f}",
            "openTime": "2024-03-01T14:00:01.000000000Z",
            "state": "OPEN",
            "stopLossOrder": {"id": self._next_str_id(), "price": sl_price},
        }
        if tp_spec is not None:
            trade_obj["takeProfitOrder"] = {
                "id": self._next_str_id(),
                "price": tp_spec["price"],
            }
        if cid:
            trade_obj["clientExtensions"] = {"id": cid}
        self.open_trades[tid] = trade_obj

        fill_tx: dict[str, Any] = {
            "id": oid,
            "type": "ORDER_FILL",
            "instrument": inst,
            "units": str(units),
            "price": f"{fill_price:.{self.display_precision}f}",
            "time": "2024-03-01T14:00:01.000000000Z",
            "tradeOpened": {
                "tradeID": tid,
                "units": str(units),
                "stopLossOrderID": trade_obj["stopLossOrder"]["id"],
            },
        }
        if cid:
            fill_tx["clientExtensions"] = {"id": cid}
        self.transactions.append(fill_tx)

        return FakeHttpResponse(
            201,
            {
                "orderFillTransaction": fill_tx,
                "stopLossOrderTransaction": {
                    "id": trade_obj["stopLossOrder"]["id"],
                    "price": sl_price,
                },
            },
        )

    def put(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: Mapping[str, Any],
        timeout: float,
    ) -> FakeHttpResponse:
        call = {
            "method": "PUT",
            "url": url,
            "headers": dict(headers),
            "json": dict(json),
            "timeout": timeout,
        }
        self.calls.append(call)
        if url.endswith("/orders"):
            tid = url.split("/trades/", 1)[1].split("/orders", 1)[0]
            if tid not in self.open_trades:
                return FakeHttpResponse(404, {"errorMessage": "TRADE_DOESNT_EXIST"})
            self.open_trades[tid]["stopLossOrder"]["price"] = json["stopLoss"]["price"]
            return FakeHttpResponse(200, {"stopLossOrderTransaction": {"id": self._next_str_id()}})

        if url.endswith("/close"):
            tid = url.split("/trades/", 1)[1].split("/close", 1)[0]
            if tid in self.put_close_hooks:
                hook_resp = self.put_close_hooks[tid](call, self)
                if hook_resp is not None:
                    return hook_resp
            tr = self.open_trades.pop(tid, None)
            if tr is None:
                return FakeHttpResponse(404, {"errorMessage": "TRADE_DOESNT_EXIST"})
            orig_units = int(tr["currentUnits"])
            close_units = -orig_units
            close_price = self.bid if orig_units > 0 else self.ask
            fill_tx = {
                "id": self._next_str_id(),
                "type": "ORDER_FILL",
                "instrument": tr["instrument"],
                "units": str(close_units),
                "price": f"{close_price:.{self.display_precision}f}",
                "time": "2024-03-01T14:05:00.000000000Z",
                "tradesClosed": [{"tradeID": tid, "units": str(close_units)}],
            }
            return FakeHttpResponse(200, {"orderFillTransaction": fill_tx})

        return FakeHttpResponse(404, {"errorMessage": f"PUT no mockeado: {url}"})


def make_settings(*, account_id: str = PRACTICE_ID, paper: bool = True) -> Settings:
    if paper:
        return Settings(
            _env_file=None,
            oanda_account_id=account_id,
            oanda_api_token=SECRET_TOKEN,
            paper_trading=True,
        )
    return Settings(
        _env_file=None,
        oanda_account_id=account_id,
        oanda_api_token=SECRET_TOKEN,
        paper_trading=False,
        live_trading_confirm=LIVE_CONFIRM_PHRASE,
    )


def test_startup_aborts_on_live_url_mismatch_and_non_practice_account(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = FakeOandaServer()
    # 1. URL de producción con PAPER_TRADING=true -> aborta sin peticiones.
    with pytest.raises(BrokerConfigError, match="api-fxpractice"):
        OandaBroker(
            make_settings(paper=True),
            session=server,
            base_url_override="https://api-fxtrade.oanda.com",
        )
    assert server.calls == []

    # 2. OANDA_ACCOUNT_ID no aparece en GET /v3/accounts -> aborta.
    mismatch_server = FakeOandaServer(listed_accounts=[{"id": "101-999-0000000-001"}])
    with pytest.raises(BrokerConfigError, match="no coincide"):
        OandaBroker(make_settings(), session=mismatch_server)

    # 3. Cuenta marcada explícitamente como no-practice -> aborta.
    live_meta_server = FakeOandaServer(summary_extra={"is_practice": False})
    with pytest.raises(BrokerConfigError, match="no ser de práctica"):
        OandaBroker(make_settings(), session=live_meta_server)

    # 4. Cuenta 001-... servida por host de práctica y listada en /accounts:
    # NO aborta, pero deja aviso explícito en logger.warning.
    live_prefix_id = "001-004-7654321-001"
    warn_server = FakeOandaServer(account_id=live_prefix_id)
    with caplog.at_level(logging.WARNING, logger="gold_quant_bot.execution.broker_oanda"):
        broker = OandaBroker(make_settings(account_id=live_prefix_id), session=warn_server)
    assert isinstance(broker, Broker)
    assert broker.base_url == "https://api-fxpractice.oanda.com"
    assert any("101-" in rec.message for rec in caplog.records)


def test_market_order_without_stop_fails_with_zero_requests() -> None:
    server = FakeOandaServer()
    broker = OandaBroker(make_settings(), session=server)
    startup_calls = len(server.calls)

    with pytest.raises(ValueError, match="stop_loss"):
        broker.market_order("XAU_USD", 10, stop_loss=None, client_id="no-sl")
    assert len(server.calls) == startup_calls


def test_market_order_payload_conservative_rounding_and_extensions() -> None:
    # Prueba redondeo conservador en ambos sentidos (largo y corto).
    assert round_price_conservative(1995.121, side=1, role="stop", precision=2) == 1995.13
    assert round_price_conservative(2010.129, side=1, role="take_profit", precision=2) == 2010.12
    assert round_price_conservative(2005.129, side=-1, role="stop", precision=2) == 2005.12
    assert round_price_conservative(1990.121, side=-1, role="take_profit", precision=2) == 1990.13

    server = FakeOandaServer(bid=2000.00, ask=2000.40, display_precision=2)
    broker = OandaBroker(make_settings(), session=server)

    res_long = broker.market_order(
        "XAU_USD",
        5,
        stop_loss=1995.121,
        take_profit=2010.129,
        client_id="cid-long-1",
    )
    post_call = [c for c in server.calls if c["method"] == "POST"][-1]
    order = post_call["json"]["order"]
    assert order["clientExtensions"]["id"] == "cid-long-1"
    assert order["stopLossOnFill"]["price"] == "1995.13"
    assert order["takeProfitOnFill"]["price"] == "2010.12"
    assert res_long.units == 5
    assert res_long.price == pytest.approx(2000.40)
    assert res_long.slippage == pytest.approx(0.0)

    res_short = broker.market_order(
        "XAU_USD",
        -3,
        stop_loss=2005.129,
        take_profit=1990.121,
        client_id="cid-short-1",
    )
    post_short = [c for c in server.calls if c["method"] == "POST"][-1]
    order_s = post_short["json"]["order"]
    assert order_s["stopLossOnFill"]["price"] == "2005.12"
    assert order_s["takeProfitOnFill"]["price"] == "1990.13"
    assert res_short.units == -3
    assert res_short.price == pytest.approx(2000.00)

    # Unidades no enteras o fuera de límites -> ValueError sin POST.
    posts_before = sum(1 for c in server.calls if c["method"] == "POST")
    with pytest.raises(ValueError, match="entero"):
        broker.market_order("XAU_USD", 1.5, stop_loss=1995.0, client_id="bad-int")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="límites"):
        broker.market_order("XAU_USD", 999_999, stop_loss=1995.0, client_id="bad-max")
    assert sum(1 for c in server.calls if c["method"] == "POST") == posts_before


def test_idempotency_lost_response_does_not_duplicate_order() -> None:
    server = FakeOandaServer()
    broker = OandaBroker(make_settings(), session=server)

    def lost_response_hook(call: dict[str, Any], srv: FakeOandaServer) -> FakeHttpResponse:
        # El servidor ejecuta la orden pero la respuesta se pierde por timeout.
        srv.execute_order_payload(call["json"])
        raise requests.Timeout("read timed out after execute")

    server.post_order_hook = lost_response_hook

    res = broker.market_order(
        "XAU_USD",
        4,
        stop_loss=1990.0,
        take_profit=2020.0,
        client_id="idem-lost-1",
    )
    post_calls = [c for c in server.calls if c["method"] == "POST"]
    assert len(post_calls) == 1
    assert len(server.open_trades) == 1
    assert res.units == 4


def test_idempotency_real_timeout_resends_exactly_once() -> None:
    server = FakeOandaServer()
    broker = OandaBroker(make_settings(), session=server)
    attempts = {"n": 0}

    def transient_timeout_hook(
        _call: dict[str, Any],
        _srv: FakeOandaServer,
    ) -> FakeHttpResponse | None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise requests.Timeout("connect timed out")
        return None  # El segundo POST pasa normalmente.

    server.post_order_hook = transient_timeout_hook

    res = broker.market_order(
        "XAU_USD",
        2,
        stop_loss=1992.0,
        client_id="idem-retry-1",
    )
    post_calls = [c for c in server.calls if c["method"] == "POST"]
    assert len(post_calls) == 2
    assert len(server.open_trades) == 1
    assert res.units == 2


def test_rejected_stop_after_fill_closes_position_immediately() -> None:
    server = FakeOandaServer()
    broker = OandaBroker(make_settings(), session=server)

    def stop_rejected_hook(call: dict[str, Any], srv: FakeOandaServer) -> FakeHttpResponse:
        ok = srv.execute_order_payload(call["json"])
        payload = ok.json()
        tid = payload["orderFillTransaction"]["tradeOpened"]["tradeID"]
        srv.open_trades[tid].pop("stopLossOrder", None)
        payload.pop("stopLossOrderTransaction", None)
        payload["stopLossOrderCancelTransaction"] = {
            "id": "999",
            "reason": "STOP_LOSS_ON_FILL_LOSS",
        }
        return FakeHttpResponse(201, payload)

    server.post_order_hook = stop_rejected_hook

    with pytest.raises(BrokerOrderError, match="Stop loss rechazado"):
        broker.market_order("XAU_USD", 5, stop_loss=1990.0, client_id="sl-reject")

    # La posición debe haber sido cerrada inmediatamente.
    assert server.open_trades == {}
    put_closes = [c for c in server.calls if c["method"] == "PUT" and c["url"].endswith("/close")]
    assert len(put_closes) == 1


def test_incoherent_stop_and_closed_market_fail_without_post() -> None:
    server = FakeOandaServer(bid=2000.0, ask=2000.5, tradeable=True)
    broker = OandaBroker(make_settings(), session=server)

    # Largo con stop >= bid y corto con stop <= ask.
    with pytest.raises(ValueError, match="Stop inválido"):
        broker.market_order("XAU_USD", 1, stop_loss=2000.1, client_id="bad-sl-long")
    with pytest.raises(ValueError, match="Stop inválido"):
        broker.market_order("XAU_USD", -1, stop_loss=2000.2, client_id="bad-sl-short")
    with pytest.raises(ValueError, match="Take profit inválido"):
        broker.market_order("XAU_USD", 1, stop_loss=1995.0, take_profit=2000.4, client_id="bad-tp")
    assert [c for c in server.calls if c["method"] == "POST"] == []

    # Mercado cerrado (tradeable=false).
    server.tradeable = False
    with pytest.raises(MarketClosedError, match="Mercado cerrado"):
        broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="closed-mkt")
    assert [c for c in server.calls if c["method"] == "POST"] == []


def test_modify_stop_only_tightens_never_loosens() -> None:
    server = FakeOandaServer(bid=2010.0, ask=2010.4, display_precision=2)
    broker = OandaBroker(make_settings(), session=server)

    res = broker.market_order("XAU_USD", 3, stop_loss=1995.0, client_id="trail-1")
    assert res.trade_id is not None

    # Aflojar stop en un largo (1995 -> 1990) -> error sin PUT.
    with pytest.raises(ValueError, match="aflojar"):
        broker.modify_stop(res.trade_id, 1990.0)
    assert [c for c in server.calls if c["method"] == "PUT"] == []

    # Apretar stop en un largo (1995 -> 2002.121 redondea conservador hacia arriba 2002.13).
    broker.modify_stop(res.trade_id, 2002.121)
    puts = [c for c in server.calls if c["method"] == "PUT"]
    assert len(puts) == 1
    assert puts[0]["url"].endswith(f"/trades/{res.trade_id}/orders")
    assert puts[0]["json"]["stopLoss"]["price"] == "2002.13"


def test_429_retries_on_get_but_never_blind_retries_on_post() -> None:
    server = FakeOandaServer()
    sleeps: list[float] = []
    broker = OandaBroker(
        make_settings(),
        session=server,
        sleep_fn=sleeps.append,
        max_retries=2,
    )

    # 429 en GET -> reintenta respetando Retry-After.
    pricing_attempts = {"n": 0}

    def pricing_429(_call: dict[str, Any]) -> FakeHttpResponse | None:
        pricing_attempts["n"] += 1
        if pricing_attempts["n"] == 1:
            return FakeHttpResponse(
                429,
                {"errorMessage": "rate limit"},
                headers={"Retry-After": "2"},
            )
        return None

    server.get_pricing_hook = pricing_429
    q = broker.quote("XAU_USD")
    assert q.bid == 2000.0
    assert sleeps == [2.0]

    # 429 en POST de orden -> sin reintento ciego.
    sleeps.clear()
    server.post_order_hook = lambda _c, _s: FakeHttpResponse(429, {"errorMessage": "post limit"})
    with pytest.raises(OandaServerError, match="429"):
        broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="post-429")
    assert len([c for c in server.calls if c["method"] == "POST"]) == 1
    assert sleeps == []


def test_close_all_closes_longs_and_shorts_and_handles_failures() -> None:
    server = FakeOandaServer(bid=2000.0, ask=2000.4)
    broker = OandaBroker(make_settings(), session=server)

    broker.market_order("XAU_USD", 2, stop_loss=1990.0, client_id="long-a")
    broker.market_order("XAU_USD", -3, stop_loss=2010.0, client_id="short-b")
    positions = broker.open_positions()
    assert len(positions) == 1
    assert len(positions[0].trade_ids) == 2

    closed = broker.close_all("XAU_USD")
    assert len(closed) == 2
    assert {r.units for r in closed} == {-2.0, 3.0}
    assert broker.open_positions() == []


def test_close_all_partial_failure_does_not_exist_and_residual_open_check() -> None:
    # 1. Si falla cerrar una operación, continúa con las demás y lanza único error listando fallos.
    server = FakeOandaServer(bid=2000.0, ask=2000.4)
    broker = OandaBroker(make_settings(), session=server)
    r1 = broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="c1")
    r2 = broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="c2")
    r3 = broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="c3")
    assert r1.trade_id and r2.trade_id and r3.trade_id

    server.put_close_hooks[r2.trade_id] = lambda _c, _s: FakeHttpResponse(
        500, {"errorMessage": "fallo temporal"}
    )
    with pytest.raises(BrokerOrderError, match=r2.trade_id):
        broker.close_all("XAU_USD")
    # Las otras dos (r1 y r3) sí se intentaron y se cerraron.
    assert list(server.open_trades.keys()) == [r2.trade_id]

    # 2. "La operación no existe" (404 / TRADE_DOESNT_EXIST) cuenta como ya cerrada.
    server2 = FakeOandaServer(bid=2000.0, ask=2000.4)
    b2 = OandaBroker(make_settings(), session=server2)
    ra = b2.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="ca")
    rb = b2.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="cb")
    assert ra.trade_id and rb.trade_id

    def gone_already(_c: dict[str, Any], srv: FakeOandaServer) -> FakeHttpResponse:
        srv.open_trades.pop(ra.trade_id, None)
        return FakeHttpResponse(404, {"errorMessage": "TRADE_DOESNT_EXIST"})

    server2.put_close_hooks[ra.trade_id] = gone_already
    closed2 = b2.close_all("XAU_USD")
    assert len(closed2) == 1
    assert closed2[0].trade_id == rb.trade_id
    assert server2.open_trades == {}

    # 3. Al terminar, consulta /openTrades otra vez y falla si queda abierta alguna del instrumento.
    server3 = FakeOandaServer(bid=2000.0, ask=2000.4)
    b3 = OandaBroker(make_settings(), session=server3)
    rc = b3.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="cc")
    assert rc.trade_id

    def close_returns_200_without_closing(
        _c: dict[str, Any],
        _s: FakeOandaServer,
    ) -> FakeHttpResponse:
        return FakeHttpResponse(
            200,
            {
                "orderFillTransaction": {
                    "id": "888",
                    "instrument": "XAU_USD",
                    "units": "-1",
                    "price": "2000.00",
                    "time": "2024-03-01T14:05:00.000000000Z",
                    "tradesClosed": [{"tradeID": rc.trade_id, "units": "-1"}],
                }
            },
        )

    server3.put_close_hooks[rc.trade_id] = close_returns_200_without_closing
    with pytest.raises(BrokerOrderError, match="Quedaron operaciones abiertas"):
        b3.close_all("XAU_USD")


def test_token_never_leaks_in_errors_or_repr() -> None:
    server = FakeOandaServer()
    broker = OandaBroker(make_settings(), session=server)
    assert SECRET_TOKEN not in repr(broker)
    assert SECRET_TOKEN not in repr(broker._transport)

    server.post_order_hook = lambda _c, _s: FakeHttpResponse(
        401, {"errorMessage": f"Unauthorized bearer {SECRET_TOKEN}"}
    )
    with pytest.raises(OandaClientError) as exc_info:
        broker.market_order("XAU_USD", 1, stop_loss=1990.0, client_id="tok-check")
    assert SECRET_TOKEN not in str(exc_info.value)


def test_account_and_quote_parsing() -> None:
    server = FakeOandaServer(bid=2001.10, ask=2001.50)
    broker = OandaBroker(make_settings(), session=server)
    acc = broker.account()
    assert acc.account_id == PRACTICE_ID
    assert acc.equity == pytest.approx(10250.50)
    assert acc.balance == pytest.approx(10000.00)
    assert acc.margin_used == pytest.approx(500.00)
    assert acc.margin_available == pytest.approx(9750.50)
    assert acc.currency == "USD"
    assert acc.is_practice is True

    q = broker.quote("XAU_USD")
    assert q.bid == pytest.approx(2001.10)
    assert q.ask == pytest.approx(2001.50)
    assert q.mid == pytest.approx(2001.30)
    assert q.spread == pytest.approx(0.40)
    assert q.timestamp == pd.Timestamp("2024-03-01 14:00:00", tz="UTC")


@pytest.mark.skipif(
    os.getenv("OANDA_INTEGRATION") != "1",
    reason="Prueba de integración OANDA real desactivada (exporta OANDA_INTEGRATION=1)",
)
def test_oanda_practice_integration_open_and_close_one_unit() -> None:
    settings = Settings()
    broker = OandaBroker(settings)
    spec = broker.instrument_spec("XAU_USD")
    q = broker.quote("XAU_USD")
    if not q.tradeable:
        pytest.skip("Mercado XAU_USD cerrado en este momento")

    sl = round_price_conservative(
        q.bid - 10.0,
        side=1,
        role="stop",
        precision=spec.display_precision,
    )
    cid = f"integ-{uuid4().hex[:12]}"
    try:
        opened = broker.market_order("XAU_USD", 1, stop_loss=sl, client_id=cid)
        assert abs(opened.units) == 1
    finally:
        broker.close_all("XAU_USD")


# --- Revisión Claude: respuestas ambiguas a una orden ----------------------------
# Un 504 del gateway o un 2xx con cuerpo ilegible pueden llegar con la orden YA ejecutada.
# Antes, el adaptador lanzaba error y el bot creía no tener posición. Ahora consulta por
# client_id y devuelve la operación existente, sin reenviar.

_AMB_TOKEN = "SECRET-TOKEN-XYZ"
_AMB_ACC = "101-004-1234567-001"


class _AmbResp:
    def __init__(self, status: int, body: Any, bad_json: bool = False) -> None:
        self.status_code = status
        self._body = body
        self._bad = bad_json
        self.headers: dict[str, str] = {}
        self.text = "" if bad_json else str(body)

    def json(self) -> Any:
        if self._bad:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._body


class _AmbiguousOanda:
    """Servidor mínimo: ejecuta la orden y luego responde con `post_mode`."""

    def __init__(self, post_mode: str = "ok") -> None:
        self.post_mode = post_mode
        self.trades: list[dict[str, Any]] = []
        self.posts = 0
        self.next_id = 100

    def _trade(self, order: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        return {
            "id": str(self.next_id),
            "instrument": order["instrument"],
            "currentUnits": order["units"],
            "initialUnits": order["units"],
            "price": "2000.300",
            "openTime": "2024-03-06T10:00:00.000000000Z",
            "state": "OPEN",
            "clientExtensions": {"id": order["tradeClientExtensions"]["id"]},
            "stopLossOrder": {"price": order["stopLossOnFill"]["price"]},
        }

    def get(self, url: str, *, headers: Any, params: Any = None, timeout: float) -> _AmbResp:
        path = url.split(".com", 1)[1]
        if path == "/v3/accounts":
            return _AmbResp(200, {"accounts": [{"id": _AMB_ACC}]})
        if path.endswith("/summary"):
            return _AmbResp(
                200,
                {
                    "account": {
                        "id": _AMB_ACC,
                        "NAV": "10000",
                        "balance": "10000",
                        "marginUsed": "0",
                        "marginAvailable": "10000",
                        "currency": "USD",
                    }
                },
            )
        if path.endswith("/instruments"):
            return _AmbResp(
                200,
                {
                    "instruments": [
                        {
                            "name": "XAU_USD",
                            "displayPrecision": 3,
                            "minimumTradeSize": "1",
                            "maximumOrderUnits": "1000",
                            "marginRate": "0.05",
                        }
                    ]
                },
            )
        if path.endswith("/pricing"):
            return _AmbResp(
                200,
                {
                    "prices": [
                        {
                            "tradeable": True,
                            "bids": [{"price": "2000.000"}],
                            "asks": [{"price": "2000.300"}],
                            "time": "2024-03-06T10:00:00.000000000Z",
                        }
                    ]
                },
            )
        if path.endswith("/openTrades"):
            return _AmbResp(200, {"trades": self.trades})
        if "/trades/@" in path:
            cid = path.rsplit("@", 1)[1]
            for t in self.trades:
                if t["clientExtensions"]["id"] == cid:
                    return _AmbResp(200, {"trade": t})
            return _AmbResp(404, {"errorMessage": "TRADE_DOESNT_EXIST"})
        if "/trades/" in path:
            tid = path.rsplit("/", 1)[1]
            for t in self.trades:
                if t["id"] == tid:
                    return _AmbResp(200, {"trade": t})
            return _AmbResp(404, {"errorMessage": "not found"})
        if path.endswith("/transactions"):
            return _AmbResp(200, {"pages": [], "count": 0})  # como la API real: sin lista
        raise AssertionError(f"GET inesperado {path}")

    def post(self, url: str, *, headers: Any, json: dict[str, Any], timeout: float) -> _AmbResp:
        self.posts += 1
        trade = self._trade(json["order"])
        self.trades.append(trade)
        if self.post_mode == "504":
            return _AmbResp(504, {"errorMessage": "Gateway Timeout"})
        if self.post_mode == "bad_json":
            return _AmbResp(201, None, bad_json=True)
        if self.post_mode == "timeout":
            raise requests.Timeout("read timed out")
        return _AmbResp(
            201,
            {
                "orderFillTransaction": {
                    "id": "900",
                    "price": "2000.300",
                    "units": json["order"]["units"],
                    "time": "2024-03-06T10:00:00.000000000Z",
                    "instrument": "XAU_USD",
                    "tradeOpened": {"tradeID": trade["id"]},
                }
            },
        )

    def put(self, url: str, *, headers: Any, json: dict[str, Any], timeout: float) -> _AmbResp:
        raise AssertionError("PUT inesperado")


def _amb_broker(server: _AmbiguousOanda) -> OandaBroker:
    s = Settings(_env_file=None, oanda_account_id=_AMB_ACC, oanda_api_token=_AMB_TOKEN)
    return OandaBroker(s, session=server, sleep_fn=lambda _: None)


@pytest.mark.parametrize("mode", ["timeout", "504", "bad_json"])
def test_review_ambiguous_order_response_is_reconciled_not_duplicated(mode: str) -> None:
    server = _AmbiguousOanda(mode)
    b = _amb_broker(server)
    try:
        result = b.market_order(
            "XAU_USD", 5, stop_loss=1990.0, take_profit=2020.0, client_id="cid-1"
        )
    except Exception as exc:  # aceptable solo si no se duplicó y el error lo dice claro
        assert server.posts == 1, f"{mode}: orden duplicada ({server.posts} POST)"
        pytest.fail(
            f"{mode}: la orden SÍ se ejecutó pero el adaptador lanzó {type(exc).__name__}: {exc}"
        )
    assert server.posts == 1
    assert result.trade_id == server.trades[0]["id"]
