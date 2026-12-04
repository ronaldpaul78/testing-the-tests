"""Adaptador de bróker para OANDA v20 REST (entorno practice por defecto, SPEC §2).

Reutiliza `OandaRestTransport`, los errores y el saneado de secretos definidos en
`data/oanda_history.py`, y la regla de no aflojar el stop de `risk_manager.py`.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Literal, Protocol

import pandas as pd

from gold_quant_bot.config.settings import Settings
from gold_quant_bot.data.oanda_history import (
    OANDA_BASE_URLS,
    HttpResponseProtocol,
    OandaAPIError,
    OandaClientError,
    OandaRestTransport,
    OandaServerError,
    validate_instrument,
)
from gold_quant_bot.execution.broker_base import (
    AccountState,
    Broker,
    BrokerConfigError,
    BrokerOrderError,
    InstrumentSpec,
    MarketClosedError,
    OrderResult,
    Position,
    Quote,
)
from gold_quant_bot.execution.risk_manager import update_trailing_stop

logger = logging.getLogger(__name__)


class OandaSessionProtocol(Protocol):
    """Sesión HTTP compatible con `requests.Session` para GET, POST y PUT."""

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        params: Mapping[str, str | int],
        timeout: float,
    ) -> HttpResponseProtocol: ...

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: Mapping[str, Any],
        timeout: float,
    ) -> HttpResponseProtocol: ...

    def put(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        json: Mapping[str, Any],
        timeout: float,
    ) -> HttpResponseProtocol: ...


def round_price_conservative(
    price: float,
    *,
    side: int,
    role: Literal["stop", "take_profit"],
    precision: int,
) -> float:
    """Redondea stop o take profit a `precision` decimales hacia el precio de entrada.

    - Largo (`side=1`): el stop (por debajo) se redondea hacia arriba (`ROUND_CEILING`)
      para que la pérdida máxima nunca supere la calculada por el gestor de riesgo; el TP
      (por encima) se redondea hacia abajo (`ROUND_FLOOR`).
    - Corto (`side=-1`): el stop (por encima) se redondea hacia abajo (`ROUND_FLOOR`)
      y el TP (por debajo) hacia arriba (`ROUND_CEILING`).
    """
    if side not in (1, -1):
        raise ValueError("side debe ser 1 o -1")
    if precision < 0:
        raise ValueError("precision debe ser >= 0")
    if not (math.isfinite(price) and price > 0):
        raise ValueError("price debe ser positivo y finito")

    if (side > 0 and role == "stop") or (side < 0 and role == "take_profit"):
        mode = ROUND_CEILING
    else:
        mode = ROUND_FLOOR

    quantum = Decimal("1") if precision == 0 else Decimal(10) ** (-precision)
    quantized = Decimal(str(price)).quantize(quantum, rounding=mode)
    return float(quantized)


def _format_price(price: float, precision: int) -> str:
    return f"{price:.{precision}f}"


def _parse_utc_time(raw_time: Any) -> pd.Timestamp:
    if not isinstance(raw_time, str) or not raw_time.strip():
        raise BrokerOrderError("Marca temporal ausente en respuesta de OANDA")
    ts = pd.Timestamp(raw_time)
    if pd.isna(ts) or ts.tzinfo is None:
        raise BrokerOrderError(f"Marca temporal sin zona horaria en OANDA: {raw_time!r}")
    return ts.tz_convert("UTC")


def _is_trade_not_found_error(exc: OandaAPIError) -> bool:
    msg = str(exc).lower()
    if exc.status_code == 404:
        return True
    return "doesnt_exist" in msg or "does not exist" in msg or "no existe" in msg


class OandaBroker(Broker):
    """Adaptador de ejecución sobre la API REST v20 de OANDA."""

    def __init__(
        self,
        settings: Settings,
        *,
        session: OandaSessionProtocol | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        timeout: float = 15.0,
        max_retries: int = 3,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        base_url_override: str | None = None,
    ) -> None:
        account_id = settings.oanda_account_id.strip()
        if not account_id:
            raise BrokerConfigError("Falta OANDA_ACCOUNT_ID en la configuración (.env)")
        if not settings.oanda_api_token.strip():
            raise BrokerConfigError("Falta OANDA_API_TOKEN en la configuración (.env)")

        expected_url = OANDA_BASE_URLS[settings.oanda_environment]
        effective_url = (
            base_url_override.rstrip("/") if base_url_override is not None else expected_url
        )
        if settings.paper_trading and effective_url != OANDA_BASE_URLS["practice"]:
            raise BrokerConfigError(
                "Con PAPER_TRADING=true solo se permite https://api-fxpractice.oanda.com"
            )

        self._paper_trading = settings.paper_trading
        self._account_id = account_id
        self._transport = OandaRestTransport(
            environment=settings.oanda_environment,
            token=settings.oanda_api_token,
            session=session,
            sleep_fn=sleep_fn,
            timeout=timeout,
            max_retries=max_retries,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            base_url_override=effective_url,
        )
        self._specs: dict[str, InstrumentSpec] = {}
        self._verify_startup_account()

    def __repr__(self) -> str:
        return (
            f"OandaBroker(account_id={self._account_id!r}, "
            f"paper_trading={self._paper_trading!r}, "
            f"base_url={self._transport.base_url!r})"
        )

    @property
    def base_url(self) -> str:
        return self._transport.base_url

    @property
    def account_id(self) -> str:
        return self._account_id

    def _verify_startup_account(self) -> None:
        accounts_payload = self._transport.get_json("/v3/accounts")
        raw_accounts = accounts_payload.get("accounts")
        if not isinstance(raw_accounts, list):
            raise BrokerConfigError("Respuesta inválida de /v3/accounts al verificar la cuenta")

        matched: Mapping[str, Any] | None = None
        for entry in raw_accounts:
            if isinstance(entry, Mapping) and str(entry.get("id", "")) == self._account_id:
                matched = entry
                break
        if matched is None:
            raise BrokerConfigError(
                f"OANDA_ACCOUNT_ID ({self._account_id}) no coincide con ninguna cuenta del token"
            )

        summary_payload = self._transport.get_json(f"/v3/accounts/{self._account_id}/summary")
        acct = summary_payload.get("account")
        if not isinstance(acct, Mapping) or str(acct.get("id", "")) != self._account_id:
            raise BrokerConfigError("Resumen de cuenta OANDA inválido o no coincidente")

        if self._paper_trading:
            self._assert_practice_metadata(matched)
            self._assert_practice_metadata(acct)
            if not self._account_id.startswith("101-"):
                logger.warning(
                    "OANDA_ACCOUNT_ID %s no empieza por '101-' operando contra %s",
                    self._account_id,
                    self.base_url,
                )

    @staticmethod
    def _assert_practice_metadata(info: Mapping[str, Any]) -> None:
        if info.get("is_practice") is False or info.get("isPractice") is False:
            raise BrokerConfigError(
                "La cuenta OANDA reporta no ser de práctica (PAPER_TRADING=true)"
            )
        env_raw = info.get("environment")
        if isinstance(env_raw, str) and env_raw.strip().lower() == "live":
            raise BrokerConfigError("La cuenta OANDA es de entorno live (PAPER_TRADING=true)")

    def account(self) -> AccountState:
        payload = self._transport.get_json(f"/v3/accounts/{self._account_id}/summary")
        acct = payload.get("account")
        if not isinstance(acct, Mapping):
            raise BrokerOrderError("Respuesta inválida en summary de cuenta OANDA")
        return AccountState(
            account_id=str(acct["id"]),
            equity=float(acct["NAV"]),
            balance=float(acct["balance"]),
            margin_used=float(acct["marginUsed"]),
            margin_available=float(acct["marginAvailable"]),
            currency=str(acct["currency"]),
            is_practice=self._paper_trading and self.base_url == OANDA_BASE_URLS["practice"],
        )

    def instrument_spec(self, instrument: str) -> InstrumentSpec:
        inst = validate_instrument(instrument)
        if inst in self._specs:
            return self._specs[inst]

        payload = self._transport.get_json(
            f"/v3/accounts/{self._account_id}/instruments",
            params={"instruments": inst},
        )
        raw_list = payload.get("instruments")
        if not isinstance(raw_list, list) or not raw_list:
            raise BrokerOrderError(f"No se encontró especificación para {inst}")
        item = raw_list[0]
        if not isinstance(item, Mapping):
            raise BrokerOrderError(f"Especificación inválida para {inst}")

        spec = InstrumentSpec(
            instrument=str(item.get("name", inst)),
            display_precision=int(item["displayPrecision"]),
            min_units=float(item["minimumTradeSize"]),
            max_units=float(item["maximumOrderUnits"]),
            margin_rate=float(item["marginRate"]),
        )
        self._specs[inst] = spec
        return spec

    def quote(self, instrument: str) -> Quote:
        inst = validate_instrument(instrument)
        payload = self._transport.get_json(
            f"/v3/accounts/{self._account_id}/pricing",
            params={"instruments": inst},
        )
        prices = payload.get("prices")
        if not isinstance(prices, list) or not prices:
            raise BrokerOrderError(f"No se recibió cotización para {inst}")
        p = prices[0]
        if not isinstance(p, Mapping):
            raise BrokerOrderError(f"Cotización inválida para {inst}")

        tradeable = bool(p.get("tradeable", False))
        bids = p.get("bids") or []
        asks = p.get("asks") or []
        bid = float(bids[0]["price"]) if bids else float(p["closeoutBid"])
        ask = float(asks[0]["price"]) if asks else float(p["closeoutAsk"])
        ts = _parse_utc_time(p.get("time"))
        return Quote(instrument=inst, bid=bid, ask=ask, timestamp=ts, tradeable=tradeable)

    def _get_open_trades(self, instrument: str | None = None) -> list[Mapping[str, Any]]:
        payload = self._transport.get_json(f"/v3/accounts/{self._account_id}/openTrades")
        raw_trades = payload.get("trades")
        if not isinstance(raw_trades, list):
            raise BrokerOrderError("Respuesta inválida de /openTrades en OANDA")
        out: list[Mapping[str, Any]] = []
        for t in raw_trades:
            if not isinstance(t, Mapping):
                continue
            if instrument is not None and str(t.get("instrument", "")) != instrument:
                continue
            out.append(t)
        return out

    def open_positions(self) -> list[Position]:
        trades = self._get_open_trades()
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for tr in trades:
            grouped[str(tr["instrument"])].append(tr)

        positions: list[Position] = []
        for inst, items in grouped.items():
            signed_units = [float(t["currentUnits"]) for t in items]
            abs_weights = [abs(u) for u in signed_units]
            total_units = float(sum(signed_units))
            total_abs = float(sum(abs_weights))
            avg_price = (
                sum(float(t["price"]) * w for t, w in zip(items, abs_weights, strict=True))
                / total_abs
                if total_abs > 0
                else float(items[0]["price"])
            )

            stops = [
                float(t["stopLossOrder"]["price"])
                for t in items
                if isinstance(t.get("stopLossOrder"), Mapping) and "price" in t["stopLossOrder"]
            ]
            tps = [
                float(t["takeProfitOrder"]["price"])
                for t in items
                if isinstance(t.get("takeProfitOrder"), Mapping) and "price" in t["takeProfitOrder"]
            ]
            stop_val = (min(stops) if total_units >= 0 else max(stops)) if stops else None
            tp_val = (min(tps) if total_units >= 0 else max(tps)) if tps else None

            positions.append(
                Position(
                    instrument=inst,
                    units=total_units,
                    average_price=avg_price,
                    stop_loss=stop_val,
                    take_profit=tp_val,
                    trade_ids=tuple(str(t["id"]) for t in items),
                )
            )
        return positions

    def market_order(
        self,
        instrument: str,
        units: int,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        client_id: str | None = None,
    ) -> OrderResult:
        if stop_loss is None or not (math.isfinite(stop_loss) and stop_loss > 0):
            raise ValueError("stop_loss es obligatorio y debe ser positivo y finito")
        if take_profit is not None and not (math.isfinite(take_profit) and take_profit > 0):
            raise ValueError("take_profit debe ser positivo y finito")
        if isinstance(units, bool) or not isinstance(units, int) or units == 0:
            raise ValueError("units debe ser un entero distinto de cero")

        inst = validate_instrument(instrument)
        if client_id is None:
            cid = f"gqb-{uuid.uuid4().hex[:20]}"
        else:
            cid = client_id.strip()
            if not cid or "@" in cid:
                raise ValueError("client_id no puede estar vacío ni contener '@'")

        spec = self.instrument_spec(inst)
        abs_units = abs(units)
        if abs_units < spec.min_units or abs_units > spec.max_units:
            raise ValueError(
                f"Unidades {abs_units} fuera de los límites [{spec.min_units}, {spec.max_units}] "
                f"para {inst}"
            )

        q = self.quote(inst)
        if not q.tradeable:
            raise MarketClosedError(f"Mercado cerrado para {inst} (tradeable=false)")

        side = 1 if units > 0 else -1
        sl_rounded = round_price_conservative(
            stop_loss,
            side=side,
            role="stop",
            precision=spec.display_precision,
        )
        tp_rounded = (
            round_price_conservative(
                take_profit,
                side=side,
                role="take_profit",
                precision=spec.display_precision,
            )
            if take_profit is not None
            else None
        )

        if side > 0:
            if sl_rounded >= q.bid:
                raise ValueError(f"Stop inválido para largo: {sl_rounded} >= bid {q.bid}")
            if tp_rounded is not None and tp_rounded <= q.ask:
                raise ValueError(f"Take profit inválido para largo: {tp_rounded} <= ask {q.ask}")
        else:
            if sl_rounded <= q.ask:
                raise ValueError(f"Stop inválido para corto: {sl_rounded} <= ask {q.ask}")
            if tp_rounded is not None and tp_rounded >= q.bid:
                raise ValueError(f"Take profit inválido para corto: {tp_rounded} >= bid {q.bid}")

        order_body: dict[str, Any] = {
            "type": "MARKET",
            "instrument": inst,
            "units": str(units),
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
            "clientExtensions": {"id": cid},
            "tradeClientExtensions": {"id": cid},
            "stopLossOnFill": {
                "price": _format_price(sl_rounded, spec.display_precision),
                "timeInForce": "GTC",
            },
        }
        if tp_rounded is not None:
            order_body["takeProfitOnFill"] = {
                "price": _format_price(tp_rounded, spec.display_precision),
                "timeInForce": "GTC",
            }

        endpoint = f"/v3/accounts/{self._account_id}/orders"
        payload = self._submit_order_idempotent(
            endpoint=endpoint,
            body={"order": order_body},
            client_id=cid,
            instrument=inst,
            quote_before=q,
            sl_price=sl_rounded,
            tp_price=tp_rounded,
        )
        if isinstance(payload, OrderResult):
            return payload
        return self._handle_order_response(
            payload,
            instrument=inst,
            quote_before=q,
            sl_price=sl_rounded,
            tp_price=tp_rounded,
        )

    def _submit_order_idempotent(
        self,
        *,
        endpoint: str,
        body: Mapping[str, Any],
        client_id: str,
        instrument: str,
        quote_before: Quote,
        sl_price: float,
        tp_price: float | None,
    ) -> Mapping[str, Any] | OrderResult:
        try:
            return self._transport.send_json("POST", endpoint, payload=body)
        except OandaServerError as first_err:
            # Ambiguo = la orden pudo ejecutarse: timeout/red (OandaNetworkError), 5xx del
            # gateway o un 2xx con cuerpo ilegible. Un 429 es un rechazo sin ejecución.
            if first_err.status_code == 429:
                raise
            existing = self._lookup_by_client_id(
                client_id,
                instrument=instrument,
                quote_before=quote_before,
                sl_price=sl_price,
                tp_price=tp_price,
            )
            if existing is not None:
                return existing
            # Confirmado que no existe operación/ejecución previa: único reenvío permitido.
            try:
                return self._transport.send_json("POST", endpoint, payload=body)
            except OandaAPIError as second_err:
                raise BrokerOrderError(
                    f"Fallo tras único reenvío idempotente de orden {client_id}: {second_err}"
                ) from first_err

    def _lookup_by_client_id(
        self,
        client_id: str,
        *,
        instrument: str,
        quote_before: Quote,
        sl_price: float,
        tp_price: float | None,
    ) -> OrderResult | None:
        # 1. Buscar en operaciones abiertas por clientExtensions.id.
        for tr in self._get_open_trades(instrument):
            ext = tr.get("clientExtensions")
            if isinstance(ext, Mapping) and str(ext.get("id", "")) == client_id:
                return self._order_result_from_trade(
                    tr,
                    order_id=str(tr.get("id", client_id)),
                    quote_before=quote_before,
                    sl_price=sl_price,
                    tp_price=tp_price,
                )

        # 2. Consultar directamente /trades/@{client_id}.
        try:
            tr_payload = self._transport.get_json(
                f"/v3/accounts/{self._account_id}/trades/@{client_id}"
            )
            tr_obj = tr_payload.get("trade")
            if isinstance(tr_obj, Mapping):
                return self._order_result_from_trade(
                    tr_obj,
                    order_id=str(tr_obj.get("id", client_id)),
                    quote_before=quote_before,
                    sl_price=sl_price,
                    tp_price=tp_price,
                )
        except OandaClientError as exc:
            if not _is_trade_not_found_error(exc):
                raise

        # 3. Revisar transacciones recientes de ejecución con clientExtensions.id.
        tx_payload = self._transport.get_json(f"/v3/accounts/{self._account_id}/transactions")
        raw_txs = tx_payload.get("transactions")
        if isinstance(raw_txs, list):
            for tx in raw_txs:
                if not isinstance(tx, Mapping):
                    continue
                ext = tx.get("clientExtensions")
                if (
                    isinstance(ext, Mapping)
                    and str(ext.get("id", "")) == client_id
                    and str(tx.get("type", "")) == "ORDER_FILL"
                ):
                    return self._order_result_from_fill(
                        tx,
                        instrument=instrument,
                        quote_before=quote_before,
                        sl_price=sl_price,
                        tp_price=tp_price,
                    )
        return None

    def _order_result_from_trade(
        self,
        tr: Mapping[str, Any],
        *,
        order_id: str,
        quote_before: Quote,
        sl_price: float,
        tp_price: float | None,
    ) -> OrderResult:
        trade_id = str(tr["id"])
        inst = str(tr["instrument"])
        units = float(tr["currentUnits"]) if "currentUnits" in tr else float(tr["initialUnits"])
        fill_price = float(tr["price"])
        ts = _parse_utc_time(tr["openTime"])

        state = str(tr.get("state", "OPEN")).upper()
        if state == "OPEN" and not isinstance(tr.get("stopLossOrder"), Mapping):
            self._emergency_close_trade(trade_id, instrument=inst)
            raise BrokerOrderError(
                f"Operación {trade_id} abierta sin stop loss tras verificación; "
                "cerrada de inmediato"
            )

        slippage = fill_price - quote_before.ask if units > 0 else quote_before.bid - fill_price
        return OrderResult(
            order_id=order_id,
            trade_id=trade_id,
            instrument=inst,
            units=units,
            price=fill_price,
            timestamp=ts,
            slippage=slippage,
            stop_loss=sl_price,
            take_profit=tp_price,
        )

    def _order_result_from_fill(
        self,
        fill: Mapping[str, Any],
        *,
        instrument: str,
        quote_before: Quote | None,
        sl_price: float | None,
        tp_price: float | None,
    ) -> OrderResult:
        fill_price = float(fill["price"])
        units = float(fill["units"])
        ts = _parse_utc_time(fill["time"])
        trade_id: str | None = None
        if isinstance(fill.get("tradeOpened"), Mapping):
            trade_id = str(fill["tradeOpened"]["tradeID"])
        elif isinstance(fill.get("tradesClosed"), list) and fill["tradesClosed"]:
            trade_id = str(fill["tradesClosed"][0]["tradeID"])

        if quote_before is None:
            slippage = 0.0
        elif units > 0:
            slippage = fill_price - quote_before.ask
        else:
            slippage = quote_before.bid - fill_price

        return OrderResult(
            order_id=str(fill["id"]),
            trade_id=trade_id,
            instrument=str(fill.get("instrument", instrument)),
            units=units,
            price=fill_price,
            timestamp=ts,
            slippage=slippage,
            stop_loss=sl_price,
            take_profit=tp_price,
        )

    def _handle_order_response(
        self,
        payload: Mapping[str, Any],
        *,
        instrument: str,
        quote_before: Quote,
        sl_price: float,
        tp_price: float | None,
    ) -> OrderResult:
        fill = payload.get("orderFillTransaction")
        if not isinstance(fill, Mapping):
            cancel = payload.get("orderCancelTransaction")
            reason = (
                str(cancel.get("reason", "orden cancelada"))
                if isinstance(cancel, Mapping)
                else "orden no ejecutada"
            )
            raise BrokerOrderError(f"Orden no ejecutada en OANDA ({reason})")

        result = self._order_result_from_fill(
            fill,
            instrument=instrument,
            quote_before=quote_before,
            sl_price=sl_price,
            tp_price=tp_price,
        )

        # Garantizar que el stop loss no fue rechazado tras el fill.
        stop_rejected = (
            "stopLossOrderCancelTransaction" in payload
            or "stopLossOrderRejectTransaction" in payload
        )
        trade_opened = fill.get("tradeOpened")
        if not stop_rejected and isinstance(trade_opened, Mapping):
            has_sl_tx = "stopLossOrderTransaction" in payload or "stopLossOrderID" in trade_opened
            if not has_sl_tx and result.trade_id is not None:
                tr_info = self._transport.get_json(
                    f"/v3/accounts/{self._account_id}/trades/{result.trade_id}"
                ).get("trade")
                if not isinstance(tr_info, Mapping) or not isinstance(
                    tr_info.get("stopLossOrder"), Mapping
                ):
                    stop_rejected = True

        if stop_rejected:
            if result.trade_id is not None:
                self._emergency_close_trade(result.trade_id, instrument=instrument)
            else:
                self.close_all(instrument)
            raise BrokerOrderError(
                f"Stop loss rechazado para {instrument} tras la ejecución; posición cerrada"
            )

        return result

    def _close_trade_request(self, trade_id: str) -> Mapping[str, Any] | None:
        endpoint = f"/v3/accounts/{self._account_id}/trades/{trade_id}/close"
        try:
            return self._transport.send_json("PUT", endpoint, payload={"units": "ALL"})
        except OandaClientError as exc:
            if _is_trade_not_found_error(exc):
                return None
            raise

    def _emergency_close_trade(self, trade_id: str, *, instrument: str) -> None:
        try:
            self._close_trade_request(trade_id)
        except Exception as exc:
            raise BrokerOrderError(
                f"CRÍTICO: stop rechazado y fallo al cerrar trade {trade_id} ({instrument}): {exc}"
            ) from exc

    def modify_stop(self, trade_id: str, new_stop: float) -> None:
        tid = trade_id.strip()
        if not tid:
            raise ValueError("trade_id no puede estar vacío")
        if not (math.isfinite(new_stop) and new_stop > 0):
            raise ValueError("new_stop debe ser positivo y finito")

        tr_payload = self._transport.get_json(f"/v3/accounts/{self._account_id}/trades/{tid}")
        tr = tr_payload.get("trade")
        if not isinstance(tr, Mapping):
            raise BrokerOrderError(f"Respuesta inválida al consultar trade {tid}")

        inst = str(tr["instrument"])
        units = float(tr["currentUnits"])
        side = 1 if units > 0 else -1
        spec = self.instrument_spec(inst)
        rounded_stop = round_price_conservative(
            new_stop,
            side=side,
            role="stop",
            precision=spec.display_precision,
        )

        sl_order = tr.get("stopLossOrder")
        if isinstance(sl_order, Mapping) and "price" in sl_order:
            current_stop = float(sl_order["price"])
            # Reutiliza la regla de `update_trailing_stop`: solo puede apretar.
            tightened = update_trailing_stop(
                side,
                current_stop,
                rounded_stop + side * 1.0,
                trail_dist=1.0,
            )
            if (side > 0 and rounded_stop < current_stop) or (
                side < 0 and rounded_stop > current_stop
            ):
                raise ValueError(
                    f"modify_stop no puede aflojar el stop actual "
                    f"({current_stop} -> {rounded_stop})"
                )
            if tightened == current_stop:
                return
            target_stop = tightened
        else:
            target_stop = rounded_stop

        self._transport.send_json(
            "PUT",
            f"/v3/accounts/{self._account_id}/trades/{tid}/orders",
            payload={
                "stopLoss": {
                    "price": _format_price(target_stop, spec.display_precision),
                    "timeInForce": "GTC",
                }
            },
        )

    def close_all(self, instrument: str) -> list[OrderResult]:
        inst = validate_instrument(instrument)
        trades = self._get_open_trades(inst)
        results: list[OrderResult] = []
        failures: list[str] = []

        for tr in trades:
            tid = str(tr["id"])
            try:
                resp = self._close_trade_request(tid)
            except (OandaAPIError, BrokerOrderError, ValueError) as exc:
                failures.append(f"{tid}: {exc}")
                continue

            if resp is None:
                # "La operación no existe" cuenta como ya cerrada.
                continue

            fill = resp.get("orderFillTransaction")
            if isinstance(fill, Mapping):
                results.append(
                    self._order_result_from_fill(
                        fill,
                        instrument=inst,
                        quote_before=None,
                        sl_price=None,
                        tp_price=None,
                    )
                )
            else:
                cancel = resp.get("orderCancelTransaction")
                reason = str(cancel.get("reason", "")) if isinstance(cancel, Mapping) else ""
                if "DOESNT_EXIST" in reason.upper():
                    continue
                detail = reason or "desconocido"
                failures.append(f"{tid}: respuesta sin orderFillTransaction ({detail})")

        if failures:
            raise BrokerOrderError(f"Fallo al cerrar operaciones de {inst}: {', '.join(failures)}")

        remaining = self._get_open_trades(inst)
        if remaining:
            rem_ids = [str(t["id"]) for t in remaining]
            raise BrokerOrderError(
                f"Quedaron operaciones abiertas para {inst} tras close_all: {rem_ids}"
            )

        return results
