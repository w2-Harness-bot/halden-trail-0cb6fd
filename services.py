"""Adapter between the returns app and Halden Trail's real Sim Hours services (world 2.0.0).

The policy engine works in dollars on a normalised order. The services work in US cents and use
their own field names. Every translation between the two lives here, so `rules.py` never sees a
service detail and no caller can send dollars where cents are expected.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from zoneinfo import ZoneInfo

SHOP_TZ = ZoneInfo("America/New_York")
SHIP_LINE = "SHIP"
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
NOT_FOUND = ("not_found", "not found", "unknown_order", "unknown order", "no such order", "order_unknown")


def to_cents(dollars: Any) -> int:
    return int((Decimal(str(dollars)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def to_dollars(cents: Any) -> float:
    return float(Decimal(str(cents or 0)) / 100)


def shop_date(virtual_now: str) -> str:
    """The shop's local calendar date (US Eastern) for a virtual timestamp; day counts use this."""
    raw = str(virtual_now).strip()
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw
    if ts.tzinfo is not None:
        ts = ts.astimezone(SHOP_TZ)
    return ts.date().isoformat()


def _first(obj: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if obj.get(key) not in (None, ""):
            return obj[key]
    return None


def _customer_id(value: Any) -> str:
    if isinstance(value, dict):
        value = _first(value, "customer_id", "id", "customer", "email")
    return str(value or "")


def _rows(value: Any, key: str) -> list[dict[str, Any]]:
    """A list of rows, or a map whose key is the row's id: {"L1": {...}} -> [{"line_id": "L1", ...}]."""
    if isinstance(value, dict):
        return [{key: k, **v} if isinstance(v, dict) else {key: k, "list_price": v} for k, v in value.items()]
    return [v for v in value or [] if isinstance(v, dict)]


def normalize_order(raw: dict[str, Any], order_id: str = "") -> dict[str, Any]:
    """Real order (cents, SHIP line, delivered_on) -> the dollar order `rules.py` reads."""
    if isinstance(raw.get("order"), dict):
        # Tickets come as {ticket_id, text, ticket: {...}}; an order may be split the same way.
        raw = {**{k: v for k, v in raw.items() if k != "order"}, **{k: v for k, v in raw["order"].items() if v not in (None, "", [])}}
    lines: list[dict[str, Any]] = []
    shipping_fee = 0.0
    for ln in _rows(raw.get("lines"), "line_id"):
        paid = int(ln.get("paid") or 0)
        settled = int(ln.get("refunded") or 0) + int(ln.get("credited") or 0)
        if ln.get("remaining") is not None:
            settled = max(settled, paid - int(ln["remaining"]))
        if str(_first(ln, "line_id", "id")) == SHIP_LINE:
            shipping_fee = to_dollars(max(0, paid - settled))
            continue
        parts = _first(ln, "kit_parts", "parts", "kit") or []
        if isinstance(parts, dict) and parts.get("parts"):
            parts = parts["parts"]
        parts = _rows(parts, "name")
        lines.append(
            {
                "line_id": str(_first(ln, "line_id", "id")),
                "sku": ln.get("sku"),
                "name": ln.get("name") or ln.get("sku") or "item",
                "price_paid": to_dollars(paid),
                "already_refunded": to_dollars(settled),
                "final_sale": bool(ln.get("final_sale")),
                "kit_parts": [
                    {"name": p.get("name") or p.get("sku") or "", "list_price": to_dollars(p.get("list_price"))}
                    for p in parts
                    if isinstance(p, dict)
                ],
            }
        )
    customer_id = _customer_id(raw.get("customer"))
    return {
        "order_id": str(_first(raw, "order_id", "id") or order_id),
        "customer_id": customer_id,
        "customer_email": str(raw.get("email") or customer_id),
        "delivery_date": str(raw.get("delivered_on") or "")[:10],
        "undelivered": not raw.get("delivered_on"),
        "gift": bool(raw.get("gift")),
        "open_dispute": bool(raw.get("dispute_open")),
        "shipping_fee": shipping_fee,
        "lines": lines,
    }


def normalize_approval(payload: dict[str, Any]) -> dict[str, Any]:
    """Real approval.decided data -> the app's payload. The approval id is the event identity, so a
    duplicate decision is recognised even when it arrives under a new webhook id."""
    out = dict(payload)
    approval_id = str(payload.get("approval_id") or "")
    out["event_id"] = f"approval:{approval_id}"
    if payload.get("amount") is not None:
        out["amount"] = to_dollars(payload["amount"])
    return out


class HaldenServices:
    """Same `call_tool` surface as ProductWorldClient, translated to the real service contract.

    One instance per delivery: it remembers the ticket's customer, who receives any store credit
    (a gift recipient is not the person who placed the order).
    """

    def __init__(self, world: Any, store: Any) -> None:
        self.world = world
        self.store = store
        self.ticket: dict[str, Any] = {}

    def _order_customer(self, order_id: str) -> str:
        rec = self.store.get_pending(f"order_customer:{order_id}") or {}
        return str(rec.get("customer") or "")

    async def _get_order(self, order_id: str) -> dict[str, Any]:
        try:
            raw = await self.world.call_tool("payments_get_order", {"order_id": order_id})
        except RuntimeError as exc:
            if any(tok in str(exc).lower() for tok in NOT_FOUND):
                return {}
            raise
        if not isinstance(raw, dict) or not (raw.get("lines") or isinstance(raw.get("order"), dict)):
            return {}
        order = normalize_order(raw, order_id)
        self.store.put_pending(f"order_customer:{order['order_id']}", {"customer": order["customer_id"]})
        return order

    async def _find_orders(self, query: str) -> list[dict[str, Any]]:
        # R9 accepts an order number or a matching email. A help-desk customer id is neither.
        # Only the address the reader accepted: the raw message may hold one inside a hidden instruction.
        queries = [query] if "@" in query else []
        for q in dict.fromkeys(queries):
            try:
                raw = await self.world.call_tool("payments_find_orders", {"query": q})
            except RuntimeError as exc:
                if any(tok in str(exc).lower() for tok in (*NOT_FOUND, "no_orders", "no_match", "customer_unknown", "unknown_customer", "email_unknown", "unknown_email")):
                    continue
                raise
            found = _first(raw, "order_ids", "orders", "ids", "results") if isinstance(raw, dict) else raw
            if isinstance(found, dict):
                found = list(found)  # a map keyed by order id
            ids = [str(_first(o, "order_id", "id") if isinstance(o, dict) else o) for o in (found or [])]
            if ids:
                orders = [await self._get_order(oid) for oid in ids[:10]]
                return [o for o in orders if o]
        return []

    async def load_ticket(self, ticket_id: str, order_id: str | None = None) -> dict[str, Any]:
        raw = await self.world.call_tool("helpdesk_get_ticket", {"ticket_id": ticket_id})
        raw = raw if isinstance(raw, dict) else {}
        inner = raw.get("ticket") if isinstance(raw.get("ticket"), dict) else {}
        merged = {**inner, **{k: v for k, v in raw.items() if k != "ticket" and v not in (None, "")}}
        customer = _customer_id(_first(merged, "customer", "customer_id", "requester", "email", "customer_email", "from"))
        self.ticket = {
            "ticket_id": ticket_id,
            "customer_id": customer,
            "customer_email": str(_first(merged, "email", "customer_email") or customer),
            "order_id": str(order_id or _first(merged, "order_id", "order") or ""),
            "subject": str(merged.get("subject") or ""),
            "text": str(_first(raw, "text") or _first(inner, "text", "body", "message") or ""),
            "merged_into": merged.get("merged_into"),
        }
        self.store.put_pending(f"ticket_customer:{ticket_id}", {"customer": customer})
        return self.ticket

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
        approved_override: bool = False,
    ) -> Any:
        a = dict(arguments or {})

        async def send(tool: str, args: dict[str, Any], key_suffix: str = "") -> Any:
            return await self.world.call_tool(
                tool,
                args,
                idempotency_key=f"{idempotency_key}{key_suffix}" if idempotency_key else None,
                approved_override=approved_override,
            )

        if name == "payments_get_order":
            return await self._get_order(str(a["order_id"]))
        if name == "payments_find_orders":
            return {"orders": await self._find_orders(str(a.get("email") or ""))}
        if name == "helpdesk_customer_returns":
            customer = self.ticket.get("customer_id") or self._order_customer(str(self.ticket.get("order_id")))
            try:
                return await send(name, {"customer": customer or a.get("email"), "days": a["days"]})
            except RuntimeError as exc:
                if "customer_unknown" in str(exc) or "unknown_customer" in str(exc):
                    return {"count": 0}  # nobody by that name has ever returned anything
                raise
        if name in ("payments_refund", "payments_credit"):
            base: dict[str, Any] = {"order_id": a["order_id"], "reason": str(a.get("reason") or "")[:500]}
            if name == "payments_credit":
                rec = self.store.get_pending(f"ticket_customer:{a.get('ticket_id')}") or {}
                base["customer"] = rec.get("customer") or self._order_customer(a["order_id"])
            out: Any = {"ok": True}
            # The item and the shipping fee are separate lines, so they are separate calls and keys.
            if to_cents(a["amount"]) > 0:
                out = await send(name, {**base, "line_id": a["line_id"], "amount": to_cents(a["amount"])})
            if to_cents(a.get("shipping_refund") or 0) > 0:
                await send(name, {**base, "line_id": SHIP_LINE, "amount": to_cents(a["shipping_refund"])}, ":ship")
            return out
        if name == "payments_replacement":
            try:
                out = await send(name, {"order_id": a["order_id"], "line_id": a["line_id"]})
            except RuntimeError as exc:
                if "out_of_stock" in str(exc).lower():
                    return {"out_of_stock": True}
                raise
            if re.search(r'out[ _]of[ _]stock"?(?!"?\s*:\s*(?:false|null))', json.dumps(out, default=str).lower()):
                return {"out_of_stock": True}
            return out
        if name == "teamchat_get_approval":
            found = await send(name, a)
            return normalize_approval(found) if isinstance(found, dict) else found
        if name == "payments_exchange":
            return await send(name, {"order_id": a["order_id"], "line_id": a["line_id"], "sku": a["sku"]})
        if name == "payments_label":
            return await send(name, {"order_id": a["order_id"], "line_id": a["line_id"], "free": bool(a["free"])})
        if name == "helpdesk_reply":
            return await send(name, {"ticket_id": a["ticket_id"], "text": a["message"]})
        if name == "helpdesk_note":
            return await send(name, {"ticket_id": a["ticket_id"], "text": a["note"]})
        if name == "teamchat_request_approval":
            return await send(
                name,
                {
                    "channel": str(a["channel"]).lstrip("#"),
                    "subject": a["ticket_id"],
                    "amount": to_cents(a["amount"]),
                    "reason": str(a["summary"])[:500],
                },
            )
        return await send(name, a)
