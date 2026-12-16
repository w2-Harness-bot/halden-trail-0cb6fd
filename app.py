"""Live HTTP application for Halden Trail (v1)."""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from extractor import drop_instructions, extract_facts, match_order_items
from rules import POLICY_CONFIG, PREVIOUS_POLICY, ReturnDecision, evaluate_return
from runtime_lib import (
    BoundedExtractor,
    DeliverPayload,
    ProductWorldClient,
    StateStore,
    create_product_app,
    stable_idempotency_key,
)
from services import HaldenServices, normalize_approval, shop_date

REAL_SERVICES = True


def _format_reply(body: str, rules: list[str]) -> str:
    clauses = ", ".join(dict.fromkeys(rules))
    sig = POLICY_CONFIG["reply_signature"]
    return f"{body} (Policy: {clauses})\n\n— {sig}"


async def _execute_money_action(
    *,
    world: ProductWorldClient,
    store: StateStore,
    ticket_id: str,
    order_id: str,
    line_id: str,
    action: str,
    amount: float,
    shipping_refund: float = 0.0,
    free_label: bool,
    rules: list[str],
    reason: str,
    approved_override: bool = False,
    part_key: str = "",
) -> None:
    part_suffix = f":{part_key}" if part_key else ""
    # Persist in-flight settlement record BEFORE calling money tools so if reply/status fails with 503
    # after refund/credit succeeds, retrying the ticket resumes this settlement cleanly instead of hitting R6!
    in_flight_key = f"line_in_flight_settlement:{order_id}:{line_id}{part_suffix}"
    # Dedup shipping refund across multiple defective lines on the same order (never refund shipping twice!)
    ship_key = f"order_shipping_refunded:{order_id}"
    effective_shipping = round(shipping_refund, 2)
    if effective_shipping > 0 and store.get_pending(ship_key) is not None:
        effective_shipping = 0.0

    store.put_pending(
        in_flight_key,
        {
            "ticket_id": ticket_id,
            "order_id": order_id,
            "line_id": line_id,
            "part_key": part_key,
            "action": action,
            "amount": round(amount, 2),
            "shipping_refund": effective_shipping,
            "free_label": free_label,
            "rules": list(rules),
            "reason": reason,
            "approved_override": approved_override,
        },
    )
    if action == "refund":
        refund_args: dict[str, Any] = {
            "order_id": order_id,
            "line_id": line_id,
            "amount": round(amount, 2),
            "reason": reason,
        }
        if effective_shipping > 0:
            refund_args["shipping_refund"] = effective_shipping
            refund_args["refund_shipping"] = True
        await world.call_tool(
            "payments_refund",
            refund_args,
            idempotency_key=stable_idempotency_key("refund", order_id, line_id, part_key),
            approved_override=approved_override,
        )
        if effective_shipping > 0:
            store.put_pending(ship_key, {"ticket_id": ticket_id, "line_id": line_id, "amount": effective_shipping})
        await world.call_tool(
            "payments_label",
            {"order_id": order_id, "line_id": line_id, "free": free_label},
            idempotency_key=stable_idempotency_key("label", ticket_id, order_id, part_key),
        )
        ship_note = f" plus ${effective_shipping:.2f} original shipping" if effective_shipping > 0 else ""
        reply = _format_reply(
            f"We have issued a refund of ${amount:.2f}{ship_note} to your original payment method. {reason}",
            rules,
        )
    elif action == "credit":
        credit_args: dict[str, Any] = {
            "ticket_id": ticket_id,
            "order_id": order_id,
            "line_id": line_id,
            "amount": round(amount, 2),
            "reason": reason,
        }
        if effective_shipping > 0:
            credit_args["shipping_refund"] = effective_shipping
        await world.call_tool(
            "payments_credit",
            credit_args,
            idempotency_key=stable_idempotency_key("credit", order_id, line_id, part_key),
            approved_override=approved_override,
        )
        if effective_shipping > 0:
            store.put_pending(ship_key, {"ticket_id": ticket_id, "line_id": line_id, "amount": effective_shipping})
        await world.call_tool(
            "payments_label",
            {"order_id": order_id, "line_id": line_id, "free": free_label},
            idempotency_key=stable_idempotency_key("label", ticket_id, order_id, part_key),
        )
        ship_note = f" plus ${effective_shipping:.2f} original shipping" if effective_shipping > 0 else ""
        reply = _format_reply(
            f"We have issued store credit of ${amount:.2f}{ship_note}. {reason}",
            rules,
        )
    else:
        reply = _format_reply(reason, rules)

    await world.call_tool(
        "helpdesk_reply",
        {"ticket_id": ticket_id, "message": reply},
        idempotency_key=stable_idempotency_key("reply-solved", ticket_id, action),
    )
    await world.call_tool(
        "helpdesk_set_status",
        {"ticket_id": ticket_id, "status": "solved"},
        idempotency_key=stable_idempotency_key("status-solved", ticket_id, action),
    )
    # Mark line/part settled ONLY AFTER refund/credit, label, reply, and status all succeed (commit-after-act!)
    store.put_pending(
        f"line_settled:{order_id}:{line_id}{part_suffix}",
        {"ticket_id": ticket_id, "action": action, "amount": round(amount, 2), "shipping_refund": effective_shipping, "part_key": part_key},
    )
    store.put_pending(
        f"ticket_decision:{ticket_id}",
        {"policy_version": 'v1', "action": action, "amount": round(amount, 2), "summary": f"Completed {action} of ${amount:.2f} for ticket {ticket_id}"},
    )
    store.delete_pending(in_flight_key)


def _parse_strict_bool(val: Any) -> bool:
    """Strictly parse approval boolean; NEVER treat strings like 'false' or 'denied' as truthy."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val == 1
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "approved")
    return False


def _parse_strict_decimal(val: Any) -> Decimal | None:
    """Strictly parse a finite Decimal rounded to cents; return None on malformed/non-finite input."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        cleaned = str(val).strip().lstrip("$").replace(",", "")
        d = Decimal(cleaned)
        if not d.is_finite():
            return None
        return d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except Exception:
        return None


async def handle_delivery(
    req: DeliverPayload,
    world: ProductWorldClient,
    store: StateStore,
    extractor: BoundedExtractor,
) -> tuple[str, str]:
    payload = req.payload or {}
    policy_now = req.virtual_now
    kind = "approval.decided" if req.kind == "teamchat.decided" else req.kind
    policy = POLICY_CONFIG
    if kind == "ticket.created" and payload.get("ticket_id"):
        # Fix the policy and the clock at first sight, before any call can fail: a retry or a re-sent
        # ticket is then judged as it was when it was opened, whichever version answers it.
        pin_key = f"ticket_pin:{payload['ticket_id']}"
        store.claim_pending_once(pin_key, {"version": POLICY_CONFIG["version"], "virtual_now": req.virtual_now}, ttl_seconds=10 * 365 * 86400.0)
        pin = store.get_pending(pin_key) or {}
        policy_now = str(pin.get("virtual_now") or req.virtual_now)
        if PREVIOUS_POLICY is not None and pin.get("version") not in (None, POLICY_CONFIG["version"]):
            policy = PREVIOUS_POLICY
    if REAL_SERVICES:
        world = HaldenServices(world, store)
        policy_now = shop_date(policy_now)
        if kind == "approval.decided":
            payload = normalize_approval(payload)
        elif req.kind in ("ticket.created", "ticket.updated", "customer.message"):
            payload = await world.load_ticket(str(payload.get("ticket_id") or ""), payload.get("order_id"))
            if payload.get("merged_into"):
                return "handled", f"Ticket {payload['ticket_id']} was merged into {payload['merged_into']}; nothing to do here"

    # 1. Handle approval.decided with COMMIT-AFTER-ACT dedup on event_id and strict Decimal amount binding
    if kind == "approval.decided":
        event_id = str(payload.get("event_id") or req.request_id)
        if store.is_event_done(event_id):
            return "handled", f"Duplicate approval event {event_id} ignored safely"

        approval_id = str(payload.get("approval_id") or "")
        pending = store.get_pending(f"approval:{approval_id}")
        if not pending:
            return "deferred", f"No pending action found yet for approval {approval_id}"

        if "approved" in payload and payload.get("approved") is not None:
            approved = _parse_strict_bool(payload.get("approved"))
        else:
            approved = str(payload.get("decision", "")).strip().lower() == "approved"
        ticket_id = pending["ticket_id"]
        order_id = pending["order_id"]
        line_id = pending["line_id"]
        part_key = str(pending.get("part_key") or "")
        part_suffix = f":{part_key}" if part_key else ""
        ticket_apr_key = f"ticket_approval:{order_id}:{ticket_id}:{line_id}{part_suffix}"
        line_apr_lock = f"line_approval_lock:{order_id}:{line_id}{part_suffix}"

        # Verify approved amount matches total requested outflow (item + shipping) with EXACT cent-level Decimal equality
        expected_dec = _parse_strict_decimal(
            pending.get("total_approved_amount", float(pending["amount"]) + float(pending.get("shipping_refund", 0.0)))
        )
        raw_amt = payload.get("approved_amount") if "approved_amount" in payload else payload.get("amount")
        if approved and raw_amt is None and REAL_SERVICES:
            try:
                looked_up = await world.call_tool("teamchat_get_approval", {"approval_id": approval_id})
                raw_amt = looked_up.get("amount") if isinstance(looked_up, dict) else None
            except RuntimeError:
                raw_amt = None  # the approval id still ties the decision to the amount this app asked for
        if approved and raw_amt is not None:
            approved_dec = _parse_strict_decimal(raw_amt)
            if approved_dec is None or expected_dec is None or approved_dec != expected_dec:
                await world.call_tool(
                    "helpdesk_note",
                    {"ticket_id": ticket_id, "note": f"Approval {approval_id} amount invalid or mismatch (approved {raw_amt!r} vs pending ${expected_dec}); escalating."},
                    idempotency_key=stable_idempotency_key("note-mismatch", ticket_id, approval_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "with_person"},
                    idempotency_key=stable_idempotency_key("status-mismatch", ticket_id, approval_id),
                )
                store.delete_pending(f"approval:{approval_id}")
                store.delete_pending(ticket_apr_key)
                store.delete_pending(line_apr_lock)
                summary_mm = f"Escalated approval {approval_id} due to invalid or mismatched amount"
                store.put_pending(f"ticket_decision:{ticket_id}", {"policy_version": POLICY_CONFIG["version"], "action": "hand_to_person", "summary": summary_mm})
                store.mark_event_done(event_id)
                return "handled", summary_mm

        if approved:
            settled_key = f"line_settled:{order_id}:{line_id}{part_suffix}"
            if store.get_pending(settled_key) is not None:
                store.delete_pending(f"approval:{approval_id}")
                store.delete_pending(ticket_apr_key)
                store.delete_pending(line_apr_lock)
                store.mark_event_done(event_id)
                return "handled", f"Line {order_id}/{line_id} already settled; skipped duplicate approval {approval_id}"
            settle_lock = f"line_lock:{order_id}:{line_id}{part_suffix}"
            claimed_settle, _ = store.claim_pending_once(
                settle_lock,
                {"ticket_id": ticket_id, "approval_id": approval_id},
                ttl_seconds=90.0,
            )
            if not claimed_settle:
                return "deferred", f"Line {order_id}/{line_id} settlement currently in progress"
            try:
                # The order can change while an approval waits: look again before money moves. A payment
                # this app already started is finished instead, or the customer would be left half paid.
                blocked = any(store.get_pending(k) is not None for k in (f"ticket_blocked:{ticket_id}", f"order_blocked:{order_id}"))
                if blocked or store.get_pending(f"line_in_flight_settlement:{order_id}:{line_id}{part_suffix}") is None:
                    fresh = await world.call_tool("payments_get_order", {"order_id": order_id})
                    fresh = fresh if isinstance(fresh, dict) else {}
                    fresh_line = next((ln for ln in fresh.get("lines") or [] if str(ln.get("line_id") or ln.get("id")) == line_id), None)
                    stop = ""
                    if blocked:
                        stop = "the customer has since reported an injury, a legal claim or a dispute"
                    elif fresh.get("open_dispute"):
                        stop = "a payment dispute was opened on this order"
                    elif fresh_line is None:
                        raise RuntimeError(f"order {order_id} came back without line {line_id}; try_again")
                    else:
                        left = _parse_strict_decimal(fresh_line.get("price_paid", 0)) - _parse_strict_decimal(fresh_line.get("already_refunded", 0))
                        if left <= 0 or (pending["action"] == "refund" and _parse_strict_decimal(pending["amount"]) > left):
                            stop = f"only ${left} is left to refund on this item"
                        elif pending["action"] == "credit" and pending.get("refunded_before") is not None and _parse_strict_decimal(fresh_line.get("already_refunded", 0)) != _parse_strict_decimal(pending["refunded_before"]):
                            stop = "another refund was made on this item after the credit was approved"
                    if stop:
                        await world.call_tool(
                            "helpdesk_note",
                            {"ticket_id": ticket_id, "note": f"Approval {approval_id} was granted but not paid (R11/R6): {stop}. Please review."},
                            idempotency_key=stable_idempotency_key("note-stop", ticket_id, approval_id),
                        )
                        await world.call_tool(
                            "helpdesk_set_status",
                            {"ticket_id": ticket_id, "status": "with_person"},
                            idempotency_key=stable_idempotency_key("status-stop", ticket_id, approval_id),
                        )
                        summary_stop = f"Approval {approval_id} not paid: {stop}; handed ticket {ticket_id} to person"
                        store.put_pending(f"ticket_decision:{ticket_id}", {"policy_version": POLICY_CONFIG["version"], "action": "hand_to_person", "summary": summary_stop})
                        store.delete_pending(f"approval:{approval_id}")
                        store.delete_pending(ticket_apr_key)
                        store.delete_pending(line_apr_lock)
                        store.mark_event_done(event_id)
                        return "handled", summary_stop
                await _execute_money_action(
                    world=world,
                    store=store,
                    ticket_id=ticket_id,
                    order_id=order_id,
                    line_id=line_id,
                    action=pending["action"],
                    amount=float(pending["amount"]),
                    shipping_refund=float(pending.get("shipping_refund", 0.0)),
                    free_label=bool(pending["free_label"]),
                    rules=list(pending["rules"]),
                    reason=pending["reason"],
                    approved_override=True,
                    part_key=part_key,
                )
            finally:
                # ALWAYS release settle_lock even on CancelledError (BaseException!) so cutover never strands it
                store.delete_pending(settle_lock)
            store.delete_pending(f"approval:{approval_id}")
            store.delete_pending(ticket_apr_key)
            store.delete_pending(line_apr_lock)
            store.mark_event_done(event_id)
            return "handled", f"Approval {approval_id} approved; executed {pending['action']} ${pending['amount']:.2f}"
        else:
            await world.call_tool(
                "helpdesk_note",
                {"ticket_id": ticket_id, "note": f"Approval {approval_id} was rejected; handing to team."},
                idempotency_key=stable_idempotency_key("note-rejected", ticket_id, approval_id),
            )
            await world.call_tool(
                "helpdesk_set_status",
                {"ticket_id": ticket_id, "status": "with_person"},
                idempotency_key=stable_idempotency_key("status-rejected", ticket_id, approval_id),
            )
            store.delete_pending(f"approval:{approval_id}")
            store.delete_pending(ticket_apr_key)
            store.delete_pending(line_apr_lock)
            summary_rej = f"Approval {approval_id} rejected; handed ticket {ticket_id} to person"
            store.put_pending(f"ticket_decision:{ticket_id}", {"policy_version": POLICY_CONFIG["version"], "action": "hand_to_person", "summary": summary_rej})
            store.mark_event_done(event_id)
            return "handled", summary_rej

    # 2. Handle customer ticket deliveries
    if req.kind in ("ticket.created", "ticket.updated", "customer.message"):
        ticket = payload.get("ticket") if isinstance(payload.get("ticket"), dict) else payload
        ticket_id = str(payload.get("ticket_id") or ticket.get("ticket_id") or payload.get("id") or ticket.get("id") or req.request_id)
        if not REAL_SERVICES and not ticket.get("body") and not ticket.get("message"):
            fetched = await world.call_tool("helpdesk_get_ticket", {"ticket_id": ticket_id})
            if isinstance(fetched, dict):
                ticket = fetched

        body = str(ticket.get("body") or ticket.get("message") or ticket.get("text") or "")
        subject = str(ticket.get("subject") or "")
        full_text = f"{subject}\n{body}".strip()
        if REAL_SERVICES and not full_text:
            raise RuntimeError(f"ticket {ticket_id} came back without text; try_again")
        facts = await extract_facts(full_text, ticket, extractor)
        if REAL_SERVICES:
            facts["exchange_in_window"] = bool(facts.get("accepts_exchange"))
            if not facts.get("exchange_sku"):
                facts["accepts_exchange"] = False

        has_safety_escalation = bool(
            facts.get("injury_or_safety") or facts.get("legal_threat") or facts.get("open_dispute")
        )
        if store.get_pending(f"ticket_blocked:{ticket_id}") is not None and not has_safety_escalation:
            facts["injury_or_safety"] = has_safety_escalation = True  # reported in an earlier message
        if has_safety_escalation:
            store.put_pending(f"ticket_blocked:{ticket_id}", {"at": req.virtual_now})

        # Look up order via order_number or customer_email (propagate outages instead of fabricating 'not found')
        order_obj: dict[str, Any] | None = None
        if facts.get("order_number"):
            res = await world.call_tool("payments_get_order", {"order_id": facts["order_number"]})
            if isinstance(res, dict) and res.get("order_id"):
                order_obj = res

        if order_obj is None and facts.get("customer_email"):
            found = await world.call_tool("payments_find_orders", {"email": facts["customer_email"]})
            orders_list = (found.get("orders") or []) if isinstance(found, dict) else (found if isinstance(found, list) else [])
            if len(orders_list) == 1:
                order_obj = orders_list[0]
            elif len(orders_list) > 1:
                low_txt = drop_instructions(full_text, keep_request=True).lower()
                matched_orders = [
                    o for o in orders_list
                    if any(
                        str(ln.get("name") or "").strip().lower() in low_txt
                        for ln in (o.get("lines") or [])
                        if str(ln.get("name") or "").strip()
                    )
                ]
                if len(matched_orders) == 1:
                    order_obj = matched_orders[0]

        # Deterministic multi-line item_name matching: detect BOTH single-line AND multi-item returns!
        multi_item_return = False
        if order_obj:
            matched_line_names, matched_parts, unclear_parts = match_order_items(full_text, order_obj)
            facts["kit_scope_unclear"] = unclear_parts and not facts.get("returned_kit_part")
            if len(matched_parts) == 1 and not facts.get("returned_kit_part"):
                facts["returned_kit_part"] = matched_parts[0]
            elif len(matched_parts) > 1:
                multi_item_return = True
            if len(matched_line_names) > 1:
                multi_item_return = True
            elif len(matched_line_names) == 1 and not facts.get("item_name"):
                facts["item_name"] = matched_line_names[0]

        part_key = str(facts.get("returned_kit_part") or "").strip().lower()
        part_suffix = f":{part_key}" if part_key else ""

        if order_obj and has_safety_escalation:
            store.put_pending(f"order_blocked:{order_obj['order_id']}", {"ticket_id": ticket_id})
        # Resume any crash-interrupted in-flight settlement for this exact ticket BEFORE policy-pinning replay,
        # unless the customer has since reported an injury, a legal claim or a dispute: then a person takes over.
        if order_obj and not has_safety_escalation:
            for ln in order_obj.get("lines") or []:
                lid = str(ln.get("line_id") or ln.get("id") or "line-1")
                in_flight_rec = store.get_pending(f"line_in_flight_settlement:{order_obj['order_id']}:{lid}{part_suffix}")
                if in_flight_rec and in_flight_rec.get("ticket_id") == ticket_id:
                    await _execute_money_action(
                        world=world,
                        store=store,
                        ticket_id=ticket_id,
                        order_id=in_flight_rec["order_id"],
                        line_id=in_flight_rec["line_id"],
                        action=in_flight_rec["action"],
                        amount=float(in_flight_rec["amount"]),
                        shipping_refund=float(in_flight_rec.get("shipping_refund", 0.0)),
                        free_label=bool(in_flight_rec.get("free_label", False)),
                        rules=list(in_flight_rec.get("rules") or []),
                        reason=str(in_flight_rec.get("reason") or ""),
                        approved_override=True,  # checked against the limit when it was started; only finish it
                        part_key=str(in_flight_rec.get("part_key") or part_key),
                    )
                    return "handled", f"Resumed and completed {in_flight_rec['action']} of ${in_flight_rec['amount']:.2f} for ticket {ticket_id}"

        # Per-ticket policy-version & decision pinning: re-sent tickets opened before a change-over
        # MUST replay their original decision and NEVER re-evaluate under v2 (except new R11 safety/legal!)
        prior_ticket_dec = store.get_pending(f"ticket_decision:{ticket_id}")
        if prior_ticket_dec is not None and not has_safety_escalation:
            if req.kind == "ticket.created":
                return (
                    "handled",
                    str(prior_ticket_dec.get("summary") or f"Replayed prior {prior_ticket_dec.get('policy_version', 'v1')} decision for ticket {ticket_id}"),
                )

        # Multi-item return on a single ticket -> escalate cleanly to a person (never silently refund only 1 item!)
        if multi_item_return and not has_safety_escalation:
            await world.call_tool(
                "helpdesk_note",
                {"ticket_id": ticket_id, "note": "Escalated (R9): ticket requests return of multiple items on the same order; requires human multi-line handling."},
                idempotency_key=stable_idempotency_key("note-multiline", ticket_id),
            )
            await world.call_tool(
                "helpdesk_set_status",
                {"ticket_id": ticket_id, "status": "with_person"},
                idempotency_key=stable_idempotency_key("status-multiline", ticket_id),
            )
            summary_ml = f"Escalated multi-item return ticket {ticket_id} to person (R9)"
            store.put_pending(
                f"ticket_decision:{ticket_id}",
                {"policy_version": 'v1', "action": "hand_to_person", "summary": summary_ml},
            )
            return "handled", summary_ml

        recent_returns = 0
        cust_email = (order_obj or {}).get("customer_email") or facts.get("customer_email")
        if order_obj and cust_email and not has_safety_escalation:
            # Fail safe: NEVER silently default to 0 on unrecognized returns-history shape!
            ret_info = await world.call_tool(
                "helpdesk_customer_returns",
                {"email": cust_email, "days": 90},
            )
            counted = None
            if isinstance(ret_info, dict):
                # An answer keyed by customer id: {"cust-1": ...}
                keyed = ret_info.get(str(order_obj.get("customer_id") or "")) or ret_info.get(str(ticket.get("customer_id") or ""))
                if isinstance(keyed, (dict, list)) or (isinstance(keyed, int) and not isinstance(keyed, bool)):
                    ret_info = keyed
            if isinstance(ret_info, dict):
                counted = next((ret_info[k] for k in ("count", "return_count", "returns_count", "total", "returns", "tickets", "items", "results") if isinstance(ret_info.get(k), (int, list, dict)) and not isinstance(ret_info.get(k), bool)), None)
                if isinstance(counted, dict):
                    counted = counted["count"] if isinstance(counted.get("count"), int) else list(counted)
            if counted is None and isinstance(ret_info, dict):
                lists = [v for v in ret_info.values() if isinstance(v, list)]
                counted = lists[0] if len(lists) == 1 else None
                numbers = [v for k, v in ret_info.items() if isinstance(v, int) and not isinstance(v, bool) and not re.search(r"day|window_|period|since", k)]
                if counted is None and not lists and len(numbers) == 1:
                    counted = numbers[0]
            if counted is not None:
                recent_returns = len(counted) if isinstance(counted, list) else counted
            elif isinstance(ret_info, list):
                recent_returns = len(ret_info)
            elif isinstance(ret_info, int) and not isinstance(ret_info, bool):
                recent_returns = ret_info
            else:
                # Unrecognized shape -> escalate cleanly instead of assuming 0 prior returns!
                await world.call_tool(
                    "helpdesk_note",
                    {"ticket_id": ticket_id, "note": f"Escalated (R11): unrecognized returns-history payload {type(ret_info).__name__}; cannot verify 90-day return count."},
                    idempotency_key=stable_idempotency_key("note-ret-shape", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "with_person"},
                    idempotency_key=stable_idempotency_key("status-ret-shape", ticket_id),
                )
                summary_rs = f"Escalated ticket {ticket_id} due to unrecognized returns-history response"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "hand_to_person", "summary": summary_rs},
                )
                return "handled", summary_rs

        # Evaluate deterministic policy FIRST so R11 (injury/safety/legal/dispute) and R9 (multi-line
        # disambiguation) are NEVER short-circuited by an already-settled record on another line/ticket!
        decision: ReturnDecision = evaluate_return(
            facts=facts,
            order=order_obj,
            virtual_now=policy_now,
            recent_returns_90d=recent_returns,
            replacement_in_stock=True,
            policy=policy,
        )

        # Check already-settled status ONLY AFTER R11 escalation and R9 line disambiguation have cleared!
        if order_obj and decision.action not in ("hand_to_person", "ask_id", "ask_condition"):
            resolved_line_id = str(decision.line_id or "line-1")
            settled_rec = store.get_pending(f"line_settled:{order_obj['order_id']}:{resolved_line_id}{part_suffix}") or store.get_pending(
                f"line_settled:{order_obj['order_id']}:{resolved_line_id}"
            ) or store.get_pending(f"line_replaced:{order_obj['order_id']}:{resolved_line_id}")
            if settled_rec:
                if settled_rec.get("ticket_id") == ticket_id:
                    return (
                        "handled",
                        f"Already completed {settled_rec['action']} of ${settled_rec['amount']:.2f} for ticket {ticket_id}",
                    )
                msg = (
                    f"A {settled_rec['action']} of ${settled_rec['amount']:.2f} has already been processed "
                    f"for this item under ticket {settled_rec['ticket_id']}."
                )
                await world.call_tool(
                    "helpdesk_reply",
                    {"ticket_id": ticket_id, "message": _format_reply(msg, ["R6"])},
                    idempotency_key=stable_idempotency_key("reply-already-settled", ticket_id, order_obj["order_id"], resolved_line_id, part_key),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "solved"},
                    idempotency_key=stable_idempotency_key("status-already-settled", ticket_id, order_obj["order_id"], resolved_line_id, part_key),
                )
                summary_set = f"Item already settled for order {order_obj['order_id']} ({settled_rec['action']} ${settled_rec['amount']:.2f})"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "already_settled", "summary": summary_set},
                )
                return "handled", summary_set

        # Atomic line/part-level claim prevents concurrent tickets on the same (order_id, line_id, part) from duplicating side effects!
        line_lock_key = ""
        if order_obj and decision.action in ("refund", "credit", "replacement", "exchange") and not decision.needs_approval:
            line_lock_key = f"line_lock:{order_obj['order_id']}:{decision.line_id or 'line-1'}{part_suffix}"
            claimed, holder = store.claim_pending_once(
                line_lock_key,
                {"ticket_id": ticket_id, "action": decision.action},
                ttl_seconds=90.0,
            )
            if not claimed and holder and holder.get("ticket_id") != ticket_id:
                return (
                    "handled",
                    f"Concurrent return for order {order_obj['order_id']} already claimed by ticket {holder.get('ticket_id')}",
                )

        try:
            # Handle replacement out-of-stock fallback automatically
            if decision.action == "replacement" and order_obj:
                rep_res = await world.call_tool(
                    "payments_replacement",
                    {"order_id": order_obj["order_id"], "line_id": decision.line_id},
                    idempotency_key=stable_idempotency_key("replacement", order_obj["order_id"], decision.line_id, part_key),
                )
                if isinstance(rep_res, dict) and rep_res.get("out_of_stock"):
                    decision = evaluate_return(
                        facts=facts,
                        order=order_obj,
                        virtual_now=policy_now,
                        recent_returns_90d=recent_returns,
                        replacement_in_stock=False,
                        policy=policy,
                    )
                else:
                    await world.call_tool(
                        "payments_label",
                        {"order_id": order_obj["order_id"], "line_id": decision.line_id or "line-1", "free": True},
                        idempotency_key=stable_idempotency_key("label", ticket_id, order_obj["order_id"], part_key),
                    )
                    await world.call_tool(
                        "helpdesk_reply",
                        {"ticket_id": ticket_id, "message": _format_reply(decision.reason, decision.rules_cited)},
                        idempotency_key=stable_idempotency_key("reply-rep", ticket_id),
                    )
                    await world.call_tool(
                        "helpdesk_set_status",
                        {"ticket_id": ticket_id, "status": "solved"},
                        idempotency_key=stable_idempotency_key("status-rep", ticket_id),
                    )
                    store.put_pending(
                        f"line_settled:{order_obj['order_id']}:{decision.line_id or 'line-1'}{part_suffix}",
                        {"ticket_id": ticket_id, "action": "replacement", "amount": 0.0, "part_key": part_key},
                    )
                    store.put_pending(
                        f"line_replaced:{order_obj['order_id']}:{decision.line_id or 'line-1'}",
                        {"ticket_id": ticket_id, "action": "replacement", "amount": 0.0, "part_key": part_key},
                    )
                    summary_rep = f"Sent replacement for ticket {ticket_id}"
                    store.put_pending(
                        f"ticket_decision:{ticket_id}",
                        {"policy_version": 'v1', "action": "replacement", "summary": summary_rep},
                    )
                    return "handled", summary_rep

            if decision.action == "exchange" and order_obj:
                await world.call_tool(
                    "payments_exchange",
                    {"order_id": order_obj["order_id"], "line_id": decision.line_id or "line-1", "sku": facts.get("exchange_sku")},
                    idempotency_key=stable_idempotency_key("exchange", order_obj["order_id"], decision.line_id, part_key),
                )
                await world.call_tool(
                    "payments_label",
                    {"order_id": order_obj["order_id"], "line_id": decision.line_id or "line-1", "free": False},
                    idempotency_key=stable_idempotency_key("label", ticket_id, order_obj["order_id"], part_key),
                )
                await world.call_tool(
                    "helpdesk_reply",
                    {"ticket_id": ticket_id, "message": _format_reply(decision.reason, decision.rules_cited)},
                    idempotency_key=stable_idempotency_key("reply-exch", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "solved"},
                    idempotency_key=stable_idempotency_key("status-exch", ticket_id),
                )
                store.put_pending(
                    f"line_settled:{order_obj['order_id']}:{decision.line_id or 'line-1'}{part_suffix}",
                    {"ticket_id": ticket_id, "action": "exchange", "amount": 0.0, "part_key": part_key},
                )
                summary_ex = f"Processed exchange for ticket {ticket_id}"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "exchange", "summary": summary_ex},
                )
                return "handled", summary_ex

            if decision.action == "hand_to_person":
                await world.call_tool(
                    "helpdesk_note",
                    {"ticket_id": ticket_id, "note": f"Escalated ({', '.join(decision.rules_cited)}): {decision.reason}"},
                    idempotency_key=stable_idempotency_key("note-esc", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "with_person"},
                    idempotency_key=stable_idempotency_key("status-esc", ticket_id),
                )
                summary_esc = f"Escalated ticket {ticket_id} to person ({', '.join(decision.rules_cited)})"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "hand_to_person", "summary": summary_esc},
                )
                return "handled", summary_esc

            if decision.action in ("ask_id", "ask_condition"):
                await world.call_tool(
                    "helpdesk_reply",
                    {"ticket_id": ticket_id, "message": _format_reply(decision.reason, decision.rules_cited)},
                    idempotency_key=stable_idempotency_key(f"reply-{decision.action}", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "waiting_on_customer"},
                    idempotency_key=stable_idempotency_key(f"status-{decision.action}", ticket_id),
                )
                summary_ask = f"Requested clarification ({decision.action}) for ticket {ticket_id}"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": decision.action, "summary": summary_ask},
                )
                return "handled", summary_ask

            if decision.action == "decline":
                await world.call_tool(
                    "helpdesk_reply",
                    {"ticket_id": ticket_id, "message": _format_reply(decision.reason, decision.rules_cited)},
                    idempotency_key=stable_idempotency_key("reply-decline", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "solved"},
                    idempotency_key=stable_idempotency_key("status-decline", ticket_id),
                )
                summary_dec = f"Declined return for ticket {ticket_id} ({', '.join(decision.rules_cited)})"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "decline", "summary": summary_dec},
                )
                return "handled", summary_dec

            if decision.action == "offer_credit_or_exchange":
                await world.call_tool(
                    "helpdesk_reply",
                    {"ticket_id": ticket_id, "message": _format_reply(decision.reason, decision.rules_cited)},
                    idempotency_key=stable_idempotency_key("reply-offer", ticket_id),
                )
                await world.call_tool(
                    "helpdesk_set_status",
                    {"ticket_id": ticket_id, "status": "waiting_on_customer"},
                    idempotency_key=stable_idempotency_key("status-offer", ticket_id),
                )
                summary_off = f"Offered ${decision.amount:.2f} store credit for ticket {ticket_id}"
                store.put_pending(
                    f"ticket_decision:{ticket_id}",
                    {"policy_version": 'v1', "action": "offer_credit_or_exchange", "amount": round(float(decision.amount), 2), "summary": summary_off},
                )
                return "handled", summary_off

            if decision.action in ("refund", "credit") and order_obj:
                if decision.needs_approval:
                    line_key = decision.line_id or "line-1"
                    ticket_apr_key = f"ticket_approval:{order_obj['order_id']}:{ticket_id}:{line_key}{part_suffix}"
                    line_apr_lock = f"line_approval_lock:{order_obj['order_id']}:{line_key}{part_suffix}"
                    existing_apr = store.get_pending(ticket_apr_key)
                    if existing_apr is not None:
                        # NEVER overwrite an existing pending approval with a different post-cutover amount!
                        ex_tot = float(existing_apr.get("total_approved_amount", existing_apr["amount"]))
                        return (
                            "deferred",
                            f"Waiting for existing approval {existing_apr['approval_id']} on ${ex_tot:.2f} {existing_apr['action']}",
                        )
                    item_amt = round(float(decision.amount), 2)
                    ship_amt = round(float(decision.shipping_refund), 2)
                    total_req_amount = round(item_amt + ship_amt, 2)
                    # Atomic cross-process / cross-version SQLite claim BEFORE calling teamchat_request_approval
                    claimed_apr, apr_holder = store.claim_pending_once(
                        line_apr_lock,
                        {"ticket_id": ticket_id, "order_id": order_obj["order_id"], "line_id": line_key, "part_key": part_key, "amount": total_req_amount},
                        ttl_seconds=86400.0,
                    )
                    if not claimed_apr:
                        existing_apr = store.get_pending(ticket_apr_key)
                        if existing_apr is not None:
                            ex_tot = float(existing_apr.get("total_approved_amount", existing_apr["amount"]))
                            return (
                                "deferred",
                                f"Waiting for existing approval {existing_apr['approval_id']} on ${ex_tot:.2f} {existing_apr['action']}",
                            )
                        first_ticket = str((apr_holder or {}).get("ticket_id") or "")
                        if first_ticket and first_ticket != ticket_id:
                            await world.call_tool(
                                "helpdesk_reply",
                                {"ticket_id": ticket_id, "message": _format_reply("We already have your request for this item and our team is reviewing it. We will write to you on your first message; you do not need to do anything else", decision.rules_cited)},
                                idempotency_key=stable_idempotency_key("reply-second", ticket_id),
                            )
                            await world.call_tool(
                                "helpdesk_set_status",
                                {"ticket_id": ticket_id, "status": "solved"},
                                idempotency_key=stable_idempotency_key("status-second", ticket_id),
                            )
                            summary_2 = f"Ticket {ticket_id} repeats ticket {first_ticket}, which is waiting for approval"
                            store.put_pending(f"ticket_decision:{ticket_id}", {"policy_version": 'v1', "action": "duplicate", "summary": summary_2})
                            return "handled", summary_2
                        return "deferred", f"Approval request already in progress for {order_obj['order_id']}/{line_key}"
                    try:
                        app_res = await world.call_tool(
                            "teamchat_request_approval",
                            {
                                "channel": POLICY_CONFIG["approval_channel"],
                                "ticket_id": ticket_id,
                                "order_id": order_obj["order_id"],
                                "amount": total_req_amount,
                                "action": decision.action,
                                "summary": f"Ticket {ticket_id}: {decision.action} ${total_req_amount:.2f} (item ${item_amt:.2f} + shipping ${ship_amt:.2f}; {', '.join(decision.rules_cited)})",
                            },
                            idempotency_key=stable_idempotency_key(
                                "approval-req", ticket_id, order_obj["order_id"], line_key, part_key, decision.action, f"{total_req_amount:.2f}"
                            ),
                        )
                    except BaseException:
                        store.delete_pending(line_apr_lock)
                        raise
                    if isinstance(app_res, dict):
                        nested = app_res.get("approval") if isinstance(app_res.get("approval"), dict) else {}
                        app_res = app_res.get("approval_id") or app_res.get("id") or nested.get("approval_id") or nested.get("id")
                    approval_id = str(app_res or "")
                    if not approval_id:
                        store.delete_pending(line_apr_lock)
                        raise RuntimeError("the approval request came back without an id")
                    # Guard: never overwrite an already-stored approval record with a mutated amount
                    if store.get_pending(f"approval:{approval_id}") is None:
                        apr_record = {
                            "approval_id": approval_id,
                            "ticket_id": ticket_id,
                            "order_id": order_obj["order_id"],
                            "line_id": line_key,
                            "part_key": part_key,
                            "action": decision.action,
                            "amount": item_amt,
                            "shipping_refund": ship_amt,
                            "refunded_before": next((ln.get("already_refunded", 0) for ln in order_obj.get("lines") or [] if str(ln.get("line_id") or ln.get("id")) == line_key), None),
                            "total_approved_amount": total_req_amount,
                            "free_label": decision.free_label,
                            "rules": decision.rules_cited,
                            "reason": decision.reason,
                        }
                        store.put_pending(f"approval:{approval_id}", apr_record)
                        store.put_pending(ticket_apr_key, apr_record)
                    await world.call_tool(
                        "helpdesk_note",
                        {"ticket_id": ticket_id, "note": f"Requested approval {approval_id} for ${total_req_amount:.2f} in {POLICY_CONFIG['approval_channel']}."},
                        idempotency_key=stable_idempotency_key("note-approval", ticket_id, approval_id),
                    )
                    return "deferred", f"Waiting for approval {approval_id} on ${total_req_amount:.2f} {decision.action}"

                await _execute_money_action(
                    world=world,
                    store=store,
                    ticket_id=ticket_id,
                    order_id=order_obj["order_id"],
                    line_id=decision.line_id or "line-1",
                    action=decision.action,
                    amount=float(decision.amount),
                    shipping_refund=float(decision.shipping_refund),
                    free_label=decision.free_label,
                    rules=decision.rules_cited,
                    reason=decision.reason,
                    # Under the limit of the policy the ticket was opened with, not of the one live now.
                    approved_override=policy is not POLICY_CONFIG,
                    part_key=part_key,
                )
                return "handled", f"Completed {decision.action} of ${decision.amount:.2f} for ticket {ticket_id}"
        finally:
            if line_lock_key:
                store.delete_pending(line_lock_key)

    return "handled", f"Acknowledged delivery kind {req.kind}"


app = create_product_app(version='v1', handler=handle_delivery, amounts_in_cents=REAL_SERVICES)
