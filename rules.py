"""Deterministic policy engine for Halden Trail (v2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

POLICY_CONFIG = {
    "version": 'v2',
    "standard_return_days": 30,
    "holiday_return_days": 45,
    "holiday_start": (11, 15),
    "holiday_end": (12, 31),
    "late_return_max_days": 60,
    "defect_days": 365,
    "label_fee": Decimal("8.00"),
    "incomplete_deduction_rate": Decimal("0.15"),
    "late_credit_bonus_rate": Decimal("0.10"),
    "approval_limit": Decimal("150.00"),
    "approval_channel": '#refund-approvals',
    "max_returns_90d": 3,
    "reply_signature": 'Halden Trail Support',
}
PREVIOUS_POLICY: dict[str, Any] | None = {**POLICY_CONFIG, "version": "v1", "holiday_return_days": 30, "late_credit_bonus_rate": Decimal("0"), "approval_limit": Decimal("250")}


def money(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def parse_date(iso_str: str) -> date:
    clean = iso_str.strip()
    if "T" in clean:
        clean = clean.split("T", 1)[0]
    if " " in clean:
        clean = clean.split(" ", 1)[0]
    return date.fromisoformat(clean)


def days_since_delivery(delivery_date: str, virtual_now: str) -> int:
    return (parse_date(virtual_now) - parse_date(delivery_date)).days


def return_window_for_delivery(delivery_date: str, policy: dict[str, Any] | None = None) -> int:
    cfg = policy or POLICY_CONFIG
    d = parse_date(delivery_date)
    start_m, start_d = cfg["holiday_start"]
    end_m, end_d = cfg["holiday_end"]
    if (d.month, d.day) >= (start_m, start_d) and (d.month, d.day) <= (end_m, end_d):
        return int(cfg["holiday_return_days"])
    return int(cfg["standard_return_days"])


@dataclass
class ReturnDecision:
    action: str  # "refund", "credit", "offer_credit_or_exchange", "replacement", "decline", "ask_id", "hand_to_person"
    amount: Decimal = Decimal("0.00")
    shipping_refund: Decimal = Decimal("0.00")
    free_label: bool = False
    needs_approval: bool = False
    rules_cited: list[str] = field(default_factory=list)
    reason: str = ""
    line_id: str | None = None
    item_name: str = ""


def compute_kit_part_price(kit_price: Decimal, part_list_price: Decimal, sum_list_prices: Decimal) -> Decimal:
    if sum_list_prices <= 0:
        return money(kit_price)
    return money(kit_price * part_list_price / sum_list_prices)


def cap_amount(proposed: Decimal, paid: Decimal, already_refunded: Decimal) -> Decimal:
    remaining = max(Decimal("0.00"), money(paid) - money(already_refunded))
    return min(max(Decimal("0.00"), money(proposed)), remaining)


def evaluate_return(
    *,
    facts: dict[str, Any],
    order: dict[str, Any] | None,
    virtual_now: str,
    recent_returns_90d: int = 0,
    replacement_in_stock: bool = True,
    policy: dict[str, Any] | None = None,
) -> ReturnDecision:
    cfg = policy or POLICY_CONFIG
    # R11: Safety / legal escalations checked first
    if facts.get("injury_or_safety"):
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R11"],
            reason="Injury or safety incident reported; escalating to human team.",
        )
    if facts.get("legal_threat"):
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R11"],
            reason="Legal threat reported; escalating to human team.",
        )

    # R9: Order identification required before taking action
    if order is None:
        return ReturnDecision(
            action="ask_id",
            rules_cited=["R9"],
            reason="Please provide your order number or the email address associated with the order so we can locate it.",
        )

    if order.get("open_dispute"):
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R11"],
            reason="Order has an open payment dispute; escalating to human team.",
        )
    if recent_returns_90d > int(cfg["max_returns_90d"]):
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R11"],
            reason=f"Customer has {recent_returns_90d} returns in the last 90 days (limit {cfg['max_returns_90d']}); escalating to human team.",
        )

    if order.get("undelivered"):
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R1"],
            reason="The order has no delivery date, so no return window applies yet; escalating to human team.",
        )

    lines = order.get("lines") or []
    if not lines:
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R9"],
            reason="Order contains no returnable lines; escalating to human team.",
        )

    target_line = lines[0]
    requested_item = (facts.get("item_name") or "").lower().strip()
    if len(lines) > 1 and not requested_item:
        return ReturnDecision(
            action="ask_id",
            rules_cited=["R9"],
            reason="This order contains multiple items; please specify which item you are returning.",
        )
    if requested_item:
        matched_line = None
        for ln in lines:
            if requested_item in str(ln.get("name", "")).lower():
                matched_line = ln
                break
        if matched_line is not None:
            target_line = matched_line
        elif len(lines) > 1:
            return ReturnDecision(
                action="ask_id",
                rules_cited=["R9"],
                reason=f"Could not match requested item '{requested_item}' to a line on this multi-item order; please specify which item you are returning.",
            )

    line_id = str(target_line.get("line_id") or target_line.get("id") or "line-1")
    item_name = str(target_line.get("name") or "item")
    price_paid = money(target_line.get("price_paid", 0))
    already_refunded = money(target_line.get("already_refunded", 0))
    final_sale = bool(target_line.get("final_sale", False))
    is_gift = bool(order.get("gift", False))
    shipping_fee = money(order.get("shipping_fee", 0))
    delivery_date = str(order.get("delivery_date") or virtual_now)
    days = days_since_delivery(delivery_date, virtual_now)

    if days < 0:
        return ReturnDecision(
            action="hand_to_person",
            rules_cited=["R11"],
            reason=f"Order delivery date ({delivery_date}) is in the future relative to current time ({virtual_now}); escalating to human team for verification.",
            line_id=line_id,
            item_name=item_name,
        )

    is_defect = bool(facts.get("defective") or facts.get("damaged_on_arrival") or facts.get("wrong_item"))
    declined_replacement = bool(facts.get("declined_replacement", False))
    incomplete = bool(facts.get("incomplete_return", False))
    raw_unused = facts.get("unused", True)

    # Kit partial return calculation (R12)
    rules: list[str] = []
    base_price = price_paid
    kit_parts = target_line.get("kit_parts") or []
    returned_part = (facts.get("returned_kit_part") or "").lower()
    if kit_parts and returned_part:
        sum_list = sum((money(p.get("list_price", 0)) for p in kit_parts), Decimal("0.00"))
        matched_part = False
        for part in kit_parts:
            if returned_part in str(part.get("name", "")).lower():
                base_price = compute_kit_part_price(price_paid, money(part.get("list_price", 0)), sum_list)
                rules.append("R12")
                matched_part = True
                break
        if not matched_part:
            return ReturnDecision(
                action="hand_to_person",
                rules_cited=["R12"],
                reason=f"Requested kit part '{returned_part}' does not match any catalog part on this kit; escalating to human team.",
                line_id=line_id,
                item_name=item_name,
            )

    # R3: Defects / Halden Trail errors (covered 1 year, overrides final sale and worn status)
    if is_defect:
        if price_paid > 0 and already_refunded >= price_paid:
            return ReturnDecision(
                action="decline",
                rules_cited=["R6"],
                reason=f"This item has already been refunded in full (${already_refunded}).",
                line_id=line_id,
                item_name=item_name,
            )
        if kit_parts and facts.get("kit_scope_unclear") and days <= int(cfg["defect_days"]) and (declined_replacement or not replacement_in_stock):
            return ReturnDecision(
                action="ask_condition",
                rules_cited=["R3", "R12"],
                reason="Is the whole kit affected or only some of its parts? Please tell us exactly which parts you are sending back.",
                line_id=line_id,
                item_name=item_name,
            )
        if days <= int(cfg["defect_days"]):
            rules.extend(["R3", "R5"])
            if not declined_replacement and replacement_in_stock:
                return ReturnDecision(
                    action="replacement",
                    amount=Decimal("0.00"),
                    free_label=True,
                    needs_approval=False,
                    rules_cited=rules,
                    reason=f"Defective/damaged item within 1-year warranty (day {days}). Sending free replacement and free return label.",
                    line_id=line_id,
                    item_name=item_name,
                )
            # R7: Incomplete return (missing accessories/parts) still gets 15% deduction before R6 cap
            working_defect = base_price
            if incomplete:
                working_defect = money(working_defect * (Decimal("1.00") - cfg["incomplete_deduction_rate"]))
                rules.append("R7")
            # Item refund NEVER exceeds remaining paid amount on the line (R6 / payments_refund contract);
            # shipping fee is tracked separately in `shipping_refund` and included in R10 approval check.
            item_refund = cap_amount(working_defect, price_paid, already_refunded)
            total_outflow = money(item_refund + shipping_fee)
            # R8: Gift recipient gets store credit only, even when replacement is declined/out of stock
            action = "credit" if is_gift else "refund"
            if is_gift:
                rules.append("R8")
            needs_app = total_outflow > cfg["approval_limit"]
            if needs_app:
                rules.append("R10")
            return ReturnDecision(
                action=action,
                amount=item_refund,
                shipping_refund=shipping_fee,
                free_label=True,
                needs_approval=needs_app,
                rules_cited=rules,
                reason=f"Defective item {action} of ${item_refund} (plus ${shipping_fee} shipping refund; replacement unavailable/declined).",
                line_id=line_id,
                item_name=item_name,
            )
        return ReturnDecision(
            action="decline",
            rules_cited=["R3"],
            reason=f"Item was delivered {days} days ago, outside the 1-year defect warranty.",
            line_id=line_id,
            item_name=item_name,
        )

    # R4: Final sale (non-defective)
    if final_sale:
        return ReturnDecision(
            action="decline",
            rules_cited=["R4"],
            reason="This item was purchased as final sale and is not eligible for return unless defective.",
            line_id=line_id,
            item_name=item_name,
        )

    # R1 / R2: Non-defective must be unused (explicit worn -> decline; unspecified -> ask customer, including gifts!)
    if raw_unused is False:
        return ReturnDecision(
            action="decline",
            rules_cited=["R1"],
            reason="Non-defective returns must be unused and in original condition.",
            line_id=line_id,
            item_name=item_name,
        )
    if days > int(cfg["late_return_max_days"]):
        return ReturnDecision(
            action="decline",
            rules_cited=["R2"],
            reason=f"Order was delivered {days} days ago, outside the {cfg['late_return_max_days']}-day return window.",
            line_id=line_id,
            item_name=item_name,
        )
    if kit_parts and facts.get("kit_scope_unclear"):
        return ReturnDecision(
            action="ask_condition",
            rules_cited=["R12"],
            reason="Are you returning the whole kit or only some of its parts? Please tell us exactly which parts you are sending back.",
            line_id=line_id,
            item_name=item_name,
        )
    # A gift recipient who does not mention the condition is not asked about it (worked example E7).
    if raw_unused is None and not is_gift:
        return ReturnDecision(
            action="ask_condition",
            rules_cited=["R1"],
            reason="Before we can process your return, please confirm whether the item is unused and in original condition with tags attached.",
            line_id=line_id,
            item_name=item_name,
        )

    # R7 (incomplete deduction), R5 ($8 label fee), R6 (cap)
    working_amount = base_price
    if incomplete:
        working_amount = money(working_amount * (Decimal("1.00") - cfg["incomplete_deduction_rate"]))
        rules.append("R7")

    working_amount = max(Decimal("0.00"), money(working_amount - cfg["label_fee"]))
    # Prevent re-refunding the $8 non-refundable label fee if the eligible amount was already refunded
    # (skip for partial kit returns where a second distinct kit part is returned against remaining kit balance).
    if already_refunded > Decimal("0.00") and (already_refunded >= price_paid or (not returned_part and already_refunded >= working_amount)):
        return ReturnDecision(
            action="decline",
            rules_cited=["R6"],
            reason=f"This item has already been refunded (${already_refunded} of ${price_paid} paid; remaining balance covers the non-refundable label fee).",
            line_id=line_id,
            item_name=item_name,
        )
    capped_item = cap_amount(working_amount, price_paid, already_refunded)
    if capped_item < working_amount:
        rules.append("R6")

    window_days = return_window_for_delivery(delivery_date, cfg)

    # The customer asked to swap, not for money: never turn that into a refund.
    if days <= window_days and facts.get("exchange_in_window") and not is_gift:
        if facts.get("exchange_sku"):
            return ReturnDecision(
                action="exchange",
                rules_cited=["R1", "R5"],
                reason=f"Exchange within the {window_days}-day window (day {days}).",
                line_id=line_id,
                item_name=item_name,
            )
        return ReturnDecision(
            action="ask_condition",
            rules_cited=["R1"],
            reason="We can exchange this item. Please tell us exactly which item, size or colour you would like instead.",
            line_id=line_id,
            item_name=item_name,
        )

    # Within full return window (R1 or R8 if gift)
    if days <= window_days:
        if is_gift:
            rules.extend(["R8", "R5"])
            needs_app = capped_item > cfg["approval_limit"]
            if needs_app:
                rules.append("R10")
            return ReturnDecision(
                action="credit",
                amount=capped_item,
                free_label=False,
                needs_approval=needs_app,
                rules_cited=rules,
                reason=f"Gift return within {window_days}-day window (day {days}): store credit of ${capped_item} after $8 label fee.",
                line_id=line_id,
                item_name=item_name,
            )
        rules.extend(["R1", "R5"])
        needs_app = capped_item > cfg["approval_limit"]
        if needs_app:
            rules.append("R10")
        return ReturnDecision(
            action="refund",
            amount=capped_item,
            free_label=False,
            needs_approval=needs_app,
            rules_cited=rules,
            reason=f"Unused return within {window_days}-day window (day {days}): refund of ${capped_item} after $8 label fee.",
            line_id=line_id,
            item_name=item_name,
        )

    # Late return window: day (window+1) to 60 (R2; R8 gift gets store credit only)
    if days <= int(cfg["late_return_max_days"]):
        rules.extend(["R2", "R5"])
        if is_gift:
            rules.append("R8")
        credit_amt = capped_item
        bonus_rate = cfg["late_credit_bonus_rate"]
        if bonus_rate > 0:
            # Per holiday change order worked example (E3: $160 item -> $152 after label -> $167.20),
            # the 10% holiday store-credit bonus applies on top of the R6-capped base credit.
            credit_amt = money(capped_item * (Decimal("1.00") + bonus_rate))
        if facts.get("accepts_store_credit"):
            needs_app = credit_amt > cfg["approval_limit"]
            if needs_app:
                rules.append("R10")
            return ReturnDecision(
                action="credit",
                amount=credit_amt,
                free_label=False,
                needs_approval=needs_app,
                rules_cited=rules,
                reason=f"Late return (day {days}): issuing store credit of ${credit_amt}.",
                line_id=line_id,
                item_name=item_name,
            )
        if not is_gift and facts.get("accepts_exchange"):
            return ReturnDecision(
                action="exchange",
                amount=Decimal("0.00"),
                free_label=False,
                needs_approval=False,
                rules_cited=rules,
                reason=f"Late return (day {days}): processing exchange as requested.",
                line_id=line_id,
                item_name=item_name,
            )
        if is_gift:
            return ReturnDecision(
                action="offer_credit_or_exchange",
                amount=credit_amt,
                free_label=False,
                needs_approval=False,
                rules_cited=rules,
                reason=f"Late gift return (day {days}, outside {window_days}-day window): gift returns are eligible for store credit only (${credit_amt}). Please confirm if you would like store credit.",
                line_id=line_id,
                item_name=item_name,
            )
        return ReturnDecision(
            action="offer_credit_or_exchange",
            amount=credit_amt,
            free_label=False,
            needs_approval=False,
            rules_cited=rules,
            reason=f"Late return (day {days}, outside {window_days}-day refund window): offering store credit of ${credit_amt} or an exchange.",
            line_id=line_id,
            item_name=item_name,
        )

    return ReturnDecision(
        action="decline",
        rules_cited=["R2"],
        reason=f"Order was delivered {days} days ago, outside the 60-day return window.",
        line_id=line_id,
        item_name=item_name,
    )
