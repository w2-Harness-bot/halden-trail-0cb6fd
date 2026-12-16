"""Builder unit tests for deterministic policy calculations."""

from decimal import Decimal
from rules import evaluate_return


def test_standard_within_window_deducts_label():
    order = {
        "order_id": "ORD-1",
        "delivery_date": "2026-12-01",
        "shipping_fee": 0,
        "gift": False,
        "open_dispute": False,
        "lines": [{"line_id": "L1", "name": "Rain jacket", "price_paid": 180, "final_sale": False, "already_refunded": 0}],
    }
    res = evaluate_return(facts={"unused": True}, order=order, virtual_now="2026-12-14")
    assert res.action == "refund"
    assert res.amount == Decimal("172.00")


def test_defective_gift_declined_replacement_gives_store_credit():
    order = {
        "order_id": "ORD-GIFT",
        "delivery_date": "2026-12-10",
        "shipping_fee": 6.95,
        "gift": True,
        "open_dispute": False,
        "lines": [{"line_id": "L1", "name": "Headlamp", "price_paid": 45, "final_sale": False, "already_refunded": 0}],
    }
    res = evaluate_return(
        facts={"defective": True, "declined_replacement": True},
        order=order,
        virtual_now="2026-12-14",
    )
    assert res.action == "credit"
    assert res.amount == Decimal("45.00")
    assert res.shipping_refund == Decimal("6.95")
    assert "R8" in res.rules_cited


def test_final_sale_declined():
    order = {
        "order_id": "ORD-5",
        "delivery_date": "2026-12-09",
        "shipping_fee": 0,
        "gift": False,
        "open_dispute": False,
        "lines": [{"line_id": "L1", "name": "Gloves", "price_paid": 20, "final_sale": True, "already_refunded": 0}],
    }
    res = evaluate_return(facts={"unused": True}, order=order, virtual_now="2026-12-14")
    assert res.action == "decline"
    assert "R4" in res.rules_cited


def test_kit_partial_refund():
    order = {
        "order_id": "ORD-9",
        "delivery_date": "2026-12-02",
        "shipping_fee": 0,
        "gift": False,
        "open_dispute": False,
        "lines": [{
            "line_id": "L1",
            "name": "Cook kit",
            "price_paid": 120,
            "final_sale": False,
            "already_refunded": 0,
            "kit_parts": [{"name": "pot", "list_price": 80}, {"name": "pan", "list_price": 60}],
        }],
    }
    res = evaluate_return(facts={"unused": True, "returned_kit_part": "pan"}, order=order, virtual_now="2026-12-14")
    assert res.action == "refund"
    assert res.amount == Decimal("43.43")
