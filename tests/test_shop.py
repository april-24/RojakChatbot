"""Cart totals, checkout validation, payment status changes and cancellation rules."""
import sqlite3

import pytest

import shop
from conftest import CUSTOMER, OTHER_CUSTOMER, DETAILS


def test_cart_totals_add_shipping_below_free_threshold():
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    cart = shop.cart(CUSTOMER)
    assert cart["subtotal"] == 89.0
    assert cart["shipping"] == shop.SHIPPING_FEE
    assert cart["total"] == 97.0
    assert cart["item_count"] == 1


def test_free_shipping_from_rm150():
    shop.add_to_cart(CUSTOMER, "BM-103", "Crimson Red", "L", 2)  # 158.00
    cart = shop.cart(CUSTOMER)
    assert cart["subtotal"] == 158.0 and cart["shipping"] == 0 and cart["total"] == 158.0


def test_same_variant_is_merged_and_quantity_updates_total():
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    result = shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 2)
    cart = result["cart"]
    assert len(cart["items"]) == 1 and cart["items"][0]["quantity"] == 3
    cart = shop.update_cart_item(CUSTOMER, cart["items"][0]["id"], quantity=1)
    assert cart["total"] == 97.0


def test_changing_size_or_colour_in_cart_keeps_price_and_merges_duplicates():
    first = shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)["line_id"]
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "L", 1)
    cart = shop.update_cart_item(CUSTOMER, first, size="L")
    assert len(cart["items"]) == 1 and cart["items"][0]["quantity"] == 2
    cart = shop.update_cart_item(CUSTOMER, cart["items"][0]["id"], colour="Emerald Green & Gold")
    assert cart["items"][0]["colour"] == "Emerald Green & Gold" and cart["subtotal"] == 178.0


def test_remove_item_empties_cart_and_zeroes_total():
    line = shop.add_to_cart(CUSTOMER, "BM-103", "Midnight Black", "S", 1)["line_id"]
    cart = shop.remove_cart_item(CUSTOMER, line)
    assert cart["items"] == [] and cart["total"] == 0 and cart["shipping"] == 0


@pytest.mark.parametrize("args, code", [
    (("BM-999", "Royal Blue & Gold", "M", 1), "unknown_product"),
    (("BM-101", "Neon Yellow", "M", 1), "invalid_colour"),
    (("BM-101", "Royal Blue & Gold", "XXL", 1), "invalid_size"),
    (("BM-101", "Royal Blue & Gold", "M", 0), "invalid_quantity"),
    (("BM-101", "Royal Blue & Gold", "M", 11), "invalid_quantity"),
])
def test_invalid_cart_input_is_rejected(args, code):
    with pytest.raises(shop.ShopError) as error:
        shop.add_to_cart(CUSTOMER, *args)
    assert error.value.code == code


def test_carts_are_separate_per_customer():
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    assert shop.cart(OTHER_CUSTOMER)["items"] == []
    line = shop.cart(CUSTOMER)["items"][0]["id"]
    with pytest.raises(shop.ShopError):
        shop.remove_cart_item(OTHER_CUSTOMER, line)


def test_checkout_requires_items_and_valid_details():
    with pytest.raises(shop.ShopError) as empty:
        shop.checkout(CUSTOMER, DETAILS)
    assert empty.value.code == "empty_cart"
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    bad = {**DETAILS, "name": "", "phone": "12345", "postcode": "4300", "state": "Atlantis", "email": "no-at-sign"}
    with pytest.raises(shop.ShopError) as invalid:
        shop.checkout(CUSTOMER, bad)
    assert set(invalid.value.fields) == {"name", "phone", "postcode", "state", "email"}
    assert shop.cart(CUSTOMER)["item_count"] == 1  # nothing lost on a failed checkout


def test_checkout_creates_pending_payment_order_with_unique_id(placed_order):
    assert placed_order["status"] == shop.PENDING_PAYMENT
    assert placed_order["payment_status"] == "Pending"
    assert placed_order["id"].startswith("RJ-") and len(placed_order["id"]) == len("RJ-261209-1234")
    assert placed_order["total"] == 107.0 and placed_order["items"][0]["size"] == "S"
    assert shop.cart(CUSTOMER)["items"] == []
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    second = shop.checkout(CUSTOMER, DETAILS)
    assert second["id"] != placed_order["id"]


def test_online_payment_marks_order_paid(placed_order):
    paid = shop.pay(placed_order["id"], CUSTOMER, "fpx")
    assert paid["status"] == shop.PAID and paid["payment_status"] == "Paid"
    with pytest.raises(shop.ShopError) as again:
        shop.pay(placed_order["id"], CUSTOMER, "ewallet")
    assert again.value.code == "not_payable"


def test_cash_on_delivery_confirms_without_marking_paid(placed_order):
    order = shop.pay(placed_order["id"], CUSTOMER, "cod")
    assert order["status"] == shop.CONFIRMED_COD and order["payment_status"] == "Pay on delivery"


def test_cash_on_delivery_limit():
    shop.add_to_cart(CUSTOMER, "BM-102", "Deep Burgundy", "M", 6)  # RM594
    order = shop.checkout(CUSTOMER, DETAILS)
    with pytest.raises(shop.ShopError) as error:
        shop.pay(order["id"], CUSTOMER, "cod")
    assert error.value.code == "cod_limit"


def test_cancel_payment_keeps_pending_then_retry_succeeds(placed_order):
    cancelled = shop.cancel_payment(placed_order["id"], CUSTOMER, "fpx")
    assert cancelled["status"] == shop.PENDING_PAYMENT
    assert cancelled["payment_cancelled"] and cancelled["can_pay"] and cancelled["can_cancel"]
    paid = shop.pay(placed_order["id"], CUSTOMER, "ewallet")
    assert paid["status"] == shop.PAID
    assert [p["outcome"] for p in paid["payments"]] == ["cancelled", "success"]


def test_invalid_payment_method_rejected(placed_order):
    with pytest.raises(shop.ShopError) as error:
        shop.pay(placed_order["id"], CUSTOMER, "credit-card")
    assert error.value.code == "invalid_method"


def test_cancel_order_before_shipping(placed_order):
    cancelled = shop.cancel_order(placed_order["id"], CUSTOMER)
    assert cancelled["status"] == shop.CANCELLED and cancelled["payment_status"] == "Not charged"
    assert not cancelled["can_pay"] and not cancelled["can_cancel"]
    with pytest.raises(shop.ShopError) as twice:
        shop.cancel_order(placed_order["id"], CUSTOMER)
    assert twice.value.code == "already_cancelled"


def test_cancelling_a_paid_order_starts_a_refund(placed_order):
    shop.pay(placed_order["id"], CUSTOMER, "fpx")
    assert shop.cancel_order(placed_order["id"], CUSTOMER)["payment_status"] == "Refund pending"


@pytest.mark.parametrize("order_id", ["RJ-261120-1042", "RJ-241102-2078"])
def test_shipped_or_delivered_orders_cannot_be_cancelled(order_id):
    with pytest.raises(shop.ShopError) as error:
        shop.cancel_order(order_id, CUSTOMER)
    assert error.value.code == "not_cancellable"
    assert shop.get_order(order_id, CUSTOMER)["status"] in shop.SHIPPED_STATES


def test_other_customers_cannot_see_or_change_an_order(placed_order):
    assert shop.get_order(placed_order["id"], OTHER_CUSTOMER) is None
    with pytest.raises(shop.ShopError):
        shop.cancel_order(placed_order["id"], OTHER_CUSTOMER)


def test_existing_sample_orders_remain_visible_to_everyone(placed_order):
    ids = [o["id"] for o in shop.orders_for(OTHER_CUSTOMER)]
    assert ids == ["RJ-261120-1042", "RJ-241102-2078"]
    mine = [o["id"] for o in shop.orders_for(CUSTOMER)]
    assert mine[0] == placed_order["id"] and set(ids) <= set(mine)


def test_carts_and_orders_survive_a_restart(placed_order):
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    shop.pay(placed_order["id"], CUSTOMER, "fpx")
    # A brand-new connection, as after a server restart, sees the same data.
    with sqlite3.connect(shop.DB_PATH) as db:
        status = db.execute("SELECT status FROM orders WHERE id=?", (placed_order["id"],)).fetchone()[0]
        lines = db.execute("SELECT COUNT(*) FROM cart_items WHERE customer_id=?", (CUSTOMER,)).fetchone()[0]
    assert status == shop.PAID and lines == 1


def test_support_ticket_requires_a_message():
    with pytest.raises(shop.ShopError):
        shop.create_ticket(CUSTOMER, "missing_item", "")
    ticket = shop.create_ticket(CUSTOMER, "missing_item", "One baju missing from parcel", "RJ-261120-1042")
    assert ticket["status"] == "open" and shop.tickets()[0]["order_id"] == "RJ-261120-1042"
