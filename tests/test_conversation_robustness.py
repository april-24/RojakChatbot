"""Differently worded questions the chatbot must route correctly (regression set from manual testing)."""
import pytest

import shop
import web_app
from conftest import CUSTOMER

cases = [
 ("hello", "greet"), ("selamat petang", "greet"), ("ok tq", "thanks"), ("thanks a lot!", "thanks"),
 ("how much is the classic", "price"), ("brp hrga kurta", "price"), ("baju modern ni rm berapa", "price"),
 ("kurta ada warna lain?", "availability"), ("does the classic come in pink", "availability"), ("ada saiz xl untuk modern?", "availability"),
 ("is the kurta see through", "product_info"), ("kain baju classic tebal tak", "product_info"), ("boleh mesin basuh tak baju modern", "product_info"),
 ("material kurta apa", "product_info"), ("saiz M kurta ukuran dada berapa", "product_info"), ("jahitan baju modern kemas tak", "product_info"),
 ("berapa lama nak sampai kalau order hari ni", "delivery_policy"), ("ship to sarawak how many days", "delivery_policy"), ("pos free ke", "delivery_policy"),
 ("boleh return kalau tak suka", "return_policy"), ("can i exchange for a bigger size", "return_policy"),
 ("can pay cod?", "payment_methods"), ("ada atome tak", "payment_methods"), ("bayar guna tng boleh", "payment_methods"),
 ("mana parcel aku", "order_status"), ("my order dah sampai mana", "order_status"), ("track RJ-241102-2078", "order_status"),
 ("i want to buy the kurta", "cart_add"), ("nak beli baju kurung classic", "cart_add"), ("masukkan troli", "cart_add"),
 ("cart saya ada apa", "cart_view"), ("total semua berapa ya", "cart_view"),
 ("tukar warna kurta jadi hitam", "cart_update"), ("buang kurta dari cart", "cart_update"), ("change qty to 2", "cart_update"),
 ("nak checkout", "checkout"), ("i'm done shopping, place order", "checkout"),
 ("nak bayar sekarang", "pay"), ("batalkan pesanan RJ-241102-2078", "cancel_order"), ("tak jadi bayar", "cancel_payment"),
 ("barang sampai koyak", "complaint"), ("i received the wrong size", "complaint"), ("parcel tak sampai2 lagi", "complaint"),
 ("nak cakap dengan orang", "contact_staff"), ("can i speak to admin", "contact_staff"),
 ("baju apa sesuai untuk raya", "recommend"), ("suggest something for dinner under rm100", "recommend"), ("any recommendation for office wear", "recommend"),
]


@pytest.mark.parametrize("message, expected", cases)
def test_varied_wording_reaches_the_right_intent(message, expected):
    shop.add_to_cart(CUSTOMER, "BM-103", "Crimson Red", "M", 1)
    result = web_app.respond(message, None, "robust-" + message, CUSTOMER, "en")
    assert result["intent"] == expected, (message, result["type"], result["reply"])


@pytest.mark.parametrize("turns, product", [
    (["cadangkan baju untuk kenduri", "hijau", "bawah 100", "tak kisah"], "BM-101"),
    (["recommend something", "raya", "any", "around 90", "loose"], "BM-101"),
    (["suggest me a baju", "for my friend's wedding", "dark colour", "rm120", "comfortable"], None),
    (["help me choose", "office", "blue", "90", "light and breathable"], "BM-103"),
])
def test_recommendation_understands_natural_answers(turns, product):
    session = "rec-" + turns[0]
    for message in turns:
        result = web_app.respond(message, None, session, CUSTOMER, "en")
    assert result["type"] == "recommendation", result["reply"]
    if product:
        assert result["ranking"][0]["product_id"] == product


def test_unclear_preference_is_asked_again_without_losing_earlier_answers():
    session = "rec-retry"
    for message in ["which one u suggest for me to go to work", "black"]:
        web_app.respond(message, None, session, CUSTOMER, "en")
    retry = web_app.respond("hmm", None, session, CUSTOMER, "en")
    assert retry["reply"].startswith("Sorry, I didn't catch that.") and "budget" in retry["reply"]
    web_app.respond("under 50", None, session, CUSTOMER, "en")
    final = web_app.respond("No preference", None, session, CUSTOMER, "en")
    assert final["type"] == "recommendation"  # occasion and colour were kept


def talk(session, *messages):
    result = None
    for message in messages:
        result = web_app.respond(message, None, session, CUSTOMER, "en")
    return result


def test_unexpected_recommendation_inputs_are_handled():
    # Everything in one message.
    one = talk("u1", "recommend a baju for raya, green, under rm100, breathable")
    assert one["type"] == "recommendation" and "Emerald Green" in one["reply"]
    # Budget below every price says so and still offers the closest item.
    low = talk("u2", "suggest something", "office", "any", "under 30", "any")
    assert "lowest price is RM79.00" in low["reply"]
    # A colour we don't sell is acknowledged.
    purple = talk("u3", "recommend for wedding", "purple", "rm150", "loose")
    assert purple["type"] == "recommendation" and "don't carry purple" in purple["details"]
    # Negated colour is avoided, not chosen.
    avoid = talk("u4", "recommend for office", "not black", "any", "any")
    assert avoid["type"] == "recommendation" and "Black" not in avoid["reply"]
    # Range budget uses the upper bound; "no budget" is understood.
    assert "RM100 budget" in talk("u5", "recommend", "office", "black", "RM80-100", "any")["details"]
    assert talk("u6", "recommend something", "kenduri", "any", "no budget", "flowy")["type"] == "recommendation"
    # Several colours: any of them can match.
    multi = talk("u7", "suggest something blue or green for office", "any", "any")
    assert "Sapphire Blue" in multi["reply"]
    # Changing your mind updates the earlier answer.
    changed = talk("u8", "recommend a baju for raya", "blue", "actually for office")
    assert changed["reply"].startswith("Got it, changed to Office")


def test_side_questions_cancel_and_restart_during_recommendation():
    side = talk("s1", "suggest a baju", "raya", "how much is the kurta?")
    assert side["intent"] == "price" and "Back to choosing" in side["details"]
    assert talk("s1", "green")["type"] == "recommend_question"          # the recommendation continues
    assert talk("s2", "recommend something", "cancel")["intent"] == "stop"
    assert talk("s2", "where is my order?")["intent"] == "order_status"  # nothing left pending
    restart = talk("s3", "recommend something", "raya", "start over")
    assert "occasion" in restart["reply"]


def test_follow_ups_after_a_recommendation():
    talk("f1", "recommend for raya", "green", "under 100", "breathable")
    why = talk("f1", "why?")
    assert why["intent"] == "recommend_why" and "Suited to hari raya" in why["details"]
    other = talk("f1", "what about the other one?")
    assert other["intent"] == "recommend_other" and "Baju Kurung Modern" in other["reply"]
    add = talk("f1", "add to cart")
    assert add["type"] == "guide" and add["actions"][0]["product_id"] == "BM-102"  # opens the item in focus


def test_catalogue_comparison_and_out_of_scope_requests():
    assert "Women's Kurta Essential" in talk("c1", "which one is the cheapest?")["reply"]
    assert "Baju Kurung Classic" in talk("c2", "what's your best seller?")["reply"]
    compare = talk("c3", "which is better, classic or modern?")
    assert compare["type"] == "comparison" and "Baju Kurung Modern" in compare["details"]
    men = talk("c4", "recommend baju melayu for my husband")
    assert men["type"] == "recommendation_info" and ("women" in men["reply"].lower() or "wanita" in men["reply"].lower())
