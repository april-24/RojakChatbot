"""Chatbot conversations: memory, shop facts, cart and order requests, recommendations and complaints."""
import pytest

import shop
import web_app
from conftest import CUSTOMER, DETAILS


class Chat:
    def __init__(self, session="session-1", customer=CUSTOMER, ui_lang="en"):
        self.session, self.customer, self.ui_lang = session, customer, ui_lang

    def __call__(self, message, context=None, **extra):
        return web_app.respond(message, context, self.session, self.customer, self.ui_lang, **extra)


@pytest.fixture
def chat():
    return Chat()


def test_reply_language_follows_the_customer(chat):
    assert chat("How much is the kurta?")["language"] == "en"
    assert chat("Berapa harga baju kurung modern?")["language"] == "ms"
    assert chat("pay later boleh?")["language"] == "rojak"


def test_website_language_is_used_only_when_the_message_is_unclear():
    assert Chat(ui_lang="ms")("RJ-261120-1042")["language"] == "ms"
    assert Chat(ui_lang="ms")("Where is my order?")["language"] == "en"


def test_follow_up_questions_keep_the_product_in_focus(chat):
    first = chat("Is the kurta fabric hot?")
    assert "Kurta" in first["details"] + first["reply"]
    blue = chat("Does it come in blue?")
    assert blue["reply"] == "Yes, Women's Kurta Essential comes in Sapphire Blue."
    red = chat("What about the red one?")
    assert "Crimson Red" in red["reply"]


def test_ambiguous_colour_reference_asks_which_product(chat):
    chat("How much is the baju kurung classic?")
    result = chat("What about the red one?")
    assert result["type"] == "clarify_product"
    assert {a["text"] for a in result["actions"]} == {"Baju Kurung Modern", "Women's Kurta Essential"}


def test_answer_comes_first_then_shop_fact_and_review_evidence(chat):
    result = chat("Kain kurta panas tak?")
    assert result["type"] == "shop_fact" and result["source"] == "shop"
    assert result["reply"].startswith("Kapas-linen")  # short answer from verified shop facts
    assert result["details"] and result["evidence"]  # explanation and customer reviews afterwards


def test_size_chart_answer_uses_verified_measurements(chat):
    result = chat("size chart for baju kurung modern size L")
    assert "bust 100 cm" in result["reply"] and "waist 86 cm" in result["reply"]


def test_bot_admits_it_cannot_verify_stock(chat):
    result = chat("Is the kurta in stock?")
    assert "can't check live stock" in result["details"] + result["reply"]


def test_cart_total_question_in_malay(chat):
    shop.add_to_cart(CUSTOMER, "BM-103", "Crimson Red", "L", 2)
    result = chat("berapa total?")
    assert result["intent"] == "cart_view" and "RM158.00" in result["reply"]


def test_pay_later_is_refused_and_methods_listed(chat):
    result = chat("pay later boleh?")
    assert result["intent"] == "payment_methods"
    assert "pay later" in result["reply"].lower() and "COD" in result["details"]


def test_shipped_order_cancel_is_refused_without_changes(chat):
    result = chat("cancel order RJ-261120-1042")
    assert result["type"] == "guide" and "can no longer be cancelled" in result["reply"]
    assert shop.get_order("RJ-261120-1042", CUSTOMER)["status"] == "In transit"
    assert any(a["type"] == "staff" for a in result["actions"])

def test_order_status_asks_for_id_only_when_not_attached(chat):
    asked = chat("Where's my order?")
    assert asked["type"] == "order_prompt"
    attached = Chat(session="session-2")("Where's my order?", {"kind": "order", "id": "RJ-241102-2078"})
    assert attached["type"] == "order" and "RJ-241102-2078" in attached["reply"]


def test_order_id_is_not_changed_by_normalisation(chat):
    result = chat("status order RJ-241102-2078 pls")
    assert "RJ-241102-2078" in result["reply"]


def test_recommendation_collects_preferences_then_ranks(chat):
    first = chat("recommend a baju for raya")
    assert first["type"] == "recommend_question"
    chat("Green")
    chat("Under RM90")
    result = chat("Cool & breathable")
    assert result["type"] == "recommendation"
    assert result["reply"].startswith("I'd suggest Baju Kurung Classic in Emerald Green & Gold")
    assert result["ranking"][0]["product_id"] == "BM-101"


def test_missing_item_complaint_is_acknowledged_with_staff_option(chat):
    result = chat("my parcel RJ-261120-1042 is missing an item")
    assert result["type"] == "complaint"
    assert result["reply"].startswith("I'm sorry")
    staff = [a for a in result["actions"] if a["type"] == "staff"]
    assert staff and staff[0]["order_id"] == "RJ-261120-1042" and staff[0]["category"] == "missing_item"


def test_negated_heat_question_is_not_a_complaint(chat):
    result = chat("kain kurta tak panas kan?")
    assert result["customer_sentiment"] == "neutral" and result["type"] != "complaint"


def test_repeated_misunderstanding_offers_staff(chat):
    chat("hmm")
    result = chat("hmm hmm")
    assert any(a["type"] == "staff" for a in result["actions"])


def test_conversation_memory_is_separate_per_session_and_can_be_cleared(chat):
    chat("How much is the kurta?")
    assert shop.load_session("session-1")["product_id"] == "BM-103"
    assert Chat(session="session-9")("Does it come in blue?")["type"] == "clarify_product"
    assert shop.clear_session("session-1") and shop.load_session("session-1") == {}


def test_intent_test_set_is_held_out_and_hybrid_beats_each_part():
    import csv
    import numpy as np
    import dialogue
    import normaliser
    rows = list(csv.DictReader(open("data/intent_test_set.csv", encoding="utf-8")))
    seeds = {text for examples in dialogue.INTENT_EXAMPLES.values() for text in examples}
    assert rows and not {r["question"] for r in rows} & seeds
    assert {r["intent"] for r in rows} <= set(dialogue.INTENT_EXAMPLES)
    features, model = dialogue._intent_model()
    texts = [normaliser.normalise(r["question"])["normalised"] for r in rows]
    gold = [r["intent"] for r in rows]
    hybrid = np.mean([dialogue.predict_intent(t)["intent"] == g for t, g in zip(texts, gold)])
    lr = np.mean([model.classes_[np.argmax(model.predict_proba(features.transform([t.lower()]))[0])] == g for t, g in zip(texts, gold)])
    rules = np.mean([next((i for i, p in dialogue.INTENT_RULES if __import__("re").search(p, t.lower())), "unknown") == g for t, g in zip(texts, gold)])
    assert hybrid >= max(lr, rules) and hybrid >= 0.9


def test_buy_request_points_to_the_product_without_changing_the_cart(chat):
    result = chat("nak order kurta hitam saiz M")
    assert result["intent"] == "cart_add" and result["type"] == "guide"
    button = result["actions"][0]
    assert button["type"] == "product" and button["product_id"] == "BM-103" and button["colour"] == "Midnight Black"
    assert shop.cart(CUSTOMER)["items"] == []


def test_cart_change_and_checkout_requests_link_to_pages(chat):
    shop.add_to_cart(CUSTOMER, "BM-101", "Royal Blue & Gold", "M", 1)
    change = chat("tukar saiz kepada L")
    assert change["type"] == "guide" and change["actions"][0]["page"] == "cart"
    assert shop.cart(CUSTOMER)["items"][0]["size"] == "M"          # unchanged
    checkout = chat("checkout")
    assert checkout["actions"][0]["page"] == "checkout" and "RM97.00" in checkout["reply"]


def test_payment_and_cancellation_questions_get_guides_and_never_change_orders(chat, placed_order):
    order_id = placed_order["id"]
    pay = chat("macam mana nak bayar")
    assert pay["type"] == "guide" and pay["details"].startswith("1. ") and order_id in pay["reply"]
    assert pay["actions"][0]["page"] == "payment" and pay["actions"][0]["order_id"] == order_id
    cancel_pay = chat("how do i cancel the payment")
    assert cancel_pay["type"] == "guide" and "Cancel payment" in cancel_pay["details"]
    cancel = chat(f"can i cancel order {order_id}")
    assert "can still be cancelled" in cancel["reply"] and cancel["actions"][0]["page"] == "order"
    assert "Tap Cancel order and confirm" in cancel["details"]
    order = shop.get_order(order_id, CUSTOMER)
    assert order["status"] == shop.PENDING_PAYMENT and order["payment_status"] == "Pending" and not order["payment_cancelled"]


def test_how_to_order_and_return_guides(chat):
    order = chat("how do i order?")
    assert order["intent"] == "cart_add" and order["reply"] == "Here's how to order:" and order["details"].count("\n") == 5
    named = chat("macam mana nak order baju kurung classic?")
    assert named["actions"][0]["type"] == "product" and named["actions"][0]["product_id"] == "BM-101"
    returns = chat("macam mana nak pulangkan barang")
    assert returns["reply"] == "Cara memulangkan atau menukar barang:" and any(a["type"] == "staff" for a in returns["actions"])

def test_policy_questions_are_answered_from_shop_facts(chat):
    refund = chat("can i get a refund?")
    assert refund["intent"] == "return_policy" and "7 working days" in refund["reply"]
    assert chat("bila barang sampai kalau order hari ni?")["intent"] == "delivery_policy"
    assert "RM8.00" in chat("shipping fee berapa?")["reply"]
    assert chat("RJ-241102-2078")["intent"] == "order_status"


def test_ambiguous_typo_is_confirmed_before_answering_and_context_kept(chat):
    asked = chat("carcel my order")
    assert asked["type"] == "spellcheck"
    assert [a["label"] for a in asked["actions"]] == ["Yes, cancel", "Yes, parcel", "Edit question"]
    choice = asked["actions"][1]                                   # "parcel"
    result = chat(choice["text"], confirm_correction={"token": choice["token"], "word": choice["word"]})
    assert result["type"] != "spellcheck"
    assert chat("carcel")["type"] != "spellcheck"                  # the confirmed correction is remembered
