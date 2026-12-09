"""Dashboard data: stored evaluations, LDA multi-membership, feedback kinds and clearing chat history."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import learning
import shop
import web_app


def test_no_evaluation_means_no_scores():
    assert learning.latest_evaluation() is None
    assert learning.summary()["latest_evaluation"] is None


def test_evaluation_is_stored_with_timestamp_class_counts_and_per_model_reports():
    result = learning.evaluate_classifier()
    latest = learning.latest_evaluation()
    assert latest["created_at"] == result["created_at"]
    assert latest["test_examples"] == sum(latest["class_counts"].values())
    assert set(latest["class_counts"]) == set(learning.ASPECTS)
    for model in ("rule_based", "supervised", "hybrid"):
        report = latest["three_models"][model]["report"]
        assert all(report[a]["support"] == latest["class_counts"][a] for a in learning.ASPECTS)
        assert len(latest["three_models"][model]["confusion_matrix"]) == 5


def test_learning_loop_uses_the_same_test_set_and_counts_only_approved():
    learning.submit_feedback("baju ni bahang sangat", "fabric is hot", "fabric")
    pending = learning.evaluate_classifier()
    assert pending["approved_corrections"] == 0
    feedback_id = learning.feedback_rows("pending")[0]["id"]
    learning.review_feedback(feedback_id, "approved", "fabric")
    approved = learning.evaluate_classifier()
    assert approved["approved_corrections"] == 1
    assert approved["training_examples"] == pending["training_examples"] + 1
    assert approved["test_examples"] == pending["test_examples"]


def test_unhelpful_feedback_can_be_approved_without_a_training_label():
    feedback_id = learning.submit_feedback("where is my parcel", "", kind="unhelpful", reason="wrong", answer="...")
    before, _ = learning.training_data()
    learning.review_feedback(feedback_id, "approved")
    after, _ = learning.training_data()
    assert len(after) == len(before)
    assert learning.feedback_rows("approved")[0]["kind"] == "unhelpful"


def test_lda_counts_reviews_in_more_than_one_theme():
    topics = web_app.BOT.lda_topics()
    total = sum(t["review_count"] for t in topics["topics"])
    single_theme_reviews = topics["document_count"] - topics["reviews_in_multiple_themes"]
    assert topics["reviews_in_multiple_themes"] > 0
    assert total >= topics["reviews_in_multiple_themes"] * 2  # each multi-theme review is counted at least twice
    assert total <= single_theme_reviews + topics["reviews_in_multiple_themes"] * len(topics["topics"])
    assert all(set(ex) == {"review_id", "weight", "text"} for t in topics["topics"] for ex in t["examples"])


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_app.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def post(url, payload, cookie=None):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **({"Cookie": cookie} if cookie else {})})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read()), response.headers.get("Set-Cookie")


def test_clear_history_endpoint_forgets_only_that_chat(server):
    reply, cookie = post(server + "/api/chat", {"message": "How much is the kurta?", "session_id": "chat-abc"})
    cookie = cookie.split(";")[0]
    post(server + "/api/chat", {"message": "berapa total?", "session_id": "chat-other"}, cookie)
    feedback_id = learning.submit_feedback("kain panas", "It is cotton", "fabric")
    learning.evaluate_classifier()
    assert shop.load_session("chat-abc")["product_id"] == "BM-103"

    result, _ = post(server + "/api/chat/reset", {"session_id": "chat-abc"}, cookie)
    assert result == {"cleared": True}
    assert shop.load_session("chat-abc") == {}
    assert shop.load_session("chat-other") != {}                       # other chats untouched
    assert learning.feedback_rows()[0]["id"] == feedback_id            # feedback kept
    assert learning.latest_evaluation() is not None                     # evaluation runs kept
    assert learning.vocabulary()                                        # vocabulary kept
    assert len(web_app.BOT.df) == 450                                   # review data kept


def test_shop_api_round_trip_with_customer_cookie(server):
    _, cookie = post(server + "/api/cart/add", {"product_id": "BM-101", "colour": "Royal Blue & Gold", "size": "M", "quantity": 1})
    cookie = cookie.split(";")[0]
    cart, _ = post(server + "/api/cart/add", {"product_id": "BM-101", "colour": "Royal Blue & Gold", "size": "M", "quantity": 1}, cookie)
    assert cart["cart"]["items"][0]["quantity"] == 2
    try:
        post(server + "/api/checkout", {"details": {"name": ""}}, cookie)
        raise AssertionError("checkout should fail")
    except urllib.error.HTTPError as error:
        body = json.loads(error.read())
        assert error.code == 400 and body["code"] == "invalid_details" and "phone" in body["fields"]
