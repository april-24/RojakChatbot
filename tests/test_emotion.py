"""Customer emotion detection and the empathetic replies it drives."""
import csv

import pytest

import emotion
import web_app
from conftest import CUSTOMER


def ask(message, session="emotion"):
    return web_app.respond(message, None, session + message, CUSTOMER, "en")


def test_shouted_delivery_complaint_is_negative_and_gets_a_sorry():
    result = ask("Why havent deliver!!!! waited so long already!!!!!!")
    feeling = result["customer_emotion"]
    assert feeling["label"] == "negative" and feeling["emotion"] in ("angry", "frustrated") and feeling["intensity"] >= 0.6
    assert result["type"] == "complaint" and result["reply"].lower().startswith("i'm very sorry")
    assert result["type"] != "spellcheck"                                    # never quizzed about spelling
    assert any(a["type"] == "staff" for a in result["actions"])
    assert "2–4 working days" in result["details"]


@pytest.mark.parametrize("message, emotion_name", [
    ("lamaaaa sangat nak sampai", "frustrated"),
    ("tipu! barang tak sama langsung 😡", "angry"),
    ("saya kecewa, baju sampai koyak", "disappointed"),
    ("Thank you so much!! love the baju 😍", "happy"),
])
def test_emotion_types(message, emotion_name):
    assert emotion.analyse(message)["emotion"] == emotion_name


def test_negation_and_plain_questions_stay_neutral():
    for message in ("kain ni tak panas kan?", "delivery tak lambat pun, ok je", "is the kurta hot?", "where is my order RJ-261120-1042?"):
        assert emotion.analyse(message)["label"] == "neutral", message
    assert emotion.analyse("tak puas hati langsung")["label"] == "negative"   # negated happiness is negative


def test_malay_reply_uses_a_malay_apology():
    result = ask("kenapa barang belum sampai lagi, dah seminggu tunggu", "ms")
    assert result["language"] == "ms" and result["reply"].startswith("Maaf")


def test_emotion_test_set_is_answered_correctly():
    rows = list(csv.DictReader(open("data/emotion_test_set.csv", encoding="utf-8")))
    labels = sum(emotion.analyse(r["message"])["label"] == r["label"] for r in rows) / len(rows)
    assert len(rows) >= 30 and labels >= 0.9


def test_admin_emotion_endpoint_requires_sign_in():
    import json, threading, urllib.request, urllib.error
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_app.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/api/admin/emotion",
                                         data=json.dumps({"text": "geram!!!"}).encode(), headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 401
    finally:
        httpd.shutdown()
