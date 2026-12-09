"""Dialogue manager for the Rojak Wardrobe assistant.

Pipeline for one customer message (see respond()):
  normalised text -> intent classification (TF-IDF + Logistic Regression, with
  keyword-rule fallback) -> slot extraction (regex + catalogue lexicon) ->
  dialogue-state tracking (product / colour / size / order in focus, pending
  confirmations) -> handler (shop facts, cart, orders, recommendations,
  complaints, or review retrieval) -> reply in the customer's language.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

import shop
from normaliser import ORDER_ID_RE

# ------------------------------------------------------------------ intents

INTENT_EXAMPLES = {
    "greet": ["hi", "hello", "hai", "helo", "assalamualaikum", "good morning", "hi there", "hey", "selamat pagi", "hello can you help"],
    "thanks": ["thanks", "thank you", "terima kasih", "thank you so much", "ok thanks", "terima kasih banyak", "thanks a lot", "appreciate it", "ok terima kasih ya", "thanks for helping"],
    "bye": ["bye", "goodbye", "see you", "jumpa lagi", "dah dulu", "bye bye", "ok bye", "selamat tinggal", "that's all", "tu je"],
    "price": ["how much is this", "berapa harga", "harga berapa", "price for the kurta", "how much ringgit", "berapa ringgit baju ni", "what is the price", "harga baju kurung modern", "how much does it cost", "mahal tak baju ni", "price dia berapa"],
    "availability": ["does it come in blue", "ada warna biru tak", "what colours are available", "colour apa yang ada", "ada size xl", "what sizes do you have", "ada saiz s tak", "is it available in black", "warna lain ada", "is there a green one", "ada stok tak", "is it in stock", "got other colour", "ada dalam warna hitam"],
    "product_info": ["is the fabric hot", "kain panas tak", "what material is this", "jahitan kemas ke", "size chart please", "how do i wash it", "macam mana nak basuh", "is it true to size", "ukuran saiz m berapa", "material dia apa", "colour sama macam gambar tak", "quality okay ke", "saiz dia ngam tak", "comfortable tak pakai lama", "is the stitching neat", "can i iron it", "kain jenis apa",
                     "size chart for baju kurung modern", "ukuran baju kurung classic saiz l", "what fabric is the kurta",
                     "material baju kurung modern apa", "how to wash baju kurung classic", "kurta size m measurement",
                     "boleh mesin basuh tak", "kain ni tebal ke nipis"],
    "delivery_policy": ["how long is delivery", "berapa lama penghantaran", "shipping fee berapa", "free shipping ada", "when will it arrive if i order today", "delivery ke sabah berapa hari", "caj pos berapa", "how much is shipping", "berapa hari sampai kalau order", "do you ship to sarawak"],
    "return_policy": ["can i return this", "boleh pulangkan tak", "return policy", "can i exchange size", "boleh tukar saiz kalau tak muat", "refund policy apa", "how to return an item", "polisi pemulangan", "exchange boleh ke", "what if it doesn't fit", "how do i return an item", "macam mana nak pulangkan barang", "cara nak exchange saiz"],
    "payment_methods": ["what payment methods do you accept", "cod boleh", "pay later boleh", "can i pay later", "boleh bayar ansuran", "do you accept ewallet", "online banking boleh", "cara bayaran apa", "can i pay cash on delivery", "installment ada tak", "boleh bayar nanti"],
    "order_status": ["where is my order", "mana barang saya", "order status", "track my parcel", "bila parcel sampai", "status pesanan saya", "has my order shipped", "dah pos ke barang saya", "check my order", "where is my parcel", "order saya dah sampai mana", "how do i track my order", "cara jejak pesanan", "track my order"],
    "cart_add": ["add this to cart", "add to cart", "masukkan dalam cart", "nak beli yang ni", "i want to buy this", "tambah ke troli", "add 2 to my cart", "saya nak order yang ni", "nak 2 pasang saiz m", "beli satu", "add the red one size m", "i'll take it", "put it in my cart", "how do i order", "how to buy", "macam mana nak order", "cara nak beli", "camne nak order baju ni", "i'd like to buy this baju", "nak beli baju ni macam mana", "can i order this", "boleh order sini tak", "nak order kurta hitam saiz m", "how do i add to cart", "macam mana nak order baju kurung modern", "how to order the kurta", "camne nak beli baju classic ni", "how can i buy the baju kurung", "cara order kurta essential", "where do i buy this dress"],
    "cart_view": ["berapa total", "what's in my cart", "show my cart", "total berapa", "cart saya", "how much is my total", "tengok cart", "jumlah semua berapa", "view cart", "total including shipping", "my cart total"],
    "cart_update": ["change size to l", "tukar saiz kepada m", "change the colour to black", "make it 2", "tukar warna", "remove the kurta", "buang item ni", "change quantity to 3", "nak tukar size", "kurangkan jadi 1", "delete from cart", "update my cart item", "how do i change the size in my cart", "macam mana nak tukar saiz dalam troli", "how to remove an item", "cara buang barang dari cart", "make the quantity three", "nak tukar warna baju dalam troli", "keluarkan barang dari troli"],
    "checkout": ["checkout", "nak checkout", "proceed to checkout", "place order", "buat pesanan", "i want to check out", "ready to order", "go to checkout", "teruskan ke checkout", "nak place order",
                 "order now through chat", "saya nak order sekarang", "can you place the order for me", "confirm my order", "how do i check out", "macam mana nak checkout", "cara buat pesanan", "ok i'm ready, how to place order", "how to place my order"],
    "pay": ["pay now", "nak bayar", "bayar sekarang", "i want to pay", "pay for my order", "bayar guna fpx", "pay with ewallet", "make payment", "buat bayaran", "retry payment", "cuba bayar lagi", "how do i pay", "macam mana nak bayar", "cara bayar pesanan", "how to make payment", "saya nak buat bayaran", "where do i pay"],
    "cancel_payment": ["cancel payment", "batalkan bayaran", "stop the payment", "saya nak hentikan bayaran", "cancel the payment", "i don't want to pay now", "batal payment", "cancel my payment", "how do i cancel the payment", "macam mana nak batalkan bayaran", "can i stop the payment", "saya nak hentikan bayaran", "cancel payment", "tak jadi nak bayar lah", "batal je bayaran tu", "i don't want to pay anymore", "x jadi bayar", "stop payment please"],
    "cancel_order": ["cancel order", "cancel my order", "batalkan pesanan", "nak cancel order", "i want to cancel the order", "batal order saya", "please cancel the order", "tak nak order lagi", "cancel pesanan saya", "how do i cancel my order", "macam mana nak cancel order", "cara batalkan pesanan", "can i cancel order rj-241102-2078", "batalkan pesanan saya", "cancel order"],
    "complaint": ["my parcel is missing", "item missing from my parcel", "barang tak sampai lagi", "i received the wrong item", "barang rosak", "item arrived damaged", "i want a refund", "nak refund", "saya tak puas hati dengan pesanan", "wrong size sent", "parcel hilang", "very disappointed with my order", "order lambat sangat"],
    "contact_staff": ["contact staff", "talk to a human", "nak cakap dengan staff", "customer service", "hubungi staf", "i need a real person", "contact support", "staff tolong", "speak to someone"],
    "recommend": ["recommend something", "suggest a baju for raya", "cadangkan baju", "what should i wear to a wedding", "apa sesuai untuk office", "help me choose", "nak cari baju untuk kenduri", "any suggestion under rm90", "recommend something comfortable", "baju apa sesuai untuk majlis"],
}
INTENT_THRESHOLD = 0.22
_MODEL = {}


def _intent_model():
    if "model" not in _MODEL:
        texts = [t for examples in INTENT_EXAMPLES.values() for t in examples]
        labels = [intent for intent, examples in INTENT_EXAMPLES.items() for _ in examples]
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
        ])
        matrix = features.fit_transform(texts)
        model = LogisticRegression(C=8.0, max_iter=2000, class_weight="balanced", random_state=42)
        model.fit(matrix, labels)
        _MODEL.update(model=model, features=features)
    return _MODEL["features"], _MODEL["model"]


INTENT_RULES = [
    ("payment_methods", r"\b(pay ?later|bayar (nanti|kemudian)|ansuran|instal+ments?|cod|cash on delivery|payment methods?|cara bayaran|atome|bnpl)\b"
                        r"|\b(tng|touch ?n ?go|grabpay|boost|e-?wallet|fpx|online banking|credit card|kad kredit)\b.*\b(boleh|can|accept|ada|terima|support|ok)\b"
                        r"|\b(boleh|can i|do you|ada|accept|terima)\b.*\b(tng|touch ?n ?go|grabpay|boost|e-?wallet|fpx|online banking|credit card|kad kredit)\b"),
    ("cart_view", r"\b(berapa|how much|what'?s)\b.{0,15}\b(total|cart|jumlah)\b|\b(total|jumlah)\b.{0,10}\bberapa\b|\b(view|show|tengok)\b.{0,10}\bcart\b"),
    ("recommend", r"\b(recommend|suggest|cadang|cadangkan|sesuai untuk|what should i wear|help me choose)\b"),
    ("contact_staff", r"\b(staff|staf|human|real person|customer service|khidmat pelanggan)\b"),
    ("return_policy", r"\b(can i|boleh|how (do|to|can)|macam mana|cara|policy|polisi|nak tahu|is there|ada)\b.{0,30}\b(refund|return|pulang\w*|exchange|bayaran balik)\b|\b(refund|return|exchange) policy\b"),
    ("delivery_policy", r"\b(if i order|kalau (saya |i )?order|order (today|hari ni|sekarang)|berapa (lama|hari)|how (long|many days)|shipping fee|caj (pos|penghantaran)|delivery fee|free shipping|pos percuma|bila (boleh )?sampai kalau)\b"),
    ("complaint", r"\b(missing|hilang|tak sampai|not received|tak terima|wrong item|salah hantar|damaged|rosak|koyak|torn|defect|cacat|kotor|stain|tercabut|refund|duit balik|bayaran balik|tak puas hati|kecewa|disappointed|worst|teruk)\b"
                  r"|\b(why|kenapa)\b.{0,25}\b(haven'?t|havent|not|belum|tak|lambat|lama|so long)\b|\b(waited|tunggu)\b.{0,20}\b(long|lama|seminggu|sebulan|dah)\b|\blama\w* sangat\b"),
    ("order_status", r"\b(where'?s|where is|mana)\b.{0,12}\b(order|parcel|barang|pesanan)\b|\b(order|pesanan|parcel)\b.{0,6}\bstatus\b|\bstatus\b.{0,10}\b(order|pesanan|parcel)\b|\btrack"),
    ("delivery_policy", r"\b(shipping fee|caj pos|free shipping|berapa (lama|hari)|how long)\b"),
    ("return_policy", r"\b(return|pulang|pulangkan|exchange|tukar saiz)\b.{0,15}\b(policy|polisi|boleh|can)\b|\breturn policy\b|\bcan i (return|exchange)\b"),
    ("compare", r"\b(vs|versus|compare|comparison|beza|bezanya|perbezaan|difference)\b|\b(which|mana)\b.{0,30}\b(better|lebih (bagus|baik|sesuai))\b"),
    ("catalogue", r"\b(cheapest|termurah|paling murah|most expensive|termahal|paling mahal|best ?sell\w*|paling laris|terlaris|most popular|new arrivals?|terbaru|newest|what do you sell|what (products|items) do you have|apa yang (ada|dijual)|collection apa)\b"),
    ("price", r"\b(harga|price|how much|berapa ringgit)\b"),
    ("product_info", r"\b(basuh|wash|iron|gosok|dry ?clean|mesin basuh|size chart|carta saiz|material|jenis kain|tebal|nipis|jarang|see ?through)\b"),
    ("availability", r"\b(come in|available in|ada (warna|saiz|size)|in stock|stok|what colou?rs|what sizes)\b"),
    ("greet", r"^(hi|hello|hai|helo|hey|assalamualaikum|salam)\b"),
    ("thanks", r"\b(thanks?|thank you|terima kasih|tq)\b"),
    ("bye", r"\b(bye|goodbye|jumpa lagi|dah dulu)\b"),
]
REQUIRED_WORDS = {
    "price": r"\b(harga|price|how much|berapa|ringgit|rm|mahal|cost|murah)\b",
    "cancel_order": r"\b(cancel|batal|batalkan|tak nak order|don't want)\b",
    "cancel_payment": r"\b(cancel|batal|batalkan|tak jadi|stop|don't want)\b",
    "pay": r"\b(pay|bayar|payment|bayaran)\b",
}
# Precise rules for information questions win over the classifier; "how do I order/pay/cancel" is left to the classifier.
SAFETY_RULES = {"payment_methods", "cart_view", "compare", "catalogue", "return_policy", "delivery_policy", "complaint"}


def predict_intent(text):
    """Hybrid intent detector: precise rules for information questions, then Logistic Regression, then keyword rules."""
    lower = text.lower()
    rule = next((intent for intent, pattern in INTENT_RULES if re.search(pattern, lower)), None)
    if rule in SAFETY_RULES:
        return {"intent": rule, "confidence": 1.0, "method": "rule"}
    features, model = _intent_model()
    probabilities = model.predict_proba(features.transform([lower]))[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = str(model.classes_[index])
    # Some intents need their key words; without them the classifier's guess is not trusted.
    required = REQUIRED_WORDS.get(label)
    if required and not re.search(required, lower):
        ranked = [str(model.classes_[i]) for i in np.argsort(probabilities)[::-1]]
        label = next((c for c in ranked if not REQUIRED_WORDS.get(c) or re.search(REQUIRED_WORDS[c], lower)), "unknown")
        confidence = float(probabilities[list(model.classes_).index(label)]) if label != "unknown" else 0.0
    if confidence >= INTENT_THRESHOLD:
        return {"intent": label, "confidence": confidence, "method": "classifier"}
    if rule:
        return {"intent": rule, "confidence": confidence, "method": "rule fallback"}
    return {"intent": "unknown", "confidence": confidence, "method": "classifier"}


# ------------------------------------------------------------------ slots

COLOUR_WORDS = {
    "blue": "blue", "biru": "blue", "navy": "blue", "green": "green", "hijau": "green", "red": "red", "merah": "red",
    "black": "black", "hitam": "black", "beige": "beige", "krim": "beige", "cream": "beige", "gold": "gold",
    "emas": "gold", "pink": "pink", "merah jambu": "pink", "rose": "pink", "burgundy": "burgundy", "maroon": "burgundy",
    "dark": "dark", "gelap": "dark", "warna gelap": "dark", "dark colour": "dark", "dark color": "dark",
    "purple": "purple", "ungu": "purple", "yellow": "yellow", "kuning": "yellow", "white": "white", "putih": "white",
    "grey": "grey", "gray": "grey", "kelabu": "grey", "orange": "orange", "oren": "orange", "brown": "brown", "coklat": "brown",
    "light colour": "light", "light color": "light", "pastel": "light", "cerah": "light", "warna cerah": "light", "soft colour": "light",
}
SIZE_WORDS = {"extra small": "XS", "extra large": "XL", "small": "S", "medium": "M", "large": "L"}
NUMBER_WORDS = {"one": 1, "satu": 1, "two": 2, "dua": 2, "three": 3, "tiga": 3, "four": 4, "empat": 4, "five": 5, "lima": 5}
OCCASIONS = {
    "raya": r"\b(raya|aidilfitri|lebaran|hari raya)\b",
    "wedding": r"\b(wedding|kahwin|kenduri|nikah|sanding|tunang)\b",
    "formal": r"\b(formal|dinner|majlis|event|makan malam|function|ceremony|annual dinner|tahlil|surau|masjid|mosque|prom|gala)\b",
    "office": r"\b(office|ofis|kerja|work|meeting|kantor|pejabat|interview|temuduga|presentation)\b",
    "casual": r"\b(casual|everyday|harian|santai|daily|hangout|jalan|beach|pantai|holiday|cuti|travel|vacation|outing|weekend|shopping|kelas|class|kuliah)\b",
}
COMFORT = {
    "breathable": r"\b(breathable|airy|cool|sejuk)\b|tak (hot|panas)|not hot|tak berbahang|hot weather|cuaca panas",
    "stretch": r"\b(stretch|stretchy|anjal|fitted)\b",
    "loose": r"\b(loose|longgar|relaxed|selesa|comfortable|comfy|santai)\b",
    "flowy": r"\b(flowy|beralun|flowing)\b",
}
NO_PREFERENCE = r"\b(any|anything|tak kisah|no preference|apa-apa|whatever|takpe|semua okay|tak kisah la|mana-mana|no idea|tak tahu|not sure|up to you|ikut awak|you choose)\b"
NO_BUDGET = r"\b(no budget|any price|no limit|unlimited|tak kisah harga|takde bajet|tiada bajet|tak ada bajet|whatever price|money no issue|harga tak kisah)\b"
CHEAP = r"\b(murah|cheap|cheapest|affordable|budget[- ]friendly|jimat|termurah|paling murah|low budget|bajet rendah)\b"
NEGATORS_RE = r"(?:tak|tidak|not|no|bukan|jangan|except|selain|kecuali|avoid|x|tk|tanpa|without|don'?t want|tak nak|taknak)"
MEN_RE = r"\b(husband|suami|men|man|male|lelaki|boyfriend|father|ayah|abah|abang|brother|son|baju melayu|for him|untuk dia \(lelaki\))\b"


def extract_slots(text):
    lower = text.lower()
    slots = {}
    order = ORDER_ID_RE.search(text)
    if order:
        slots["order_id"] = order.group().upper()
    if re.search(r"\bclassic\b|bm-101", lower):
        slots["product_id"] = "BM-101"
    elif re.search(r"\bmodern\b|bm-102", lower):
        slots["product_id"] = "BM-102"
    elif re.search(r"\bkurta\b|bm-103|essential", lower):
        slots["product_id"] = "BM-103"
    for item in shop.PRODUCTS:
        for colour in item["colours"]:
            if colour["name"].lower() in lower or colour["name"].lower().split(" & ")[0] in lower:
                slots["colour_name"] = colour["name"]
    bases, avoid, taken = [], [], []
    for word, base in sorted(COLOUR_WORDS.items(), key=lambda kv: -len(kv[0])):
        for match in re.finditer(r"\b" + re.escape(word) + r"\b", lower):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue  # "merah jambu" already counted, so do not also count "merah"
            taken.append(match.span())
            clause = re.split(r"[,.;!?]|\b(?:but|tapi|maybe|mungkin|or|atau|and|dan|prefer|lebih suka|instead)\b", lower[:match.start()])[-1]
            negated = re.search(r"\b" + NEGATORS_RE + r"\W+(?:\w+\W+){0,1}$", clause)
            target = avoid if negated else bases
            if base not in target:
                target.append(base)
    # Keep mention order: "blue or green" → ["blue", "green"].
    bases.sort(key=lambda b: min((lower.find(w) for w, v in COLOUR_WORDS.items() if v == b and lower.find(w) >= 0), default=0))
    if bases:
        slots["colour_base"] = bases[0]
        slots["colour_bases"] = bases
    if avoid:
        slots["colour_avoid"] = avoid
    size = re.search(r"\b(?:size|saiz|sz)\s*(xs|xl|s|m|l)\b", lower) or re.search(r"(?<![\w-])(XS|XL|S|M|L)(?![\w-])", text)
    if size:
        slots["size"] = size.group(1).upper()
    else:
        word = next((v for k, v in SIZE_WORDS.items() if re.search(r"\b" + k + r"\b", lower)), None)
        if word:
            slots["size"] = word
        elif re.fullmatch(r"\s*(xs|xl|s|m|l)\s*[.!]?\s*", lower):
            slots["size"] = lower.strip(" .!").upper()
    quantity = re.search(r"(?:qty|quantity|kuantiti|jadi|make it|to|kepada|x)\s*(\d{1,2})\b", lower) \
        or re.search(r"\b(\d{1,2})\s*(?:pcs|pieces|pasang|helai|units?|x)\b", lower) \
        or re.search(r"\b(?:add|nak|beli|want|take|order|tambah)\s+(\d{1,2})\b", lower)
    if quantity:
        slots["quantity"] = int(quantity.group(1))
    else:
        word = re.search(r"\b(?:add|nak|beli|want|take|tambah|jadi|make it)\s+(one|satu|two|dua|three|tiga|four|empat|five|lima)\b", lower) \
            or re.search(r"\b(one|satu|two|dua|three|tiga|four|empat|five|lima)\s+(?:pasang|helai|pcs|pieces)\b", lower)
        if word:
            slots["quantity"] = NUMBER_WORDS[word.group(1)]
    span = re.search(r"(?:rm)?\s?(\d{2,4})\s*(?:-|–|to|hingga|sampai|ke)\s*(?:rm)?\s?(\d{2,4})", lower)
    budget = span and re.match(r"()()()(\d+)", span.group(2)) or re.search(r"(?:rm|ringgit)\s?(\d{2,4})|(\d{2,4})\s?(?:ringgit|rm)\b|"
                       r"(?:budget|bajet|under|below|bawah|less than|kurang dari|kurang|max|maximum|within|around|about|sekitar|"
                       r"lebih kurang|tak lebih|not more than|up to|sampai|<)\s*(?:rm)?\s*(\d{2,4})", lower)
    if budget:
        slots["budget"] = int(next(g for g in budget.groups() if g))
    elif re.search(NO_BUDGET, lower):
        slots["budget_any"] = True
    elif re.search(CHEAP, lower):
        slots["budget"] = 80
        slots["budget_cheap"] = True
    if re.search(MEN_RE, lower):
        slots["for_men"] = True
    method = re.search(r"\b(cod|cash on delivery|bayar semasa terima)\b|\b(fpx|online banking|perbankan)\b|\b(e-?wallet|e-?dompet|tng|touch n go|grabpay|boost)\b", lower)
    if method:
        slots["method"] = "cod" if method.group(1) else "fpx" if method.group(2) else "ewallet"
    occasion = next((key for key, pattern in OCCASIONS.items() if re.search(pattern, lower)), None)
    if occasion:
        slots["occasion"] = occasion
    comfort = next((key for key, pattern in COMFORT.items() if re.search(pattern, lower)), None)
    if comfort:
        slots["comfort"] = comfort
    if re.search(NO_PREFERENCE, lower):
        slots["any"] = True
    return slots


def match_colour(product_id, slots):
    """Map an explicit colour name or a basic colour word to one of the product's colours."""
    names = shop.colour_names(product_id)
    if slots.get("colour_name") in names:
        return slots["colour_name"]
    base = slots.get("colour_base")
    if base:
        item = shop.product(product_id)
        for colour in item["colours"]:
            if base in colour["base"]:
                return colour["name"]
    return None


def products_with_colour(base, pool=None):
    pool = pool or [p["id"] for p in shop.PRODUCTS]
    return [pid for pid in pool if any(base in c["base"] for c in shop.product(pid)["colours"])]


# ------------------------------------------------------------------ language templates

T = {
    "greet": ("Hi! 👋 How can I help today? Ask me about our baju, your cart or an order.",
              "Hai! 👋 Apa yang boleh saya bantu? Tanya tentang baju, troli atau pesanan anda.",
              "Hi! 👋 Nak tanya pasal baju, cart atau order? Just tanya je."),
    "ack": ("Okay! Anything else I can help with?", "Baik! Ada apa-apa lagi yang boleh saya bantu?", "Okay! Ada lagi nak tanya?"),
    "thanks": ("You're welcome! Anything else I can help with?", "Sama-sama! Ada apa-apa lagi yang boleh saya bantu?",
               "Sama-sama! Ada lagi nak tanya?"),
    "bye": ("Goodbye! Thanks for shopping with Rojak Wardrobe.", "Jumpa lagi! Terima kasih kerana membeli-belah di Rojak Wardrobe.",
            "Bye! Thanks sebab shopping dengan Rojak Wardrobe."),
    "which_product": ("Which item do you mean?", "Produk mana yang anda maksudkan?", "Yang mana satu you maksudkan?"),
    "which_of": ("Do you mean {options}?", "Adakah anda maksudkan {options}?", "You maksud {options} ke?"),
    "price": ("{name} is RM{price:.2f}, the same price for every colour and size.",
              "Harga {name} ialah RM{price:.2f}, sama untuk semua warna dan saiz.",
              "{name} harga dia RM{price:.2f}, sama untuk semua colour dan size."),
    "colour_yes": ("Yes, {name} comes in {colour}.", "Ya, {name} ada dalam warna {colour}.", "Ya, {name} ada dalam {colour}."),
    "colour_no": ("Sorry, {name} doesn't come in {wanted}.", "Maaf, {name} tiada dalam warna {wanted}.",
                  "Sorry, {name} takde warna {wanted}."),
    "colour_list": ("Colours: {colours}. Sizes: {sizes}.", "Warna: {colours}. Saiz: {sizes}.", "Colours: {colours}. Sizes: {sizes}."),
    "colour_elsewhere": ("{others} comes in {wanted}.", "{others} ada dalam warna {wanted}.", "{others} ada dalam {wanted}."),
    "size_yes": ("Yes, {name} comes in size {size}.", "Ya, {name} ada saiz {size}.", "Ya, {name} ada size {size}."),
    "stock_unknown": ("I can't check live stock from here, so I can't promise a colour or size is in stock right now.",
                      "Saya tidak dapat menyemak stok semasa di sini, jadi saya tidak boleh menjamin warna atau saiz itu ada sekarang.",
                      "I tak boleh check live stock dari sini, so tak dapat confirm warna atau saiz tu ada sekarang."),
    "stock_tip": ("If an item is out of stock after you order, our staff will contact you before shipping.",
                  "Jika barang kehabisan stok selepas anda membuat pesanan, staf kami akan menghubungi anda sebelum penghantaran.",
                  "Kalau stock habis lepas you order, staff kami akan contact you sebelum hantar."),
    "material": ("{name} is made of {material}.", "{name} diperbuat daripada {material}.", "{name} guna {material}."),
    "care": ("Care for {name}: {care}", "Penjagaan {name}: {care}", "Cara jaga {name}: {care}"),
    "size_row": ("Size {size} of {name} measures bust {bust} cm, waist {waist} cm, hip {hip} cm and length {length} cm.",
                 "Saiz {size} {name}: dada {bust} cm, pinggang {waist} cm, pinggul {hip} cm dan panjang {length} cm.",
                 "Size {size} {name}: bust {bust} cm, waist {waist} cm, hip {hip} cm, length {length} cm."),
    "size_chart": ("Size chart for {name} (bust / waist / hip / length, cm): {rows}.",
                   "Carta saiz {name} (dada / pinggang / pinggul / panjang, cm): {rows}.",
                   "Size chart {name} (bust / waist / hip / length, cm): {rows}."),
    "garment_note": ("These are garment measurements, so compare them with a top that fits you well.",
                     "Ini ukuran pakaian, jadi bandingkan dengan baju yang sesuai dengan anda.",
                     "Ini garment measurement, so compare dengan baju yang muat dengan you."),
    "review_note": ("What customers said:", "Kata pelanggan:", "Apa customer kata:"),
    "policy_delivery_q": ("Delivery takes 2–4 working days in West Malaysia and 4–7 in Sabah, Sarawak and Labuan.",
                          "Penghantaran mengambil 2–4 hari bekerja di Semenanjung dan 4–7 hari di Sabah, Sarawak dan Labuan.",
                          "Delivery ambil 2–4 working days di Semenanjung, 4–7 hari untuk Sabah, Sarawak dan Labuan."),
    "policy_refund_q": ("Yes. Return the item within 14 days of delivery (unworn, tags on) and we refund your original payment method within 7 working days after checking it.",
                        "Ya. Pulangkan barang dalam 14 hari selepas diterima (belum dipakai, bertag) dan kami pulangkan wang ke kaedah bayaran asal dalam 7 hari bekerja selepas pemeriksaan.",
                        "Boleh. Return dalam 14 hari lepas terima (belum pakai, tag ada), refund masuk ke payment asal dalam 7 working days lepas kami check."),
    "policy_fee_q": ("Shipping is RM8.00, and free for orders of RM150.00 or more.", "Caj penghantaran RM8.00, dan percuma untuk pesanan RM150.00 ke atas.",
                     "Shipping RM8.00, free kalau order RM150.00 ke atas."),
    "policy_return_q": ("Yes, you can return or exchange within 14 days of delivery if the item is unworn and still has its tags.",
                        "Ya, anda boleh pulang atau tukar dalam 14 hari selepas diterima jika belum dipakai dan masih bertag.",
                        "Boleh, return atau exchange dalam 14 hari lepas terima, asalkan belum pakai dan tag masih ada."),
    "pay_later_no": ("Sorry, pay later and instalments aren't available.", "Maaf, bayar kemudian dan ansuran tidak ditawarkan.",
                     "Sorry, pay later dan ansuran takde."),
    "pay_methods": ("You can pay by cash on delivery (orders up to RM500.00), online banking (FPX) or e-wallet.",
                    "Anda boleh bayar secara tunai semasa terima (pesanan sehingga RM500.00), perbankan dalam talian (FPX) atau e-dompet.",
                    "You boleh bayar guna COD (order sampai RM500.00), online banking (FPX) atau e-wallet."),
    "cod_yes": ("Yes, cash on delivery is available for orders up to RM500.00.", "Ya, bayar semasa terima (COD) ada untuk pesanan sehingga RM500.00.",
                "Boleh, COD ada untuk order sampai RM500.00."),
    "pending_pay_tip": ("An unpaid order stays as Pending payment, and you can pay it any time from My Orders.",
                        "Pesanan yang belum dibayar kekal sebagai Menunggu bayaran dan boleh dibayar bila-bila masa di My Orders.",
                        "Order yang belum bayar akan kekal Pending payment, boleh bayar bila-bila masa kat My Orders."),
    "ask_order": ("Which order do you mean? Pick one below or type its order ID (RJ-…).",
                  "Pesanan yang mana? Pilih di bawah atau taip ID pesanan (RJ-…).",
                  "Order yang mana satu? Pilih kat bawah atau type order ID (RJ-…)."),
    "no_orders": ("I couldn't find any orders yet.", "Saya belum jumpa sebarang pesanan.", "I tak jumpa order lagi."),
    "order_not_found": ("I couldn't find order {order_id}. Please check the ID.", "Saya tidak menjumpai pesanan {order_id}. Sila semak ID itu.",
                        "I tak jumpa order {order_id}. Please check ID tu."),
    "order_status": ("Order {order_id} is {status}.", "Pesanan {order_id}: {status}.", "Order {order_id} sekarang {status}."),
    "order_detail_tracking": ("{items}. Parcel code: {tracking}. Estimated delivery: {eta}.",
                              "{items}. Kod bungkusan: {tracking}. Anggaran sampai: {eta}.",
                              "{items}. Parcel code: {tracking}. ETA: {eta}."),
    "order_detail_pending": ("{items}. Total RM{total:.2f}. Payment: {payment}. It hasn't shipped yet; estimated delivery {eta}.",
                             "{items}. Jumlah RM{total:.2f}. Bayaran: {payment}. Belum dihantar; anggaran sampai {eta}.",
                             "{items}. Total RM{total:.2f}. Payment: {payment}. Belum ship lagi; ETA {eta}."),
    "cart_total": ("Cart total: RM{total:.2f} ({count} item(s), shipping {shipping}).", "Jumlah troli: RM{total:.2f} ({count} barang, penghantaran {shipping}).",
                   "Total cart: RM{total:.2f} ({count} item, shipping {shipping})."),
    "cart_empty": ("Your cart is empty.", "Troli anda kosong.", "Cart you kosong lagi."),
    "cart_lines": ("In your cart: {lines}.", "Dalam troli: {lines}.", "Dalam cart: {lines}."),
    "free": ("free", "percuma", "free"),
    "checkout_go": ("Your cart total is RM{total:.2f}.", "Jumlah troli anda RM{total:.2f}.", "Total cart RM{total:.2f}."),
    "choose_and_add": ("Choose size · {name}", "Pilih saiz · {name}", "Pilih size · {name}"),
    "pay_here": ("Order {order_id} is waiting for payment of RM{total:.2f}.", "Pesanan {order_id} menunggu bayaran RM{total:.2f}.",
                 "Order {order_id} tengah tunggu payment RM{total:.2f}."),
    "cancel_here": ("Order {order_id} hasn't shipped, so it can still be cancelled.", "Pesanan {order_id} belum dihantar, jadi masih boleh dibatalkan.",
                    "Order {order_id} belum ship, so masih boleh cancel."),
    "pay_page": ("Payment page", "Halaman bayaran", "Payment page"),
    "my_orders": ("My Orders", "Pesanan Saya", "My Orders"),
    "no_pending_payment": ("You don't have an order waiting for payment.", "Anda tiada pesanan yang menunggu bayaran.",
                           "You takde order yang tunggu payment."),
    "paid": ("Payment received. Order {order_id} is now Paid.", "Bayaran diterima. Pesanan {order_id} kini Telah dibayar.",
             "Payment dah masuk. Order {order_id} sekarang Paid."),
    "not_cancellable": ("Order {order_id} is {status}, so it can no longer be cancelled.", "Pesanan {order_id} {status}, jadi ia tidak boleh dibatalkan lagi.",
                        "Order {order_id} dah {status}, so tak boleh cancel lagi."),
    "already_cancelled": ("Order {order_id} is already cancelled.", "Pesanan {order_id} sudah dibatalkan.", "Order {order_id} memang dah cancel."),
    "not_pending": ("Order {order_id} is {status}, so there is no payment to change.", "Pesanan {order_id} {status}, jadi tiada bayaran untuk diubah.",
                    "Order {order_id} dah {status}, so takde payment nak ubah."),
    "nothing_changed": ("Okay, I haven't changed anything.", "Baik, saya tidak mengubah apa-apa.", "Okay, I tak ubah apa-apa."),
    "complaint_missing": ("I'm sorry your item hasn't arrived or is missing. That's frustrating, and our staff can trace it for you.",
                          "Maaf, barang anda belum sampai atau hilang. Kami faham ini mengecewakan, dan staf kami boleh menjejakinya untuk anda.",
                          "Sorry barang you belum sampai atau hilang. Memang frustrating, staff kami boleh trace untuk you."),
    "complaint_damaged": ("I'm sorry your item arrived damaged or wrong. Faulty or wrong items are returned or replaced at our cost.",
                          "Maaf, barang anda sampai dalam keadaan rosak atau salah. Barang rosak atau salah akan dipulangkan atau diganti atas kos kami.",
                          "Sorry barang sampai rosak atau salah. Item macam ni kami tukar atau return atas kos kami."),
    "complaint_refund": ("I understand you'd like a refund. Refunds go to your original payment method within 7 working days after we receive and check the item.",
                         "Saya faham anda mahukan bayaran balik. Bayaran balik dibuat dalam 7 hari bekerja selepas kami menerima dan memeriksa barang.",
                         "Faham, you nak refund. Refund masuk dalam 7 working days lepas kami terima dan check barang."),
    "complaint_late": ("I'm sorry your order is taking longer than expected.", "Maaf, pesanan anda mengambil masa lebih lama daripada dijangka.",
                       "Sorry order you lambat sikit dari jangkaan."),
    "complaint_general": ("I'm sorry about this. Let me get our staff to help.", "Maaf atas kesulitan ini. Biar staf kami bantu anda.",
                          "Sorry pasal ni. Biar staff kami tolong you."),
    "staff_offer": ("Tap Contact staff and include a photo or details if you can; our team replies Monday to Saturday, 9am–6pm.",
                    "Tekan Hubungi staf dan sertakan butiran; pasukan kami membalas Isnin hingga Sabtu, 9 pagi–6 petang.",
                    "Tekan Contact staff dan bagi details; team kami reply Isnin–Sabtu, 9am–6pm."),
    "staff": ("Sure, I'll connect you with our staff. Tap Contact staff and leave your message.",
              "Baik, saya akan sambungkan anda dengan staf kami. Tekan Hubungi staf dan tinggalkan mesej.",
              "Okay, I sambungkan dengan staff. Tekan Contact staff dan tinggal mesej."),
    "rec_occasion": ("Happy to help you choose! What's the occasion?", "Saya boleh bantu pilih! Untuk majlis apa?",
                     "Boleh, I tolong pilih! Untuk occasion apa?"),
    "rec_colour": ("Any colour you prefer?", "Ada warna pilihan?", "Ada colour yang you suka?"),
    "rec_budget": ("What's your budget?", "Berapa bajet anda?", "Budget you berapa?"),
    "rec_comfort": ("What matters most for comfort?", "Apa yang paling penting untuk keselesaan?", "Comfort macam mana you nak?"),
    "rec_men": ("Our collection is women's Baju Kurung and kurta only, so I can't recommend something for men.",
                "Koleksi kami hanya Baju Kurung dan kurta wanita, jadi saya tidak dapat mencadangkan pakaian lelaki.",
                "Collection kami untuk wanita je (Baju Kurung dan kurta), so tak dapat suggest untuk lelaki."),
    "rec_men_detail": ("If it's a gift for a woman, tell me the occasion and I'll suggest one.", "Jika ia hadiah untuk wanita, beritahu majlisnya dan saya akan cadangkan.",
                       "Kalau hadiah untuk perempuan, bagitahu occasion dan I suggest."),
    "rec_updated": ("Got it, changed to {what}.", "Baik, ditukar kepada {what}.", "Okay, tukar ke {what}."),
    "rec_no_colour": ("We don't carry {colours} at the moment.", "Kami tiada warna {colours} buat masa ini.", "Kami takde {colours} buat masa ni."),
    "rec_low_budget": ("Our lowest price is RM{cheapest:.2f}, so nothing fits a RM{budget} budget. The closest is {name} in {colour} (RM{price:.2f}).",
                       "Harga terendah kami RM{cheapest:.2f}, jadi tiada yang muat bajet RM{budget}. Yang paling hampir ialah {name} warna {colour} (RM{price:.2f}).",
                       "Harga paling rendah RM{cheapest:.2f}, so takde yang dalam bajet RM{budget}. Paling dekat {name} warna {colour} (RM{price:.2f})."),
    "rec_why": ("Here's why I suggested {name}:", "Sebab saya cadangkan {name}:", "Sebab I suggest {name}:"),
    "rec_why_none": ("It was the closest overall match to your answers.", "Ia paling hampir dengan jawapan anda secara keseluruhan.", "Dia yang paling dekat dengan jawapan you."),
    "rec_other": ("The other option is {name} in {colour} (RM{price:.2f}).", "Pilihan lain ialah {name} warna {colour} (RM{price:.2f}).", "Option lain: {name} warna {colour} (RM{price:.2f})."),
    "rec_help": ("Help me choose", "Bantu saya pilih", "Tolong pilihkan"),
    "rec_stopped": ("Okay, I've stopped. What else can I help with?", "Baik, saya berhenti. Ada apa lagi yang boleh saya bantu?", "Okay, stop dulu. Ada apa lagi I boleh tolong?"),
    "compare": ("Here's how they compare:", "Ini perbandingannya:", "Ni perbandingan dia:"),
    "cat_cheapest": ("Our most affordable piece is {name} at RM{price:.2f}.", "Pilihan paling murah ialah {name} pada RM{price:.2f}.", "Paling murah {name}, RM{price:.2f}."),
    "cat_expensive": ("Our highest-priced piece is {name} at RM{price:.2f}.", "Harga tertinggi ialah {name} pada RM{price:.2f}.", "Paling mahal {name}, RM{price:.2f}."),
    "cat_new": ("Our newest arrival is {name} (RM{price:.2f}).", "Koleksi terbaru kami ialah {name} (RM{price:.2f}).", "Yang paling baru {name} (RM{price:.2f})."),
    "cat_best": ("Our bestseller is {name} (RM{price:.2f}).", "Paling laris ialah {name} (RM{price:.2f}).", "Bestseller kami {name} (RM{price:.2f})."),
    "cat_all": ("We have: {items}.", "Koleksi kami: {items}.", "Kami ada: {items}."),
    "cat_note": ("Each comes in three colours and sizes XS–XL. Ask me to recommend one for your occasion.",
                 "Setiap satu ada tiga warna dan saiz XS–XL. Minta saya cadangkan mengikut majlis anda.",
                 "Setiap satu ada 3 warna dan size XS–XL. Nak I suggest ikut occasion?"),
    "rec_resume": ("Back to choosing:", "Kembali kepada pilihan anda:", "Okay, sambung pilih:"),
    "rec_retry": ("Sorry, I didn't catch that.", "Maaf, saya kurang faham.", "Sorry, I tak berapa faham."),
    "rec_result": ("I'd suggest {name} in {colour} (RM{price:.2f}).", "Saya cadangkan {name} warna {colour} (RM{price:.2f}).",
                   "I suggest {name} warna {colour} (RM{price:.2f})."),
    "rec_none": ("None of our items match every preference. The closest is {name} (RM{price:.2f}).",
                 "Tiada produk yang menepati semua pilihan. Yang paling hampir ialah {name} (RM{price:.2f}).",
                 "Takde yang match semua. Yang paling dekat {name} (RM{price:.2f})."),
    "rec_also": ("Also worth a look: {name} (RM{price:.2f}).", "Boleh juga lihat: {name} (RM{price:.2f}).", "Boleh tengok juga: {name} (RM{price:.2f})."),
    "clarify": ("I want to get this right. Are you asking about a product (fabric, size, colour) or about your cart or an order?",
                "Saya mahu pastikan jawapan tepat. Anda bertanya tentang produk (kain, saiz, warna) atau troli/pesanan anda?",
                "Nak confirm dulu: you tanya pasal product (kain, size, colour) atau cart/order?"),
    "unhelpful_staff": ("I'm sorry I couldn't sort this out. You can contact our staff for help.",
                        "Maaf saya tidak dapat membantu sepenuhnya. Anda boleh menghubungi staf kami.",
                        "Sorry tak dapat settle. You boleh contact staff kami."),
    "typo": ("Did you mean “{word}”?", "Adakah maksud anda “{word}”?", "You maksud “{word}” ke?"),
    "typo_two": ("Did you mean “{first}” or “{second}”?", "Maksud anda “{first}” atau “{second}”?", "You maksud “{first}” ke “{second}”?"),
    "typo_yes": ("Yes, {word}", "Ya, {word}", "Ya, {word}"),
    "edit_question": ("Edit question", "Edit soalan", "Edit soalan"),
    "view_cart": ("View cart", "Lihat troli", "View cart"),
    "go_checkout": ("Checkout", "Checkout", "Checkout"),
    "view_order": ("View order", "Lihat pesanan", "View order"),
    "pay_now": ("Pay now", "Bayar sekarang", "Pay now"),
    "contact_staff": ("Contact staff", "Hubungi staf", "Contact staff"),
    "no_pref": ("No preference", "Tak kisah", "Tak kisah"),
}
LANG_INDEX = {"en": 0, "ms": 1, "rojak": 2}
OCCASION_LABELS = {"raya": ("Hari Raya", "Hari Raya"), "wedding": ("Wedding / kenduri", "Kenduri / kahwin"),
                   "formal": ("Formal / dinner", "Majlis rasmi"), "office": ("Office", "Pejabat"), "casual": ("Everyday", "Harian")}
COMFORT_LABELS = {"breathable": ("Cool & breathable", "Sejuk & tak panas"), "loose": ("Loose & relaxed", "Longgar & selesa"),
                  "stretch": ("Some stretch", "Sedikit anjal"), "flowy": ("Light & flowy", "Ringan & beralun")}
STATUS_NAMES = {"Pending payment": ("pending payment", "menunggu bayaran", "pending payment"), "Paid": ("paid", "telah dibayar", "paid"),
                "Confirmed": ("confirmed (cash on delivery)", "disahkan (bayar semasa terima)", "confirmed (COD)"),
                "In transit": ("in transit", "dalam perjalanan", "in transit"), "Shipped": ("shipped", "telah dihantar", "shipped"),
                "Delivered": ("delivered", "telah sampai", "delivered"), "Cancelled": ("cancelled", "telah dibatalkan", "cancelled")}


STOP_RE = re.compile(r"\s*(cancel|stop|batal|tak jadi|never ?mind|nevermind|takpe|tak payah|forget it|quit|exit|dah la|sudah)\s*[.!]*\s*", re.I)
RESTART_RE = re.compile(r"\b(start over|restart|start again|mula semula|mula balik|ulang semula|reset)\b", re.I)
SIDE_QUESTIONS = {"price", "availability", "product_info", "delivery_policy", "return_policy", "payment_methods", "compare", "catalogue"}


def lower_first(text):
    return text[:1].lower() + text[1:] if text[:2].isupper() is False else text


def say(key, lang, **values):
    text = T[key][LANG_INDEX.get(lang, 0)]
    return text.format(**values) if values else text


def ui(lang):
    return 1 if lang == "ms" else 0


def facts_lang(lang):
    return "ms" if lang == "ms" else "en"


def status_name(status, lang):
    return STATUS_NAMES.get(status, (status.lower(),) * 3)[LANG_INDEX.get(lang, 0)]


def action_send(label, text):
    return {"type": "send", "label": label, "text": text}


def reply(text, kind, details="", evidence=None, actions=None, refresh=None, **extra):
    return {"reply": text, "details": details, "evidence": evidence or [], "type": kind,
            "actions": actions or [], "refresh": refresh or [], **extra}


def staff_action(lang, category="other", order_id=None):
    return {"type": "staff", "label": say("contact_staff", lang), "category": category, "order_id": order_id}


# ------------------------------------------------------------------ dialogue

class Turn:
    """Everything a handler needs about one customer message."""

    def __init__(self, text, norm, lang, slots, state, customer_id, context, reviews):
        self.text, self.norm, self.lang, self.slots = text, norm, lang, slots
        self.state, self.customer_id, self.context, self.reviews = state, customer_id, context, reviews
        self.lower = norm["normalised"].lower()
        self.pending = None  # the question asked in the previous turn, if this message answers it
        self.side_question = False


YES_RE = re.compile(r"^\s*(ya|yes|y|yup|yep|ok|okay|sure|confirm|confirmed|boleh|betul|teruskan|proceed|go ahead|setuju|sila)\b", re.I)
NO_RE = re.compile(r"^\s*(no|nope|tidak|tak|jangan|tak jadi|keep it|nevermind|never mind|tak payah|takpe|kekalkan)\b", re.I)
FOLLOW_UP_RE = re.compile(r"^\s*(what about|how about|and the|and in|camne dengan|macam mana dengan|kalau|yang|the)\b|\b(one|yang tu|yang ni)\s*\??$", re.I)


def resolve_product(turn, allow_colour_lookup=True):
    """Coreference: explicit name > colour among focused/listed items > item in focus."""
    slots, state = turn.slots, turn.state
    if slots.get("product_id"):
        return slots["product_id"], []
    focus = state.get("product_id")
    base = slots.get("colour_base")
    if slots.get("colour_name"):
        owners = [p["id"] for p in shop.PRODUCTS if slots["colour_name"] in shop.colour_names(p["id"])]
        if owners:
            return owners[0], []
    if base and allow_colour_lookup:
        if focus and products_with_colour(base, [focus]):
            return focus, []
        listed = [pid for pid in state.get("listed", []) if pid != focus]
        for pool in (listed, None):
            matches = products_with_colour(base, pool)
            if len(matches) == 1:
                return matches[0], []
            if len(matches) > 1:
                if focus and FOLLOW_UP_RE.search(turn.text) is None and pool is None:
                    return focus, []
                return None, matches
    return focus, []


def _product_choice(turn, intent, options=None):
    options = options or [p["id"] for p in shop.PRODUCTS]
    turn.state["pending"] = {"type": "slot", "slot": "product", "intent": intent, "question": turn.text, "data": dict(turn.slots)}
    labels = []
    for pid in options:
        item = shop.product(pid)
        colour = match_colour(pid, turn.slots)
        labels.append(f"{item['name']}" + (f" ({colour})" if colour else ""))
    text = say("which_of", turn.lang, options=" / ".join(labels)) if len(options) < len(shop.PRODUCTS) else say("which_product", turn.lang)
    actions = [action_send(label, shop.product(pid)["name"]) for pid, label in zip(options, labels)]
    return reply(text, "clarify_product", actions=actions)


def _set_focus(state, product_id, colour=None):
    if product_id:
        if state.get("product_id") != product_id:
            state.pop("colour", None)
        state["product_id"] = product_id
    if colour:
        state["colour"] = colour


def handle_price(turn):
    pid, options = resolve_product(turn)
    if not pid or options:
        return _product_choice(turn, "price", options or None)
    item = shop.product(pid)
    _set_focus(turn.state, pid, match_colour(pid, turn.slots))
    return reply(say("price", turn.lang, name=item["name"], price=item["price"]), "catalogue_price")


def handle_availability(turn):
    pid, options = resolve_product(turn, allow_colour_lookup=False)
    if not pid:
        return _product_choice(turn, "availability", options or None)
    item = shop.product(pid)
    lang = turn.lang
    names = shop.colour_names(pid)
    details = say("colour_list", lang, colours=", ".join(names), sizes=", ".join(item["sizes"]))
    asks_stock = re.search(r"\b(stock|stok|habis|sold out|available now)\b", turn.lower)
    if turn.slots.get("colour_base") or turn.slots.get("colour_name"):
        colour = match_colour(pid, turn.slots)
        wanted = turn.slots.get("colour_name") or turn.slots.get("colour_base")
        if colour:
            _set_focus(turn.state, pid, colour)
            answer = say("colour_yes", lang, name=item["name"], colour=colour)
        else:
            answer = say("colour_no", lang, name=item["name"], wanted=wanted)
            others = products_with_colour(turn.slots.get("colour_base", ""), None) if turn.slots.get("colour_base") else []
            if others:
                details = say("colour_elsewhere", lang, others=", ".join(shop.product(o)["name"] for o in others), wanted=wanted) + " " + details
        _set_focus(turn.state, pid)
    elif turn.slots.get("size"):
        _set_focus(turn.state, pid)
        answer = say("size_yes", lang, name=item["name"], size=turn.slots["size"])
    else:
        _set_focus(turn.state, pid)
        answer = details
        details = ""
    if asks_stock or turn.slots.get("size"):
        details = (details + " " + say("stock_unknown", lang) + " " + say("stock_tip", lang)).strip()
    return reply(answer, "catalogue", details=details)


FACT_TOPICS = [
    ("care", r"\b(wash|washing|basuh|iron|gosok|dry ?clean|jaga|care|seterika|machine)\b"),
    ("stock", r"\b(stock|stok|sold out|habis)\b"),
    ("size", r"\b(size chart|carta saiz|measurement|ukuran|size|saiz|fit|muat|ngam|ketat|longgar|labuh|bust|pinggang|waist)\b"),
    ("comfort", r"\b(hot|panas|comfortable|comfy|selesa|breathable|sejuk|cool|rimas|berbahang|itchy|gatal)\b"),
    ("material", r"\b(material|fabric|kain|made of|jenis kain|cotton|linen|crepe|satin)\b"),
]


def handle_product_info(turn):
    topic = next((name for name, pattern in FACT_TOPICS if re.search(pattern, turn.lower)), None)
    pid, options = resolve_product(turn)
    if (topic in ("care", "material", "size", "comfort") and not pid) or options:
        return _product_choice(turn, "product_info", options or None)
    lang, flang = turn.lang, facts_lang(turn.lang)
    if pid:
        _set_focus(turn.state, pid, match_colour(pid, turn.slots))
    if topic == "stock":
        return reply(say("stock_unknown", lang), "uncertain", details=say("stock_tip", lang), actions=[staff_action(lang)])
    if not pid:
        return turn.reviews(turn)
    item, info = shop.product(pid), shop.product_facts(pid)
    if topic == "care":
        return reply(say("care", lang, name=item["name"], care=info["care"][flang]), "shop_fact", source="shop")
    material = lower_first(info["material"][flang])
    if topic == "material":
        return reply(say("material", lang, name=item["name"], material=material), "shop_fact",
                     details=info["comfort_note"][flang], source="shop")
    if topic in ("size", "comfort"):
        if topic == "size":
            size = turn.slots.get("size") or turn.state.get("size")
            chart = info["size_chart"]
            if size in chart:
                turn.state["size"] = size
                answer = say("size_row", lang, size=size, name=item["name"], **chart[size])
            else:
                rows = "; ".join(f"{s} {v['bust']}/{v['waist']}/{v['hip']}/{v['length']}" for s, v in chart.items())
                answer = say("size_chart", lang, name=item["name"], rows=rows)
            details = info["fit_note"][flang] + " " + say("garment_note", lang)
        else:
            answer = info["comfort_note"][flang]
            details = say("material", lang, name=item["name"], material=material)
        evidence_result = turn.reviews(turn)
        result = reply(answer, "shop_fact", details=details, source="shop")
        if evidence_result.get("type") == "reviews":
            result["details"] = f"{details} {say('review_note', lang)} {evidence_result['reply']}".strip()
            result["evidence"] = evidence_result.get("evidence", [])
            result["evidence_note"] = evidence_result.get("evidence_note")
        return result
    return turn.reviews(turn)


def handle_delivery_policy(turn):
    lang, flang = turn.lang, facts_lang(turn.lang)
    asks_fee = re.search(r"\b(fee|caj|charge|cost|kos|free|percuma|berapa ringgit|rm)\b", turn.lower)
    asks_time = re.search(r"\b(how long|berapa (lama|hari)|bila|when|days?|hari|sampai|arrive)\b", turn.lower)
    if asks_fee and not asks_time:
        answer, details = say("policy_fee_q", lang), say("policy_delivery_q", lang)
    elif asks_time and not asks_fee:
        answer, details = say("policy_delivery_q", lang), say("policy_fee_q", lang)
    else:
        answer, details = say("policy_delivery_q", lang), shop.facts()["policies"]["delivery"][flang]
    return reply(answer, "policy", details=details, source="shop")


def handle_return_policy(turn):
    flang = facts_lang(turn.lang)
    if re.search(r"\b(how|macam mana|camne|cara|steps|langkah|process|proses)\b", turn.lower):
        return guide(turn, "return", actions=[staff_action(turn.lang, "refund", turn.state.get("order_id"))])
    key = "policy_refund_q" if re.search(r"\b(refund|bayaran balik|duit balik|money back)\b", turn.lower) else "policy_return_q"
    return reply(say(key, turn.lang), "policy", details=shop.facts()["policies"]["returns"][flang], source="shop")


def handle_payment_methods(turn):
    lang = turn.lang
    if re.search(r"\b(later|nanti|kemudian|ansuran|instal+ments?|bnpl|atome|split)\b", turn.lower):
        return reply(say("pay_later_no", lang), "policy", details=say("pay_methods", lang) + " " + say("pending_pay_tip", lang), source="shop")
    if re.search(r"\b(cod|cash on delivery|bayar semasa terima|cash)\b", turn.lower):
        return reply(say("cod_yes", lang), "payment_policy", details=say("pay_methods", lang), source="shop")
    return reply(say("pay_methods", lang), "payment_policy", details=say("pay_later_no", lang), source="shop")


def _order_items_text(order):
    return ", ".join(f"{i['quantity']} × {i['name']} ({i['colour']}, {i['size']})" for i in order["items"])


def _find_order(turn, intent, want=None):
    """Use the order ID in the message, the attached order, the order in focus, or the only matching order."""
    order_id = turn.slots.get("order_id") or (turn.context.get("id") if turn.context.get("kind") == "order" else None) \
        or turn.state.get("order_id")
    if order_id:
        order = shop.get_order(order_id, turn.customer_id)
        if order is None:
            return None, reply(say("order_not_found", turn.lang, order_id=order_id), "order_prompt")
        turn.state["order_id"] = order["id"]
        return order, None
    orders = shop.orders_for(turn.customer_id)
    if want:
        orders = [o for o in orders if want(o)]
    own = [o for o in orders if not o["is_sample"]]
    if len(own) == 1 and (want or len(orders) == 1):
        turn.state["order_id"] = own[0]["id"]
        return own[0], None
    if len(orders) == 1:
        turn.state["order_id"] = orders[0]["id"]
        return orders[0], None
    if not orders:
        text = say("no_pending_payment", turn.lang) if intent in ("pay", "cancel_payment") else say("no_orders", turn.lang)
        return None, reply(text, "order_prompt")
    turn.state["pending"] = {"type": "slot", "slot": "order", "intent": intent, "question": turn.text, "data": dict(turn.slots)}
    actions = [action_send(f"{o['id']} · {o['product']}", o["id"]) for o in orders[:5]]
    track = shop.facts()["guides"]["track"][facts_lang(turn.lang)]
    return None, reply(say("ask_order", turn.lang), "order_prompt", actions=actions,
                       details=track["title"] + "\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(track["steps"], 1)))


def _order_actions(order, lang):
    actions = [{"type": "page", "page": "order", "order_id": order["id"], "label": say("view_order", lang)}]
    if order["can_pay"]:
        actions.append({"type": "page", "page": "payment", "order_id": order["id"], "label": say("pay_now", lang)})
    return actions


def handle_order_status(turn):
    order, prompt = _find_order(turn, "order_status")
    if prompt:
        return prompt
    lang = turn.lang
    answer = say("order_status", lang, order_id=order["id"], status=status_name(order["status"], lang))
    payment = order["payment_status"]
    if order["tracking"]:
        details = say("order_detail_tracking", lang, items=_order_items_text(order), tracking=order["tracking"], eta=order["eta"])
    else:
        details = say("order_detail_pending", lang, items=_order_items_text(order), total=order["total"], payment=payment, eta=order["eta"] or "—")
    return reply(answer, "order", details=details, actions=_order_actions(order, lang), order_id=order["id"])


def _cart_summary(customer_id, lang):
    current = shop.cart(customer_id)
    shipping = say("free", lang) if current["shipping"] == 0 else f"RM{current['shipping']:.2f}"
    return current, say("cart_total", lang, total=current["total"], count=current["item_count"], shipping=shipping)


# Buying, changing the cart, paying and cancelling are done on the website. The chatbot answers these
# requests with a short how-to guide (data/shop_facts.json → "guides") and a button to the right page,
# adding one line of real data only where it is simple (e.g. whether a given order can still be cancelled).

def guide(turn, key, kind="guide", lead=None, actions=None):
    data = shop.facts()["guides"][key][facts_lang(turn.lang)]
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(data["steps"], 1))
    return reply(((lead + " ") if lead else "") + data["title"], kind, details=steps, actions=actions or [], source="shop")


def _product_button(product_id, colour, lang):
    item = shop.product(product_id)
    return {"type": "product", "product_id": product_id, "colour": colour, "label": say("choose_and_add", lang, name=item["name"])}


def _own_orders(turn, status=None):
    return [o for o in shop.orders_for(turn.customer_id) if not o["is_sample"] and (status is None or o["status"] == status)]


def handle_cart_add(turn):
    lang = turn.lang
    pid = turn.slots.get("product_id") or (turn.context.get("id") if turn.context.get("kind") == "product" else None) or turn.state.get("product_id")
    actions = []
    if pid and shop.product(pid):
        colour = match_colour(pid, turn.slots) or (turn.state.get("colour") if turn.state.get("product_id") == pid else None)
        _set_focus(turn.state, pid, colour)
        actions.append(_product_button(pid, colour, lang))
    if shop.cart(turn.customer_id)["items"]:
        actions.append({"type": "page", "page": "cart", "label": say("view_cart", lang)})
    return guide(turn, "order", actions=actions)


def handle_checkout(turn):
    lang = turn.lang
    current = shop.cart(turn.customer_id)
    if not current["items"]:
        return guide(turn, "order", lead=say("cart_empty", lang))
    return guide(turn, "order", lead=say("checkout_go", lang, total=current["total"]),
                 actions=[{"type": "page", "page": "checkout", "label": say("go_checkout", lang)}])


def handle_cart_update(turn):
    return guide(turn, "cart", actions=[{"type": "page", "page": "cart", "label": say("view_cart", turn.lang)}])


def handle_cart_view(turn):
    lang = turn.lang
    current, total = _cart_summary(turn.customer_id, lang)
    if not current["items"]:
        return reply(say("cart_empty", lang), "cart")
    lines = "; ".join(f"{l['quantity']} × {l['name']} ({l['colour']}, {l['size']}) RM{l['line_total']:.2f}" for l in current["items"])
    return reply(total, "cart", details=say("cart_lines", lang, lines=lines),
                 actions=[{"type": "page", "page": "cart", "label": say("view_cart", lang)},
                          {"type": "page", "page": "checkout", "label": say("go_checkout", lang)}])


def handle_pay(turn):
    lang = turn.lang
    waiting = _own_orders(turn, shop.PENDING_PAYMENT)
    actions = [{"type": "page", "page": "payment", "order_id": o["id"], "label": f"{say('pay_now', lang)} · {o['id']}"} for o in waiting[:3]]
    lead = say("pay_here", lang, order_id=waiting[0]["id"], total=waiting[0]["total"]) if len(waiting) == 1 else None
    return guide(turn, "pay", lead=lead, actions=actions or [{"type": "page", "page": "orders", "label": say("my_orders", lang)}])


def handle_cancel_payment(turn):
    lang = turn.lang
    waiting = _own_orders(turn, shop.PENDING_PAYMENT)
    actions = [{"type": "page", "page": "payment", "order_id": o["id"], "label": f"{say('pay_page', lang)} · {o['id']}"} for o in waiting[:3]]
    return guide(turn, "cancel_payment", actions=actions or [{"type": "page", "page": "orders", "label": say("my_orders", lang)}])


def handle_cancel_order(turn):
    lang = turn.lang
    order_id = turn.slots.get("order_id") or (turn.context.get("id") if turn.context.get("kind") == "order" else None)
    order = shop.get_order(order_id, turn.customer_id) if order_id else None
    if order_id and order is None:
        return reply(say("order_not_found", lang, order_id=order_id), "order_prompt")
    if order is None:
        return guide(turn, "cancel_order", actions=[{"type": "page", "page": "orders", "label": say("my_orders", lang)}])
    turn.state["order_id"] = order["id"]
    if order["status"] == shop.CANCELLED:
        lead = say("already_cancelled", lang, order_id=order["id"])
    elif order["can_cancel"]:
        lead = say("cancel_here", lang, order_id=order["id"])
    else:
        lead = say("not_cancellable", lang, order_id=order["id"], status=status_name(order["status"], lang))
    actions = [{"type": "page", "page": "order", "order_id": order["id"], "label": say("view_order", lang)}]
    if not order["can_cancel"] and order["status"] != shop.CANCELLED:
        actions.append(staff_action(lang, "refund", order["id"]))
    return guide(turn, "cancel_order", lead=lead, actions=actions)


def run_confirmed(pending, turn):
    """No chat action changes an order any more; kept so older saved sessions resolve safely."""
    return reply(say("nothing_changed", turn.lang), "social")


def handle_complaint(turn):
    lang, lower = turn.lang, turn.lower
    order_related = re.search(r"\b(order|pesanan|parcel|bungkusan|barang|item|received|terima|sampai|deliver\w*|courier|refund|duit|tunggu|wait\w*|lama\w*|lambat)\b", lower)
    if not order_related and turn.reviews is not None and re.search(r"\b(stitch\w*|jahit\w*|fabric|kain|material|colou?r|warna|size|saiz|quality|kualiti)\b", lower):
        return None  # a product-quality complaint is answered from the reviews
    waiting = re.search(r"\b(late|lambat|delay\w*|lewat|lama|so long|waited|waiting|tunggu|seminggu|sebulan|haven'?t (arrive|receive|deliver)\w*|havent|belum sampai|not (yet )?(arrived|received|delivered))\b", re.sub(r"([a-z])\1{2,}", r"\1", lower))
    if re.search(r"\b(missing|hilang|kurang)\b", lower):
        key, category = "complaint_missing", "missing_item"
    elif waiting:
        key, category = "complaint_late", "delivery"
    elif re.search(r"\b(tak sampai|tak terima|not received)\b", lower):
        key, category = "complaint_missing", "missing_item"
    elif re.search(r"\b(damaged|rosak|koyak|torn|defect|cacat|kotor|stain|tercabut|wrong|salah)\b", lower):
        key, category = "complaint_damaged", "damaged"
    elif re.search(r"\b(refund|duit balik|bayaran balik|money back)\b", lower):
        key, category = "complaint_refund", "refund"
    else:
        key, category = "complaint_general", "other"
    order_id = turn.slots.get("order_id") or (turn.context.get("id") if turn.context.get("kind") == "order" else None) or turn.state.get("order_id")
    details = say("staff_offer", lang)
    if category == "refund":
        details = shop.facts()["policies"]["returns"][facts_lang(lang)] + " " + details
    if category == "delivery":
        details = say("policy_delivery_q", lang) + " " + details
        if not order_id:
            own = [o for o in shop.orders_for(turn.customer_id) if not o["is_sample"] and o["status"] not in ("Delivered", shop.CANCELLED)]
            if len(own) == 1:
                order_id = own[0]["id"]
    if order_id:
        order = shop.get_order(order_id, turn.customer_id)
        if order:
            details = say("order_status", lang, order_id=order["id"], status=status_name(order["status"], lang)) + " " + details
    return reply(say(key, lang), "complaint", details=details, actions=[staff_action(lang, category, order_id)], empathetic=True)


def handle_contact_staff(turn):
    order_id = turn.slots.get("order_id") or turn.state.get("order_id")
    return reply(say("staff", turn.lang), "staff", details=shop.facts()["policies"]["contact"][facts_lang(turn.lang)],
                 actions=[staff_action(turn.lang, "other", order_id)])


REC_SLOTS = ("occasion", "colour", "budget", "comfort")


COLOUR_NAMES = {"blue": ("blue", "biru"), "green": ("green", "hijau"), "red": ("red", "merah"), "black": ("black", "hitam"),
                "beige": ("beige", "krim"), "gold": ("gold", "emas"), "pink": ("pink", "merah jambu"), "burgundy": ("burgundy", "maroon"),
                "dark": ("dark colours", "warna gelap"), "light": ("light colours", "warna cerah"), "purple": ("purple", "ungu"),
                "yellow": ("yellow", "kuning"), "white": ("white", "putih"), "grey": ("grey", "kelabu"), "orange": ("orange", "oren"),
                "brown": ("brown", "coklat")}


def colour_word(base, lang):
    return COLOUR_NAMES.get(base, (base, base))[ui(lang)]


def _rec_question(turn, rec, missing, prefix=""):
    lang = turn.lang
    turn.state["pending"] = {"type": "slot", "slot": missing, "intent": "recommend", "question": turn.text, "data": rec}
    no_pref = action_send(say("no_pref", lang), say("no_pref", lang))
    if missing == "occasion":
        actions = [action_send(v[ui(lang)], v[ui(lang)]) for v in OCCASION_LABELS.values()]
    elif missing == "colour":
        actions = [action_send(c, c) for c in (["Blue", "Green", "Red", "Pink", "Black", "Beige"] if lang == "en" else ["Biru", "Hijau", "Merah", "Merah jambu", "Hitam", "Krim"])]
    elif missing == "budget":
        actions = [action_send(label, label) for label in (["Under RM80", "Under RM90", "Under RM100"] if lang == "en" else ["Bawah RM80", "Bawah RM90", "Bawah RM100"])]
    else:
        actions = [action_send(v[ui(lang)], v[ui(lang)]) for v in COMFORT_LABELS.values()]
    return reply((prefix + " " if prefix else "") + say("rec_" + missing, lang), "recommend_question", actions=actions + [no_pref])


def handle_recommend(turn):
    lang = turn.lang
    pending = turn.pending or {}
    rec = dict(pending.get("data", {})) if pending.get("intent") == "recommend" else {}
    asked = pending.get("slot") if pending.get("intent") == "recommend" else None
    slots = turn.slots
    if slots.get("for_men"):
        turn.state.pop("pending", None)
        return reply(say("rec_men", lang), "recommendation_info", details=say("rec_men_detail", lang))
    notes = []
    if slots.get("occasion"):
        if rec.get("occasion") not in (None, "any", slots["occasion"]):
            notes.append(say("rec_updated", lang, what=OCCASION_LABELS[slots["occasion"]][ui(lang)]))
        rec["occasion"] = slots["occasion"]
    if slots.get("colour_bases"):
        rec["colour"] = slots["colour_bases"]
    if slots.get("colour_avoid"):
        rec["avoid"] = sorted(set(rec.get("avoid", [])) | set(slots["colour_avoid"]))
        rec.setdefault("colour", "any")
    if slots.get("budget"):
        rec["budget"] = slots["budget"]
    elif slots.get("budget_any"):
        rec["budget"] = "any"
    if slots.get("comfort"):
        rec["comfort"] = slots["comfort"]
    if slots.get("size"):
        turn.state["size"] = slots["size"]
    if asked and asked not in rec and slots.get("any"):
        rec[asked] = "any"
    if asked and asked not in rec and pending.get("retried") and any(k in rec for k in REC_SLOTS if k != asked):
        rec[asked] = "any"  # asked twice without an answer: carry on instead of looping
    missing = next((slot for slot in REC_SLOTS if slot not in rec), None)
    if missing:
        return _rec_question(turn, rec, missing, " ".join(notes))
    turn.state.pop("pending", None)
    ranked = rank_products(rec)
    best = ranked[0]
    item = shop.product(best["product_id"])
    colour = best["colour"] or item["colour"]
    lines = []
    wanted = rec.get("colour") if isinstance(rec.get("colour"), list) else []
    unavailable = [c for c in wanted if not products_with_colour(c)]
    if unavailable:
        lines.append(say("rec_no_colour", lang, colours=" / ".join(colour_word(c, lang) for c in unavailable)))
    budget = rec.get("budget")
    cheapest = min(p["price"] for p in shop.PRODUCTS)
    if budget not in (None, "any") and budget < cheapest:
        answer = say("rec_low_budget", lang, budget=budget, cheapest=cheapest, name=item["name"], colour=colour, price=item["price"])
    elif best["score"] < 0:
        answer = say("rec_none", lang, name=item["name"], price=item["price"])
    else:
        answer = say("rec_result", lang, name=item["name"], colour=colour, price=item["price"])
    reasons = best["reasons"][0 if lang == "en" else 1 if lang == "ms" else 0]
    details = " ".join(lines + reasons)
    if len(ranked) > 1 and ranked[1]["score"] > 0:
        runner = shop.product(ranked[1]["product_id"])
        details += " " + say("rec_also", lang, name=runner["name"], price=runner["price"])
    _set_focus(turn.state, item["id"], colour)
    turn.state["listed"] = [r["product_id"] for r in ranked[:2]]
    turn.state["last_rec"] = {"ranking": [{"product_id": r["product_id"], "colour": r["colour"], "reasons": r["reasons"], "score": r["score"]} for r in ranked], "prefs": rec}
    actions = [_product_button(item["id"], colour, lang)]
    return reply(" ".join(notes + [answer]), "recommendation", details=details.strip(), actions=actions, ranking=ranked)


def rank_products(prefs):
    """Content-based ranking: weighted match between preferences and catalogue attributes."""
    results = []
    colours = prefs.get("colour")
    colours = [colours] if isinstance(colours, str) and colours != "any" else (colours if isinstance(colours, list) else [])
    avoid = prefs.get("avoid", [])
    for item in shop.PRODUCTS:
        info = shop.product_facts(item["id"])
        score, en, ms = 0.0, [], []
        occasion = prefs.get("occasion")
        if occasion not in (None, "any"):
            if occasion in info.get("occasions", []):
                score += 3
                en.append(f"Suited to {OCCASION_LABELS[occasion][0].lower()}.")
                ms.append(f"Sesuai untuk {OCCASION_LABELS[occasion][1].lower()}.")
            else:
                score -= 1
        allowed = [c for c in item["colours"] if not any(a in c["base"] for a in avoid)]
        colour = None
        if colours:
            match = next((c for want in colours for c in allowed if want in c["base"]), None)
            if match:
                colour = match["name"]
                score += 2
                en.append(f"Comes in {colour}.")
                ms.append(f"Ada warna {colour}.")
            else:
                score -= 1
        if avoid:
            if not allowed:
                score -= 3
            elif colour is None:
                colour = allowed[0]["name"]
        budget = prefs.get("budget")
        if budget not in (None, "any"):
            if item["price"] <= budget:
                score += 2
                en.append(f"Within your RM{budget} budget.")
                ms.append(f"Dalam bajet RM{budget}.")
            else:
                score -= 5
        comfort = prefs.get("comfort")
        if comfort not in (None, "any"):
            if comfort in info.get("comfort", []):
                score += 2
                en.append(info["comfort_note"]["en"])
                ms.append(info["comfort_note"]["ms"])
            else:
                score -= 0.5
        results.append({"product_id": item["id"], "score": score, "colour": colour, "reasons": (en, ms)})
    results.sort(key=lambda r: (-r["score"], shop.product(r["product_id"])["price"]))
    return results


def products_mentioned(text):
    lower = text.lower()
    found = []
    for pid, pattern in (("BM-101", r"\bclassic\b|bm-101"), ("BM-102", r"\bmodern\b|bm-102"), ("BM-103", r"\bkurta\b|\bessential\b|bm-103")):
        if re.search(pattern, lower):
            found.append(pid)
    return found


def handle_compare(turn):
    lang, flang = turn.lang, facts_lang(turn.lang)
    chosen = products_mentioned(turn.text)
    if len(chosen) < 2:
        chosen = ([turn.state["product_id"]] if turn.state.get("product_id") else []) + [p for p in chosen if p != turn.state.get("product_id")]
    if len(chosen) < 2:
        chosen = [p["id"] for p in shop.PRODUCTS]
    lines = []
    for pid in chosen:
        item, info = shop.product(pid), shop.product_facts(pid)
        occasions = ", ".join(OCCASION_LABELS[o][ui(lang)].lower() for o in info["occasions"] if o in OCCASION_LABELS)
        lines.append(f"{item['name']}: RM{item['price']:.2f}, {lower_first(info['material'][flang])}; " +
                     (f"for {occasions}." if lang == "en" else f"untuk {occasions}."))
    turn.state["listed"] = chosen[:2]
    return reply(say("compare", lang), "comparison", details=" ".join(lines),
                 actions=[action_send(say("rec_help", lang), "recommend something")])


def handle_catalogue(turn):
    lang, lower = turn.lang, turn.lower
    products = sorted(shop.PRODUCTS, key=lambda p: p["price"])
    if re.search(r"\b(cheap|cheapest|murah|termurah|lowest|paling murah)\b", lower):
        item = products[0]
        text = say("cat_cheapest", lang, name=item["name"], price=item["price"])
    elif re.search(r"\b(expensive|mahal|termahal|highest|paling mahal|premium)\b", lower):
        item = products[-1]
        text = say("cat_expensive", lang, name=item["name"], price=item["price"])
    elif re.search(r"\b(new|newest|baru|terbaru|latest)\b", lower):
        item = next(p for p in shop.PRODUCTS if p["tag"] == "NEW ARRIVAL")
        text = say("cat_new", lang, name=item["name"], price=item["price"])
    elif re.search(r"\b(best ?sell\w*|popular|laris|terlaris|famous|favourite|top)\b", lower):
        item = next(p for p in shop.PRODUCTS if p["tag"] == "BESTSELLER")
        text = say("cat_best", lang, name=item["name"], price=item["price"])
    else:
        item = None
        text = say("cat_all", lang, items="; ".join(f"{p['name']} RM{p['price']:.2f}" for p in shop.PRODUCTS))
    if item:
        _set_focus(turn.state, item["id"])
    return reply(text, "catalogue", details=say("cat_note", lang))


def handle_rec_followup(turn, kind):
    lang = turn.lang
    last = turn.state.get("last_rec") or {}
    ranking = last.get("ranking") or []
    if not ranking:
        return None
    if kind == "why":
        best = ranking[0]
        item = shop.product(best["product_id"])
        reasons = best["reasons"][1 if lang == "ms" else 0]
        return reply(say("rec_why", lang, name=item["name"]), "recommendation", details=" ".join(reasons) or say("rec_why_none", lang))
    other = next((r for r in ranking if r["product_id"] != turn.state.get("product_id")), ranking[1] if len(ranking) > 1 else None)
    if other is None:
        return None
    item = shop.product(other["product_id"])
    colour = other["colour"] or item["colour"]
    _set_focus(turn.state, item["id"], colour)
    reasons = other["reasons"][1 if lang == "ms" else 0]
    return reply(say("rec_other", lang, name=item["name"], colour=colour, price=item["price"]), "recommendation",
                 details=" ".join(reasons), actions=[{"type": "product", "product_id": item["id"], "colour": colour, "label": f"{item['name']} · {colour}"}])


def handle_product_overview(turn):
    pid = turn.slots["product_id"]
    item, info, flang = shop.product(pid), shop.product_facts(pid), facts_lang(turn.lang)
    _set_focus(turn.state, pid, match_colour(pid, turn.slots))
    answer = say("price", turn.lang, name=item["name"], price=item["price"])
    details = (say("material", turn.lang, name=item["name"], material=lower_first(info["material"][flang])) + " "
               + say("colour_list", turn.lang, colours=", ".join(shop.colour_names(pid)), sizes=", ".join(item["sizes"])))
    return reply(answer, "catalogue", details=details)


HANDLERS = {
    "product_overview": handle_product_overview,
    "price": handle_price, "availability": handle_availability, "product_info": handle_product_info,
    "delivery_policy": handle_delivery_policy, "return_policy": handle_return_policy,
    "payment_methods": handle_payment_methods, "order_status": handle_order_status, "cart_add": handle_cart_add,
    "cart_view": handle_cart_view, "cart_update": handle_cart_update, "checkout": handle_checkout, "pay": handle_pay,
    "cancel_payment": handle_cancel_payment, "cancel_order": handle_cancel_order, "complaint": handle_complaint,
    "contact_staff": handle_contact_staff, "recommend": handle_recommend, "compare": handle_compare, "catalogue": handle_catalogue,
}
CARRY_INTENTS = {"price", "availability", "product_info", "cart_add"}


def _fill_pending_slot(turn, pending):
    """Try to answer a slot question from the previous turn. Returns the intent to resume, or None."""
    slot, slots, data = pending.get("slot"), turn.slots, dict(pending.get("data", {}))
    filled = False
    if pending.get("intent") == "recommend" and turn.side_question:
        return None
    if pending.get("intent") == "recommend":
        if any(slots.get(k) for k in ("occasion", "colour_base", "colour_avoid", "budget", "budget_any", "comfort", "for_men")):
            filled = True
        bare = re.fullmatch(r"\D{0,12}?(\d{2,4})\D{0,12}", turn.text.strip())
        if slot == "budget" and not slots.get("budget") and bare:
            turn.slots = {**slots, "budget": int(bare.group(1))}
            slots = turn.slots
        if slot == "colour" and slots.get("colour_base") or slot == "budget" and slots.get("budget") \
                or slot == "occasion" and slots.get("occasion") or slot == "comfort" and slots.get("comfort") or slots.get("any"):
            filled = True
    elif slot == "product":
        lowered = turn.text.lower()
        pid = slots.get("product_id") or next((p["id"] for p in shop.PRODUCTS if p["name"].lower() in lowered), None)
        if pid:
            turn.slots = {**data, **{k: v for k, v in slots.items() if v}, "product_id": pid}
            filled = True
    elif slot == "order" and slots.get("order_id"):
        turn.slots = {**data, "order_id": slots["order_id"]}
        filled = True
    return pending.get("intent") if filled else None


def respond(text, norm, lang, state, customer_id, context, reviews, detect_aspect):
    """Choose and run the handler for one message. `state` is updated in place."""
    context = context if isinstance(context, dict) else {}
    slots = extract_slots(norm["normalised"])
    turn = Turn(text, norm, lang, slots, state, customer_id, context, reviews)
    if context.get("kind") == "product" and context.get("id") and shop.product(context["id"]):
        _set_focus(state, context["id"], context.get("variant") if context.get("variant") in shop.colour_names(context["id"]) else None)
    if context.get("kind") == "order" and context.get("id"):
        state["order_id"] = str(context["id"]).upper()

    pending = state.pop("pending", None)
    if pending and pending.get("type") == "slot" and STOP_RE.fullmatch(text):
        return reply(say("rec_stopped", lang), "social"), {"intent": "stop", "confidence": 1.0, "method": "dialogue state"}
    if pending and pending.get("intent") == "recommend" and RESTART_RE.search(text):
        turn.pending = None
        return _rec_question(turn, {}, "occasion"), {"intent": "recommend", "confidence": 1.0, "method": "dialogue state (restart)"}
    if pending and pending.get("type") == "confirm":
        if YES_RE.search(text):
            return run_confirmed(pending, turn), {"intent": "confirm", "confidence": 1.0, "method": "dialogue state"}
        if NO_RE.search(text):
            return reply(say("nothing_changed", lang), "social"), {"intent": "decline", "confidence": 1.0, "method": "dialogue state"}
    prediction = predict_intent(norm["normalised"] + (" " + norm["negation_features"] if norm["negation_features"] else ""))
    if pending and pending.get("type") == "slot" and prediction["method"] == "rule" \
            and prediction["intent"] not in (pending.get("intent"), "greet", "thanks"):
        pending = None  # an explicit new request replaces the unanswered question
    if pending and pending.get("type") == "slot":
        state["pending"] = pending
        turn.side_question = prediction["intent"] in SIDE_QUESTIONS and prediction["method"] in ("rule", "classifier") \
            and prediction["confidence"] >= 0.45 and not any(slots.get(k) for k in ("colour_bases", "colour_avoid", "budget", "budget_any", "comfort", "occasion"))
        resumed = _fill_pending_slot(turn, pending)
        if resumed:
            turn.pending = state.pop("pending", None) or pending
            return HANDLERS[resumed](turn), {"intent": resumed, "confidence": 1.0, "method": "dialogue state (slot filled)"}
        state.pop("pending", None)
        # A different question in the middle of a recommendation: answer it, then keep the recommendation going.
        if pending.get("intent") == "recommend" and prediction["intent"] in SIDE_QUESTIONS:
            result = HANDLERS[prediction["intent"]](turn) or turn.reviews(turn)
            if not state.get("pending"):
                state["pending"] = pending
                result["details"] = (result.get("details", "") + " " + say("rec_resume", lang) + " " + say("rec_" + pending["slot"], lang)).strip()
            return result, prediction
        # A recommendation answer we couldn't read: ask the same question again instead of starting over.
        if pending.get("intent") == "recommend" and pending.get("slot") in REC_SLOTS and not pending.get("retried") \
                and (prediction["method"] != "rule" or prediction["intent"] == "recommend") \
                and prediction["intent"] in ("recommend", "unknown"):
            turn.pending = pending
            result = handle_recommend(turn)
            result["reply"] = say("rec_retry", lang) + " " + result["reply"]
            state["pending"]["retried"] = True
            return result, {"intent": "recommend", "confidence": prediction["confidence"], "method": "dialogue state (re-asked)"}

    intent = prediction["intent"]
    if state.get("last_rec") and re.search(r"^\s*(why|kenapa|mengapa|explain|sebab apa|apasal)\b", text, re.I):
        result = handle_rec_followup(turn, "why")
        if result:
            return result, {"intent": "recommend_why", "confidence": 1.0, "method": "dialogue state"}
    if state.get("last_rec") and re.search(r"\b(other one|other option|the second|another option|alternative|yang lagi satu|pilihan lain|satu lagi|yang lain)\b", text, re.I):
        result = handle_rec_followup(turn, "other")
        if result:
            return result, {"intent": "recommend_other", "confidence": 1.0, "method": "dialogue state"}
    if len(products_mentioned(text)) >= 2 and re.search(r"\b(or|atau|vs|versus|better|which|mana|compare|beza)\b", text, re.I):
        intent = "compare"
        prediction = {"intent": intent, "confidence": 1.0, "method": "rule"}
    # Elliptical follow-ups ("what about the red one?", "does it come in blue?") reuse the last topic.
    if (intent == "unknown" or (prediction["method"] == "classifier" and prediction["confidence"] < 0.4
                                and intent in CARRY_INTENTS | {"unknown"})) and FOLLOW_UP_RE.search(text) \
            and state.get("last_intent") in CARRY_INTENTS and (slots.get("colour_base") or slots.get("size") or slots.get("product_id")):
        intent = state["last_intent"]
        # "What about the red one?" after a fabric question asks whether that colour exists.
        if intent == "product_info" and (slots.get("colour_base") or slots.get("colour_name")):
            intent = "availability"
        prediction = {"intent": intent, "confidence": prediction["confidence"], "method": "follow-up (dialogue state)"}
    if intent == "unknown" and slots.get("order_id") and len(norm["normalised"].split()) <= 4:
        intent = "order_status"
        prediction = {"intent": intent, "confidence": prediction["confidence"], "method": "order ID"}
    if intent == "unknown" and slots.get("product_id") and len(norm["normalised"].split()) <= 5:
        intent = "product_overview"
        prediction = {"intent": intent, "confidence": prediction["confidence"], "method": "product name"}
    if re.fullmatch(r"\s*(ok|okay|okey|oke|alright|noted|baik|orait|k|kk|got it|faham|i see|oh|ohh|ooo)\s*[.!]*\s*", text, re.I):
        return reply(say("ack", lang), "social"), {"intent": "acknowledge", "confidence": 1.0, "method": "rule"}
    if intent in ("greet", "thanks", "bye"):
        return reply(say(intent, lang), "greeting" if intent == "greet" else "social"), prediction
    if intent == "unknown":
        aspect = detect_aspect(norm["normalised"])
        if aspect:
            intent = "product_info"
            prediction = {"intent": intent, "confidence": prediction["confidence"], "method": "aspect classifier fallback"}
    if intent in HANDLERS:
        result = HANDLERS[intent](turn)
        if result is None:  # e.g. a product-quality complaint is answered from reviews
            result = reviews(turn)
        if intent in CARRY_INTENTS:
            state["last_intent"] = intent
        return result, prediction
    return reply(say("clarify", lang), "clarify"), prediction
