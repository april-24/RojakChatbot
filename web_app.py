"""Web server and live chatbot pipeline: shop pages, chat, admin dashboard APIs and speech-to-text.

Run: python web_app.py
"""

from __future__ import annotations

from collections import Counter
import base64
import binascii
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import io
import os
import time
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlparse

from nlp_engine import ReviewAssistant, load_reviews, classify_language
import learning
import rojak_ner
import shop
import normaliser
import dialogue
import emotion


ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "web"
DATA = ROOT / "data" / "dataset.csv"
DEFAULT_ADMIN_PASSWORD = "admin12345"
ADMIN_PASSWORD_FROM_ENV = bool(os.environ.get("ROJAK_ADMIN_PASSWORD"))
ADMIN_PASSWORD = os.environ.get("ROJAK_ADMIN_PASSWORD") or DEFAULT_ADMIN_PASSWORD
ADMIN_TOKEN = secrets.token_urlsafe(32)
HOSTED = bool(os.environ.get("PORT"))

PRODUCTS = shop.PRODUCTS
ORDERS = shop.ORDERS  # orders that already exist for every visitor

ASPECTS = {
    "fit": {"label": "sizing and fit", "terms": ["size", "measurement", "fit", "tight", "loose", "big", "small", "accurate"], "query": "size measurement fit tight loose"},
    "fabric": {"label": "fabric and comfort", "terms": ["fabric", "hot", "uncomfortable", "comfortable", "soft", "itchy", "cool", "cotton", "breathable"], "query": "fabric material hot comfortable soft cotton"},
    "quality": {"label": "stitching and quality", "terms": ["stitching", "quality", "neat", "thread", "torn", "damaged", "hole", "sloppy"], "query": "stitching quality workmanship neat thread torn"},
    "colour": {"label": "colour and appearance", "terms": ["colour", "picture", "attractive", "design", "appearance", "faded", "shade"], "query": "colour picture attractive design appearance shade"},
    "delivery": {"label": "delivery experience", "terms": ["delivery", "shipping", "ship", "courier", "slow", "fast", "arrive", "parcel"], "query": "delivery shipping courier slow fast parcel"},
}


def load_bot():
    if not DATA.exists():
        raise FileNotFoundError(f"Review dataset missing: {DATA}")
    return ReviewAssistant(load_reviews(DATA), normalizer=learning.normalize_rojak)


BOT = load_bot()
WHISPER_MODEL = None
WHISPER_PROCESSOR = None
WHISPER_PIPELINE = None
WHISPER_LOCK = threading.Lock()


def transcribe_with_whisper(audio_b64):
    """Transcribe Malaysian Malay, English and Manglish with Mesolitica Whisper."""
    global WHISPER_MODEL, WHISPER_PROCESSOR, WHISPER_PIPELINE
    if not isinstance(audio_b64, str) or not audio_b64:
        raise ValueError("No recorded audio was provided")
    try:
        audio_bytes = base64.b64decode(audio_b64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("The audio upload was not valid base64 data")
    if len(audio_bytes) > 15 * 1024 * 1024:
        raise ValueError("Recording is too large. Please record a shorter question (under 15 MB).")
    if len(audio_bytes) < 100:
        raise ValueError("The recording is empty or too short")

    # PyAV decodes the browser's WebM/Opus recording to the 16 kHz waveform
    # expected by Whisper's feature extractor.
    import av
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    with WHISPER_LOCK:
        if WHISPER_PIPELINE is None:
            model_id = "mesolitica/malaysian-whisper-base"
            WHISPER_PROCESSOR = AutoProcessor.from_pretrained(model_id)
            WHISPER_MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            WHISPER_MODEL.eval()
            WHISPER_PIPELINE = pipeline(
                "automatic-speech-recognition",
                model=WHISPER_MODEL,
                tokenizer=WHISPER_PROCESSOR.tokenizer,
                feature_extractor=WHISPER_PROCESSOR.feature_extractor,
                device=-1,
                chunk_length_s=30,
                stride_length_s=5
            )

        container = av.open(io.BytesIO(audio_bytes))
        audio_stream = next((stream for stream in container.streams if stream.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio track was found in the recording.")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        frames = []
        for frame in container.decode(audio_stream):
            converted = resampler.resample(frame)
            if converted:
                frames.extend(converted if isinstance(converted, list) else [converted])
        tail = resampler.resample(None)
        if tail:
            frames.extend(tail if isinstance(tail, list) else [tail])
        if not frames:
            raise ValueError("No speech audio could be decoded. Please record again.")
        waveform = np.concatenate([frame.to_ndarray().reshape(-1) for frame in frames]).astype(np.float32)
        if waveform.size < 16000:
            raise ValueError("The recording is too short. Please speak for at least one second.")
        if not np.isfinite(waveform).all():
            raise ValueError("The recording contains invalid audio samples. Please record again.")

        audio_duration = waveform.size / 16000
        if audio_duration > 90:
            raise ValueError("Please keep voice questions under 90 seconds.")

        # Remove DC offset and normalize quiet recordings to a stable peak.
        waveform = waveform - float(np.mean(waveform))
        peak = float(np.max(np.abs(waveform)))
        rms_level = float(np.sqrt(np.mean(np.square(waveform))))
        if peak < 0.001 or rms_level < 0.0005:
            raise ValueError("The recording is almost silent. Move closer to the microphone and try again.")
        # Cap gain so a nearly silent/noisy recording is not amplified without limit.
        gain = min(8.0, 0.95 / peak)
        waveform = np.clip(waveform * gain, -1.0, 1.0).astype(np.float32)

        # Trim only long leading/trailing silence, keeping 250 ms of context so
        # initial/final consonants are not cut off. This is a lightweight
        # energy gate, not a claim of full voice-activity detection.
        frame_size = 320  # 20 ms at 16 kHz
        frame_count = waveform.size // frame_size
        if frame_count:
            framed = waveform[:frame_count * frame_size].reshape(frame_count, frame_size)
            rms = np.sqrt(np.mean(np.square(framed), axis=1))
            active = np.flatnonzero(rms > max(0.002, float(np.max(rms)) * 0.025))
            if active.size:
                padding = 4000  # 250 ms
                start = max(0, int(active[0]) * frame_size - padding)
                end = min(waveform.size, (int(active[-1]) + 1) * frame_size + padding)
                waveform = waveform[start:end]

        # No language is forced: this model can transcribe English, BM and
        # code-switched speech. Deterministic decoding reduces random variation.
        result = WHISPER_PIPELINE(
            waveform,
            generate_kwargs={"task": "transcribe", "temperature": 0.0}
        )
        transcript = (result.get("text") or "").strip()
        processed_duration = waveform.size / 16000

    if not transcript:
        raise ValueError("Whisper could not detect clear speech. Please try again.")
    return {
        "text": transcript,
        "language": "auto-detected",
        "model": "mesolitica/malaysian-whisper-base",
        "audio_duration_seconds": round(audio_duration, 2),
        "processed_duration_seconds": round(processed_duration, 2)
    }


def matching_order(text):
    upper = text.upper()
    return next((o for o in ORDERS if o["id"] in upper or o["tracking"] in upper), None)


def catalogue_price_answer(question, context, language):
    """Answer catalogue price questions using the selected product record."""
    lower = question.lower()
    price_question = re.search(
        r"\b(?:berapa\s+harga|harga\s+berapa|berapa\s+ringgit|how\s+much|price|harga)\b",
        lower
    )
    if not price_question:
        return None
    product = next(
        (item for item in PRODUCTS
         if context.get("kind") == "product" and item["id"] == context.get("id")),
        None
    )
    if product is None:
        product = next(
            (item for item in PRODUCTS
             if item["id"].lower() in lower or item["name"].lower() in lower),
            None
        )
    if product is None:
        reply = ("Produk mana yang anda maksudkan? Pilih produk dahulu untuk semak harga."
                 if language == "ms" else
                 "Which product do you mean? Select a product first so I can check its price.")
        return {"reply": reply, "evidence": [], "type": "product_prompt"}
    price = f"RM{float(product['price']):.2f}"
    if language == "ms":
        reply = f"Harga {product['name']} ialah {price}."
    elif language == "rojak":
        reply = f"Harga {product['name']} ialah {price} ya."
    else:
        reply = f"The price of {product['name']} is {price}."
    return {"reply": reply, "evidence": [], "type": "catalogue_price"}


def catalogue_colour_answer(question, context, language):
    """Answer catalogue colour choices as catalogue facts, not review claims."""
    lower = question.lower()
    colour_word = re.search(r"\b(colou?r|colours|colors|warna|shade)\b", lower)
    option_word = re.search(r"\b(available|options?|choices?|have|has|got|ada|pilihan|which|what|apa|in|stock)\b", lower)
    colour_aliases = {"hijau": "green", "biru": "blue", "merah": "red", "hitam": "black",
                      "krim": "beige", "emas": "gold", "merah jambu": "rose"}
    requested = next((plain for alias, plain in colour_aliases.items() if re.search(r"\b" + re.escape(alias) + r"\b", lower)), None)
    if requested is None:
        requested = next((colour for colour in ("green", "blue", "red", "black", "beige", "rose", "burgundy", "gold")
                          if re.search(r"\b" + colour + r"\b", lower)), None)
    if not ((colour_word and option_word) or (requested and option_word)):
        return None
    product = next((item for item in PRODUCTS if context.get("kind") == "product" and item["id"] == context.get("id")), None)
    if product is None:
        product = next((item for item in PRODUCTS if item["id"].lower() in lower or item["name"].lower() in lower), None)
    if product is None:
        reply = ("Produk mana yang anda maksudkan? Pilih Ask about collection pada kad produk."
                 if language == "ms" else "Which product do you mean? Choose Ask about collection on its card.")
        return {"reply": reply, "evidence": [], "type": "product_prompt"}
    names = [colour["name"] for colour in product["colours"]]
    choices = ", ".join(names)
    selected = context.get("variant") if context.get("variant") in names else None
    if selected:
        selected_note = (f" Pilihan anda: {selected}." if language == "ms" else
                         f" You pilih: {selected}." if language == "rojak" else
                         f" Selected: {selected}.")
    else:
        selected_note = ""
    match_note = ""
    if requested:
        matching = [name for name in names if requested in name.lower()]
        if language == "ms":
            match_note = (f" Ya, {matching[0]} disenaraikan." if matching else f" {requested.title()} tidak tersenarai.")
        elif language == "rojak":
            match_note = (f" Ya, {matching[0]} ada dalam pilihan." if matching else f" {requested.title()} tak ada dalam pilihan.")
        else:
            match_note = (f" Yes, {matching[0]} is listed." if matching else f" {requested.title()} is not among the listed choices.")
    if language == "ms":
        reply = f"Pilihan warna yang disenaraikan untuk {product['name']}: {choices}. Gambar menunjukkan {product['colour']}. Stok semasa belum disahkan.{selected_note}{match_note}"
    elif language == "rojak":
        reply = f"Colour choices untuk {product['name']}: {choices}. Gambar tunjuk {product['colour']}. Live stock belum disahkan.{selected_note}{match_note}"
    else:
        reply = f"Listed colour choices for {product['name']}: {choices}. The photo shows {product['colour']}. Live stock is not verified.{selected_note}{match_note}"
    return {"reply": reply, "evidence": [], "type": "catalogue"}


def _aspect_from_entities(entities):
    mapping = {"SIZE": "fit", "MATERIAL": "fabric", "COLOUR": "colour"}
    return next((mapping[item.get("label")] for item in entities if item.get("label") in mapping), None)


def detects_aspect(question, entities=None):
    """Use supervised prediction first, then entity-aware and lexical fallbacks."""
    try:
        prediction = learning.predict_aspect(question)
        if prediction.get("aspect"):
            return prediction["aspect"]
    except Exception:
        pass
    try:
        entities = entities if entities is not None else rojak_ner.extract_entities(question)
        inferred = _aspect_from_entities(entities)
        if inferred:
            return inferred
    except Exception:
        pass
    words = set(re.findall(r"\w+", learning.normalize_rojak(question).lower()))
    for key, aspect in ASPECTS.items():
        if words.intersection(aspect["terms"]):
            return key
    return None

def _product_answer_single(question, product_context=False, entities=None):
    if entities is None:
        try:
            entities = rojak_ner.extract_entities(question)
        except Exception:
            entities = []
    aspect_key = detects_aspect(question, entities)
    if not aspect_key:
        return {"reply": "I can help with what customers said about fabric, stitching, colour and delivery. Which part would you like to know about?", "evidence": [], "type": "clarify"}
    aspect = ASPECTS[aspect_key]
    entity_terms = " ".join(item["text"] for item in entities if item["label"] in ("SIZE", "MATERIAL", "COLOUR"))
    query = question + " " + entity_terms + " " + aspect["query"]
    hits = BOT.retrieve(query, top_k=25)
    relevant = []
    seen = set()
    for hit in hits:
        review_words = set(re.findall(r"\w+", learning.normalize_rojak(hit["review"]).lower()))
        review_key = " ".join(hit["review"].lower().split())
        if review_key not in seen and review_words.intersection(aspect["terms"]) and hit["score"] >= 0.04:
            seen.add(review_key)
            relevant.append(hit)
        if len(relevant) == 5:
            break
    if not relevant:
        return {"reply": f"I couldn't find enough review evidence about {aspect['label']} to answer confidently. Try asking about another feature.", "evidence": [], "type": "insufficient"}
    ratings = Counter("positive" if h["rating"] and h["rating"] >= 4 else "negative" if h["rating"] and h["rating"] <= 2 else "mixed" for h in relevant)
    if ratings["positive"] and ratings["negative"]:
        overview = "The experiences are mixed."
    elif ratings["negative"] > ratings["positive"]:
        overview = "The retrieved reviews lean critical."
    elif ratings["positive"] > ratings["negative"]:
        overview = "The retrieved reviews lean positive."
    else:
        overview = "The retrieved reviews do not show a clear consensus."
    combined = " ".join(h["review"].lower() for h in relevant)
    if aspect_key == "fabric" and re.search(r"\b(panas|hot)\b", question.lower()):
        detail = "Some buyers specifically describe the fabric as comfortable or not hot." if re.search(r"tak panas|not hot|sejuk|serap peluh", combined) else "The reviews mention fabric and comfort, but don't establish clearly whether it feels hot."
    elif aspect_key == "fit":
        detail = "Some buyers say the size matches the chart, while fit may differ between wearers." if re.search(r"sama.*carta|size accurate|saiz.*betul", combined) else "Buyers' fit experiences vary, so check your measurements against a size chart."
    elif aspect_key == "quality":
        detail = "There are comments about neat stitching, and some report quality issues." if re.search(r"jahitan kemas|stitch.*neat|benang.*kemas", combined) and re.search(r"uneven|koyak|rosak|tak kemas|tercabut|terkeluar|benang", combined) else "Buyers comment on stitching and finish, with varying experiences."
    elif aspect_key == "delivery":
        detail = "These are past delivery experiences; I can't guarantee a future delivery time."
    else:
        detail = "The comments describe how the item looked to those buyers."
    quote = best_sentence(relevant[0]["review"], aspect["terms"])
    caveat = ("These reviews describe sizing in general, not this exact item, so use the size chart for measurements. "
              if aspect_key == "fit" else "")
    # Answer first (one or two sentences), then the explanation and evidence.
    reply = f"{detail} {overview}"
    details = f"{caveat}About {aspect['label']}: based on {len(relevant)} customer reviews. For example, one customer wrote: “{quote}”."
    return {"reply": reply, "details": details, "evidence": [{"review": h["review"], "rating": h["rating"]} for h in relevant[:3]],
            "evidence_note": "general", "type": "reviews", "aspect": aspect_key}


def best_sentence(review, terms):
    """Extractive evidence: the review sentence that mentions the most aspect terms."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", " ".join(str(review).split("\n"))) if part.strip()]
    if not sentences:
        return str(review)[:170]
    scored = max(sentences, key=lambda part: len(set(re.findall(r"\w+", learning.normalize_rojak(part).lower())) & set(terms)))
    return scored[:170]


def product_answer(question, product_context=False, entities=None):
    """Answer separate aspects when a user asks a compound Rojak question."""
    clauses = [
        part.strip(" ,.!?;")
        for part in re.split(r"\b(?:and|dan|also|plus)\b|[;,;&]", str(question), flags=re.IGNORECASE)
        if part.strip(" ,.!?;")
    ]
    if len(clauses) < 2:
        return _product_answer_single(question, product_context, entities)

    detected = []
    seen_aspects = set()
    for clause in clauses:
        aspect = detects_aspect(clause)
        if aspect and aspect not in seen_aspects:
            seen_aspects.add(aspect)
            detected.append((aspect, clause))

    if len(detected) < 2:
        return _product_answer_single(question, product_context, entities)

    parts = []
    notes = []
    evidence = []
    seen_reviews = set()
    for aspect, clause in detected[:3]:
        result = _product_answer_single(clause, product_context)
        if result.get("type") == "reviews":
            parts.append(result["reply"])
            notes.append(result.get("details", ""))
            for item in result.get("evidence", []):
                key = " ".join(item.get("review", "").lower().split())
                if key and key not in seen_reviews:
                    seen_reviews.add(key)
                    evidence.append(item)
        elif result.get("type") == "insufficient":
            parts.append(result["reply"])

    if not evidence:
        return _product_answer_single(question, product_context, entities)
    return {
        "reply": " ".join(parts),
        "details": " ".join(note for note in notes if note),
        "evidence": evidence[:6],
        "evidence_note": "general",
        "type": "reviews"
    }


def _respond_base(text, context=None):
    question = " ".join(str(text).strip().split())[:1000]
    if not question:
        return {"reply": "Send me a question and I'll help.", "evidence": [], "type": "clarify"}
    wording = re.sub(r"^Order ID:\s*[A-Z0-9-]+\s*[—-]\s*", "", question, flags=re.I)
    lower = wording.lower()
    context = context if isinstance(context, dict) else {}
    language = detect_language(wording)
    price_result = catalogue_price_answer(wording, context, language)
    if price_result:
        return price_result
    colour_result = catalogue_colour_answer(wording, context, language)
    if colour_result:
        return colour_result
    order = matching_order(question)
    if not order and context.get("kind") == "order":
        order = matching_order(str(context.get("id", "")))
    order_terms = re.search(r"\b(order|parcel|tracking|track|pesanan|status)\b|barang.{0,16}(mana|sampai)", lower)
    if order and (order_terms or not wording or lower.strip().upper() in (order["id"], order["tracking"])):
        return {"reply": f"I found your order {order['id']} for {order['product']} ({order['variant']}). It is {order['status'].lower()}. Parcel code: {order['tracking']}. Estimated delivery/result: {order['eta']}. What else would you like to know?", "evidence": [], "type": "order"}
    if order_terms and not detects_aspect(wording):
        return {"reply": "Sure—I can check your order. Attach it from My Orders or paste its order ID or parcel code here, and tell me what you'd like to know.", "evidence": [], "type": "order_prompt"}
    if re.search(r"\b(cod|cash on delivery|bayar masa barang sampai)\b", lower):
        return {"reply": dialogue.say("cod_yes", language if language in ("en", "ms", "rojak") else "en"),
                "details": dialogue.say("pay_methods", language if language in ("en", "ms", "rojak") else "en"),
                "evidence": [], "type": "payment_policy"}
    if re.search(r"\b(bye|goodbye|see you|jumpa lagi|dah dulu)\b", lower):
        if language == "ms":
            reply = "Jumpa lagi! Terima kasih kerana menghubungi kami."
        elif language == "rojak":
            reply = "Bye! Thanks for chatting dengan kami. Jumpa lagi!"
        else:
            reply = "Goodbye! Thanks for chatting with us. Have a great day!"
        return {"reply": reply, "evidence": [], "type": "social"}
    if re.search(r"\b(refund|return|pulangan|pulang|bayaran balik)\b", lower):
        policy_language = "ms" if language == "ms" else "en"
        return {"reply": shop.facts()["policies"]["returns"][policy_language], "evidence": [], "type": "policy"}
    if re.search(r"\b(hi|hello|hey|hai|helo|assalamualaikum)\b", lower) and len(lower.split()) <= 4:
        return {"reply": "Hi! Happy to help. Ask me about fabric, stitching, delivery reviews or an order. You can mix English and BM—no problem.", "evidence": [], "type": "greeting"}
    if re.search(r"\b(thank|thanks|terima kasih|tq)\b", lower):
        return {"reply": "You're welcome! Let me know if you'd like to check another product detail or an order.", "evidence": [], "type": "social"}
    try:
        entities = rojak_ner.extract_entities(wording)
    except Exception:
        entities = []
    return product_answer(wording, context.get("kind") == "product", entities)



def detect_language(text):
    """Use the shared, transparent English/BM/Rojak lexical heuristic."""
    return classify_language(text)


def localize_reply(reply, language):
    """Translate assistant-authored templates while retaining original review quotations."""
    if language == "en":
        return reply
    order_match = re.fullmatch(
        r"I found your order (.+?) for (.+?) \((.+?)\)\. It is (.+?)\. Parcel code: (.+?)\. Estimated delivery/result: (.+?)\. What else would you like to know\?",
        reply
    )
    if order_match:
        order_id, product, variant, status, parcel, eta = order_match.groups()
        if language == "ms":
            return f"Saya jumpa pesanan {order_id} untuk {product} ({variant}). Statusnya {status}. Kod bungkusan: {parcel}. Anggaran penghantaran: {eta}. Apa lagi yang anda ingin tahu?"
        return f"I found order {order_id} for {product} ({variant}). Status dia {status}. Parcel code: {parcel}. Estimated delivery: {eta}. Anything else you nak tahu?"
    translations = {
        "About sizing and fit:": ("Tentang saiz dan kesesuaian:", "Pasal sizing and fit:"),
        "About fabric and comfort:": ("Tentang kain dan keselesaan:", "Pasal fabric and comfort:"),
        "About stitching and quality:": ("Tentang jahitan dan kualiti:", "Pasal stitching and quality:"),
        "About colour and appearance:": ("Tentang warna dan penampilan:", "Pasal colour and appearance:"),
        "About delivery experience:": ("Tentang pengalaman penghantaran:", "Pasal delivery experience:"),
        "The experiences are mixed.": ("Pengalaman pembeli bercampur-campur.", "Buyer experience memang mixed."),
        "The retrieved reviews lean critical.": ("Ulasan yang ditemui lebih banyak menyatakan pengalaman kurang memuaskan.", "Reviews yang dijumpai lebih banyak negative."),
        "The retrieved reviews lean positive.": ("Ulasan yang ditemui lebih cenderung positif.", "Reviews yang dijumpai mostly positive."),
        "The retrieved reviews do not show a clear consensus.": ("Ulasan yang ditemui tidak menunjukkan satu kesimpulan yang jelas.", "Reviews yang dijumpai tak menunjukkan clear consensus."),
        "Some buyers specifically describe the fabric as comfortable or not hot.": ("Sesetengah pembeli menyatakan kain selesa dan tidak panas.", "Some buyers kata kain selesa and tak panas."),
        "The reviews mention fabric and comfort, but don't establish clearly whether it feels hot.": ("Ulasan menyebut tentang kain dan keselesaan, tetapi tidak mengesahkan sama ada kain terasa panas.", "Reviews mention fabric and comfort, tapi tak confirm sama ada kain panas."),
        "Some buyers say the size matches the chart, while fit may differ between wearers.": ("Sesetengah pembeli mengatakan saiz menepati carta, tetapi kesesuaian mungkin berbeza mengikut pemakai.", "Some buyers kata size ikut chart, tapi fit boleh berbeza ikut orang."),
        "Buyers' fit experiences vary, so check your measurements against a size chart.": ("Pengalaman tentang saiz berbeza, jadi bandingkan ukuran anda dengan carta saiz.", "Fit experience berbeza, so check measurements dengan size chart."),
        "There are comments about neat stitching, and some report quality issues.": ("Ada pembeli memuji jahitan yang kemas, manakala sesetengahnya melaporkan isu kualiti.", "Ada yang kata stitching kemas, tapi some buyers report quality issues."),
        "Buyers comment on stitching and finish, with varying experiences.": ("Pembeli memberikan pandangan berbeza tentang jahitan dan kemasan.", "Buyer feedback tentang stitching and finishing agak mixed."),
        "These are past delivery experiences; I can't guarantee a future delivery time.": ("Ini ialah pengalaman penghantaran terdahulu; saya tidak dapat menjamin tempoh penghantaran akan datang.", "Ini past delivery experience; I can't guarantee next delivery time."),
        "The comments describe how the item looked to those buyers.": ("Ulasan ini menerangkan rupa produk menurut pembeli.", "Comments ni describe how the item looked to buyers."),
        "For example, one customer wrote:": ("Sebagai contoh, seorang pelanggan menulis:", "For example, one customer wrote:"),
        "These reviews describe sizing in general, not this exact item, so use the size chart for measurements.": ("Ulasan ini tentang saiz secara umum, bukan khusus untuk item ini, jadi rujuk carta saiz untuk ukuran.", "Reviews ni pasal sizing secara umum, bukan item ni specifically, so refer size chart untuk ukuran."),
        "You can open the original reviews below.": ("Anda boleh melihat ulasan asal di bawah.", "You can check original reviews kat bawah."),
        "Hi! Happy to help. Ask me about fabric, stitching, delivery reviews or an order. You can mix English and BM—no problem.": ("Hai! Saya boleh bantu. Tanya saya tentang kain, jahitan, penghantaran atau pesanan anda.", "Hi! Boleh je tanya pasal fabric, stitching, delivery atau order. English and BM pun okay."),
        "You're welcome! Let me know if you'd like to check another product detail or an order.": ("Sama-sama! Beritahu saya jika anda ingin menyemak butiran produk atau pesanan lain.", "You're welcome! Kalau nak check product detail atau order lain, just tanya ya."),
        "Send me a question and I'll help.": ("Hantarkan soalan anda dan saya akan bantu.", "Send je your question, nanti saya bantu."),
        "I can help with what customers said about fabric, stitching, colour and delivery. Which part would you like to know about?": ("Saya boleh bantu tentang komen pelanggan mengenai kain, jahitan, warna dan penghantaran. Bahagian mana yang anda ingin tahu?", "I boleh bantu pasal fabric, stitching, colour and delivery. Which part you nak tahu?"),
        "I do not have a verified store return policy in the review dataset, so I cannot confirm the return window or conditions. Please check the seller official policy or contact the store directly.": ("Dataset ulasan tidak mengandungi polisi pemulangan yang disahkan. Sila semak polisi rasmi penjual atau hubungi kedai secara terus.", "Dataset reviews tak ada verified return policy, so please check seller's official policy atau contact kedai terus."),
        "I don't have reliable sizing feedback for this specific women's cut yet. The available reviews are not tagged by style, so I wouldn't want to promise that its fit matches another garment. Please compare the garment measurements with your own before ordering.": ("Saya belum mempunyai maklum balas saiz yang boleh dipercayai untuk potongan ini. Ulasan yang tersedia tidak diasingkan mengikut gaya, jadi sila bandingkan ukuran pakaian dengan ukuran anda sebelum membuat pesanan.", "I tak ada sizing feedback yang reliable untuk cut ni lagi. Reviews tak diasingkan ikut style, so please compare garment measurements dengan ukuran sendiri sebelum order."),
        "Sure—I can check your order. Attach it from My Orders or paste its order ID or parcel code here, and tell me what you'd like to know.": ("Boleh, saya boleh semak pesanan anda. Lampirkan pesanan melalui My Orders atau tampal ID pesanan atau kod bungkusan di sini.", "Sure, I boleh check order you. Attach dari My Orders atau paste order ID / parcel code kat sini."),
        "I found your order ": ("Saya jumpa pesanan anda ", "I found order you "),

        "Sorry, I couldn't connect to the shop assistant. Please try again.": ("Maaf, saya tidak dapat menyambung kepada pembantu kedai. Sila cuba lagi.", "Sorry, connection problem tadi. Please try again ya.")
    }
    reply = re.sub(r"based on (\d+) customer reviews\.",
                   (r"berdasarkan \1 ulasan pelanggan." if language == "ms" else r"based on \1 customer reviews."), reply)
    for source, versions in translations.items():
        reply = reply.replace(source, versions[0] if language == "ms" else versions[1])
    if language == "ms":
        reply = re.sub(r"I couldn't find enough review evidence about (.*?) to answer confidently\. Try asking about another feature\.",
                       r"Saya tidak menemui ulasan yang mencukupi tentang \1 untuk menjawab dengan yakin. Cuba tanya tentang ciri lain.", reply)
    else:
        reply = re.sub(r"I couldn't find enough review evidence about (.*?) to answer confidently\. Try asking about another feature\.",
                       r"I tak jumpa cukup review evidence tentang \1 untuk jawab dengan yakin. Maybe ask about another feature?", reply)
    return reply


def sentiment_answer(language):
    """Answer corpus-wide sentiment questions using available review star ratings."""
    counts = BOT.sentiment_distribution().to_dict()
    positive = int(counts.get("positive", 0))
    neutral = int(counts.get("neutral", 0))
    negative = int(counts.get("negative", 0))
    total = positive + neutral + negative
    if total == 0:
        reply = "The review dataset does not contain enough rating information to summarise customer sentiment."
    else:
        pos_pct = round(positive / total * 100)
        neu_pct = round(neutral / total * 100)
        neg_pct = round(negative / total * 100)
        if language == "ms":
            reply = (f"Berdasarkan {total} ulasan yang mempunyai rating, {pos_pct}% positif, "
                     f"{neu_pct}% neutral dan {neg_pct}% negatif. Angka ini menggunakan rating bintang "
                     f"sebagai petunjuk sentimen, bukan label sentimen yang disahkan secara manual.")
        elif language == "rojak":
            reply = (f"Based on {total} reviews with ratings, {pos_pct}% positive, {neu_pct}% neutral "
                     f"and {neg_pct}% negative. Ini guna star ratings sebagai sentiment proxy, bukan "
                     f"manual sentiment labels.")
        else:
            reply = (f"Across {total} reviews with ratings, {pos_pct}% are positive, {neu_pct}% neutral "
                     f"and {neg_pct}% negative. These figures use star ratings as sentiment indicators, "
                     f"not manually verified sentiment labels.")
    evidence = []
    for sentiment in ("positive", "negative"):
        rows = BOT.df[ BOT.df.sentiment == sentiment ].head(1)
        if not rows.empty:
            row = rows.iloc[0]
            evidence.append({"review": str(row.review), "rating": None if row.rating != row.rating else int(row.rating)})
    return {"reply": reply, "evidence": evidence, "type": "sentiment"}


def review_answer(turn):
    """Answer a product-experience question from retrieved customer reviews (answer first, evidence second)."""
    context = dict(turn.context or {})
    if not context and turn.state.get("product_id"):
        context = {"kind": "product", "id": turn.state["product_id"]}
    result = _respond_base(turn.norm["normalised"] if turn.norm else turn.text, context)
    result["reply"] = localize_reply(result.get("reply", ""), turn.lang)
    if result.get("details"):
        result["details"] = localize_reply(result["details"], turn.lang)
    return result


SENTIMENT_RE = re.compile(r"\b(sentiment|satisfied|satisfaction|positive reviews|negative reviews|overall feedback|customer feedback)\b")


def respond(text, context=None, session_id=None, customer_id=None, ui_lang="en", confirm_correction=None):
    """Full live pipeline for one customer message.

    text -> Rojak/typo normalisation -> language choice -> typo confirmation ->
    intent + slots + dialogue state -> shop facts / cart / orders / review retrieval -> reply.
    """
    question = " ".join(str(text).strip().split())[:1000]
    context = context if isinstance(context, dict) else {}
    state = shop.load_session(session_id) if session_id else {}
    if isinstance(confirm_correction, dict) and confirm_correction.get("token") and confirm_correction.get("word"):
        state.setdefault("confirmed", {})[str(confirm_correction["token"]).lower()[:40]] = str(confirm_correction["word"]).lower()[:40]
    norm = normaliser.normalise(question, state.get("confirmed"))
    language = detect_language(norm["normalised"])
    if language == "uncertain":
        # Names, phone numbers or "M" carry no language: keep the conversation's language, else the website setting.
        language = state.get("lang") or ("ms" if ui_lang == "ms" else "en")
    else:
        state["lang"] = language
    if not question:
        return {"reply": dialogue.say("clarify", language), "details": "", "evidence": [], "type": "clarify",
                "actions": [], "refresh": [], "language": language, "suggestions": []}

    pending = state.get("pending") or {}
    awaiting_confirmation = pending.get("type") == "confirm"
    upset = emotion.analyse(question, norm)
    if norm["typos"] and not awaiting_confirmation and upset["intensity"] < 0.6:  # never quiz an upset customer about spelling
        # Ask about the unclear word before answering anything else.
        typo = norm["typos"][0]
        options = typo["candidates"]
        corrected = [normaliser.apply_correction(question, typo["token"], word) for word in options]
        prompt = (dialogue.say("typo", language, word=options[0]) if len(options) == 1 else
                  dialogue.say("typo_two", language, first=options[0], second=options[1]))
        actions = [{"type": "correction", "label": dialogue.say("typo_yes", language, word=word), "text": fixed,
                    "token": typo["token"], "word": word} for word, fixed in zip(options, corrected)]
        actions.append({"type": "edit", "label": dialogue.say("edit_question", language), "text": question})
        shop.save_session(session_id, state)
        return {"reply": prompt, "details": "", "evidence": [], "type": "spellcheck", "language": language,
                "spelling": {"original": typo["token"], "corrected": options[0], "question": corrected[0], "candidates": options},
                "actions": actions, "refresh": [], "suggestions": [], "normalised": norm["normalised"]}

    prediction = {"intent": "sentiment", "confidence": 1.0, "method": "rule"}
    if SENTIMENT_RE.search(norm["normalised"].lower()) and not awaiting_confirmation:
        result = sentiment_answer(language)
    else:
        result, prediction = dialogue.respond(
            question, norm, language, state, customer_id or "guest", context,
            reviews=review_answer, detect_aspect=lambda value: detects_aspect(value))
    result.setdefault("details", "")
    result.setdefault("actions", [])
    result.setdefault("refresh", [])

    # Customer emotion: an empathetic opening that matches how the customer feels, and a person to talk to when it is strong.
    feeling = upset
    tone = feeling["label"]
    if tone == "negative" and result.get("type") not in ("greeting", "social"):
        if result.get("type") == "complaint" and feeling["emotion"] in ("angry", "frustrated"):
            # Replace the complaint's generic first sentence with an opening that fits the emotion.
            first, _, rest = result["reply"].partition(". ")
            apology = re.match(r"\s*(i'?m sorry|sorry|maaf|i understand)", first, re.I)
            result["reply"] = (emotion.opening(feeling, language) + (rest if apology else result["reply"])).strip()
        elif result.get("type") != "complaint":
            result["reply"] = emotion.opening(feeling, language) + result["reply"]
        if feeling["intensity"] >= 0.6 and not any(a.get("type") == "staff" for a in result.get("actions", [])):
            result.setdefault("actions", []).append(dialogue.staff_action(language, "delivery" if feeling["emotion"] == "frustrated" else "other"))
    elif tone == "positive" and result.get("type") == "social":
        result["reply"] = emotion.opening(feeling, language) + result["reply"]

    # Two unanswered questions in a row: offer a person instead of guessing again.
    if result.get("type") in ("clarify", "insufficient"):
        state["misses"] = int(state.get("misses", 0)) + 1
        if state["misses"] >= 2:
            result["details"] = (result["details"] + " " + dialogue.say("unhelpful_staff", language)).strip()
            result["actions"].append(dialogue.staff_action(language))
    else:
        state["misses"] = 0
    shop.save_session(session_id, state)

    result.update({"customer_sentiment": tone, "customer_emotion": feeling, "language": language, "intent": prediction.get("intent"),
                   "intent_confidence": round(float(prediction.get("confidence", 0)), 3),
                   "intent_method": prediction.get("method"), "normalised": norm["normalised"],
                   "substitutions": norm["applied"], "negated": norm["negated"]})
    try:
        result["entities"] = rojak_ner.extract_entities(question)
    except Exception:
        result["entities"] = []
    if result.get("type") == "clarify" and not result["actions"]:
        labels = {
            "en": [("fabric", "Fabric"), ("fit", "Size & fit"), ("quality", "Stitching"), ("colour", "Colour")],
            "ms": [("fabric", "Kain"), ("fit", "Saiz"), ("quality", "Jahitan"), ("colour", "Warna")],
            "rojak": [("fabric", "Kain / fabric"), ("fit", "Saiz / fit"), ("quality", "Jahitan"), ("colour", "Warna / colour")],
        }
        result["suggestions"] = [{"aspect": key, "label": label} for key, label in labels.get(language, labels["en"])]
    else:
        result["suggestions"] = []
    return result


def pipeline_overview():
    """Plain-language description of the live pipeline for the admin dashboard."""
    try:
        ner = rojak_ner.model_status()
    except Exception as exc:
        ner = {"mode": "unavailable", "trained_model_loaded": False, "note": str(exc)}
    return {"ner": ner, "reviews": int(len(BOT.df)), "intents": sorted(dialogue.INTENT_EXAMPLES),
            "intent_examples": sum(len(v) for v in dialogue.INTENT_EXAMPLES.values()),
            "aspect_seed_examples": len(learning.SEED_EXAMPLES), "dictionary_entries": len(normaliser.dictionary())}


class Handler(BaseHTTPRequestHandler):
    def _customer(self):
        """Anonymous customer ID kept in a cookie so carts and orders survive refreshes and restarts."""
        try:
            cookie = SimpleCookie()
            cookie.load(self.headers.get("Cookie", ""))
            value = cookie.get("rojak_customer")
            if value and re.fullmatch(r"[A-Za-z0-9_-]{16,64}", value.value):
                return value.value, None
        except Exception:
            pass
        new = secrets.token_urlsafe(18)
        secure = "; Secure" if HOSTED else ""
        return new, f"rojak_customer={new}; SameSite=Lax; Path=/; Max-Age=31536000{secure}"

    def _json(self, status, payload, headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if getattr(self, "_set_cookie", None):
            self.send_header("Set-Cookie", self._set_cookie)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _shop_error(self, error):
        payload = {"error": str(error), "code": getattr(error, "code", "error")}
        if getattr(error, "fields", None):
            payload["fields"] = error.fields
        return self._json(400, payload)

    def _admin_authorized(self):
        try:
            cookie = SimpleCookie()
            cookie.load(self.headers.get("Cookie", ""))
            token = cookie.get("rojak_admin")
            return token is not None and hmac.compare_digest(token.value, ADMIN_TOKEN)
        except Exception:
            return False

    def _redirect(self, destination):
        self.send_response(302)
        self.send_header("Location", destination)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        self.customer_id, self._set_cookie = self._customer()
        if path in ("/admin", "/admin.html") and not self._admin_authorized():
            return self._redirect("/?admin=1")
        if path.startswith("/api/admin/") and not self._admin_authorized():
            return self._json(401, {"error": "Admin sign-in required"})
        if path == "/api/catalog":
            policies = shop.facts()["policies"]
            return self._json(200, {"products": PRODUCTS, "orders": shop.orders_for(self.customer_id),
                                    "cart": shop.cart(self.customer_id), "review_count": len(BOT.df),
                                    "policies": policies, "payment_methods": shop.PAYMENT_METHODS,
                                    "states": shop.MALAYSIAN_STATES, "facts": shop.facts()["products"]})
        if path == "/api/cart":
            return self._json(200, shop.cart(self.customer_id))
        if path == "/api/orders":
            return self._json(200, {"orders": shop.orders_for(self.customer_id)})
        if path.startswith("/api/orders/"):
            order = shop.get_order(path.rsplit("/", 1)[-1], self.customer_id)
            return self._json(200, order) if order else self._json(404, {"error": "Order not found"})
        if path == "/api/health":
            return self._json(200, {"ok": True, "reviews": len(BOT.df)})
        if path == "/api/admin/summary":
            return self._json(200, learning.summary())
        if path == "/api/admin/overview":
            return self._json(200, pipeline_overview())
        if path == "/api/admin/feedback":
            return self._json(200, {"feedback": learning.feedback_rows()})
        if path == "/api/admin/evaluation/latest":
            return self._json(200, {"evaluation": learning.latest_evaluation()})
        if path == "/api/admin/retrieval/latest":
            return self._json(200, {"evaluation": learning.latest_retrieval_evaluation(),
                                    "history": learning.retrieval_evaluation_history()})
        if path == "/api/admin/slang":
            return self._json(200, {"entries": normaliser.dictionary_rows()})
        if path == "/api/admin/tickets":
            return self._json(200, {"tickets": shop.tickets()})
        if path == "/api/admin/sentiment":
            return self._json(200, BOT.sentiment_analysis())
        if path == "/api/admin/topics":
            return self._json(200, BOT.lda_topics())
        if path == "/api/admin/language":
            return self._json(200, BOT.language_profile())
        if path == "/api/admin/ner/status":
            try:
                return self._json(200, rojak_ner.model_status())
            except Exception as exc:
                return self._json(503, {"error": str(exc)})
        if path == "/admin":
            path = "/admin.html"
        target = (PUBLIC / (path.lstrip("/") or "index.html")).resolve()
        if PUBLIC.resolve() not in target.parents or not target.is_file():
            self.send_error(404)
            return
        mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml",
                ".png": "image/png", ".jpg": "image/jpeg"}.get(target.suffix, "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime}; charset=utf-8" if mime.startswith("text") else mime)
        self.send_header("Content-Length", str(len(body)))
        if self._set_cookie and target.suffix == ".html":
            self.send_header("Set-Cookie", self._set_cookie)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.customer_id, self._set_cookie = self._customer()
        size = int(self.headers.get("Content-Length", "0"))
        limit = 20 * 1024 * 1024 if self.path == "/api/transcribe" else 100_000
        if size > limit:
            return self._json(413, {"error": "Request too large"})
        try:
            payload = json.loads(self.rfile.read(size) or b"{}")
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "Invalid JSON"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "Invalid JSON"})
        if self.path == "/api/admin/login":
            password = str(payload.get("password", ""))
            if not hmac.compare_digest(password, ADMIN_PASSWORD):
                return self._json(401, {"error": "Incorrect admin password"})
            return self._json(200, {"ok": True}, {
                "Set-Cookie": f"rojak_admin={ADMIN_TOKEN}; HttpOnly; SameSite=Strict; Path=/" + ("; Secure" if HOSTED else "")
            })
        if self.path == "/api/admin/logout":
            return self._json(200, {"ok": True}, {
                "Set-Cookie": "rojak_admin=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0" + ("; Secure" if HOSTED else "")
            })
        if self.path.startswith("/api/admin/") and not self._admin_authorized():
            return self._json(401, {"error": "Admin sign-in required"})
        try:
            if self.path == "/api/cart/add":
                return self._json(200, shop.add_to_cart(self.customer_id, payload.get("product_id"), payload.get("colour"),
                                                        payload.get("size"), payload.get("quantity", 1)))
            if self.path == "/api/cart/update":
                return self._json(200, shop.update_cart_item(self.customer_id, payload.get("line_id"), payload.get("quantity"),
                                                             payload.get("colour"), payload.get("size")))
            if self.path == "/api/cart/remove":
                return self._json(200, shop.remove_cart_item(self.customer_id, payload.get("line_id")))
            if self.path == "/api/checkout":
                return self._json(200, shop.checkout(self.customer_id, payload.get("details")))
            if self.path == "/api/orders/pay":
                return self._json(200, shop.pay(payload.get("order_id"), self.customer_id, payload.get("method")))
            if self.path == "/api/orders/cancel-payment":
                return self._json(200, shop.cancel_payment(payload.get("order_id"), self.customer_id, payload.get("method")))
            if self.path == "/api/orders/cancel":
                return self._json(200, shop.cancel_order(payload.get("order_id"), self.customer_id))
            if self.path == "/api/support":
                return self._json(200, shop.create_ticket(self.customer_id, payload.get("category"), payload.get("message"),
                                                          payload.get("order_id"), payload.get("contact")))
        except shop.ShopError as error:
            return self._shop_error(error)
        except (TypeError, ValueError):
            return self._json(400, {"error": "Invalid request"})
        if self.path == "/api/transcribe":
            try:
                started = time.perf_counter()
                result = transcribe_with_whisper(payload.get("audio", ""))
                result["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
                return self._json(200, result)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            except ImportError:
                return self._json(503, {"error": "Whisper is not installed yet. Run: pip install -r requirements.txt"})
            except Exception as exc:
                return self._json(500, {"error": "Whisper transcription failed: " + str(exc)})
        if self.path == "/api/chat":
            started = time.perf_counter()
            ui_lang = "ms" if payload.get("ui_lang") == "ms" else "en"
            result = respond(payload.get("message", ""), payload.get("context"), payload.get("session_id"),
                             self.customer_id, ui_lang, payload.get("confirm_correction"))
            result["response_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
            return self._json(200, result)
        if self.path == "/api/chat/reset":
            # Clears only this browser's conversation memory, never feedback, vocabulary or evaluations.
            return self._json(200, {"cleared": shop.clear_session(payload.get("session_id"))})
        if self.path == "/api/feedback":
            question = str(payload.get("question", "")).strip()[:1000]
            correction = str(payload.get("correction", "")).strip()[:2000]
            kind = payload.get("kind") if payload.get("kind") in learning.FEEDBACK_KINDS else "answer"
            slang_term = str(payload.get("slang_term") or "").strip()
            slang_meaning = str(payload.get("slang_meaning") or "").strip()
            if kind == "slang" and not (slang_term and slang_meaning):
                return self._json(400, {"error": "Please enter the word and what it means"})
            if kind != "slang" and not question:
                return self._json(400, {"error": "Question is required"})
            if kind == "answer" and not correction:
                return self._json(400, {"error": "Question and correction are required"})
            feedback_id = learning.submit_feedback(question or slang_term, correction, detects_aspect(question) if question else None,
                                                   kind=kind, reason=payload.get("reason"), answer=payload.get("answer"),
                                                   slang_term=slang_term, slang_meaning=slang_meaning)
            return self._json(200, {"saved": True, "id": feedback_id, "status": "pending",
                                    "note": "Saved for admin review; not used until approved"})
        if self.path == "/api/admin/review":
            try:
                learning.review_feedback(payload.get("id"), payload.get("decision"), payload.get("corrected_aspect") or None,
                                         payload.get("vocab_term"), payload.get("vocab_aspect"),
                                         payload.get("slang_term"), payload.get("slang_meaning"))
                if payload.get("decision") == "approved":
                    global BOT
                    BOT = load_bot()  # rebuild word + character TF-IDF matrices with approved vocabulary
                return self._json(200, {"saved": True, "summary": learning.summary()})
            except (ValueError, TypeError) as exc:
                return self._json(400, {"error": str(exc)})
        if self.path == "/api/admin/evaluate-retrieval":
            try:
                return self._json(200, {
                    **learning.evaluate_retrieval(BOT),
                    "history": learning.retrieval_evaluation_history()
                })
            except Exception as exc:
                return self._json(500, {"error": str(exc)})
        if self.path == "/api/admin/evaluate":
            try:
                return self._json(200, learning.evaluate_classifier())
            except Exception as exc:
                return self._json(500, {"error": str(exc)})
        if self.path == "/api/admin/emotion":
            sample = str(payload.get("text", "")).strip()[:500]
            if not sample:
                return self._json(400, {"error": "Enter a message to analyse."})
            return self._json(200, {"text": sample, **emotion.analyse(sample)})
        if self.path == "/api/admin/ner":
            sample = str(payload.get("text", "")).strip()[:500]
            if not sample:
                return self._json(400, {"error": "Enter a sentence to analyse."})
            try:
                return self._json(200, {"text": sample, "entities": rojak_ner.extract_entities(sample), **rojak_ner.model_status()})
            except Exception as exc:
                return self._json(503, {"error": str(exc)})
        return self._json(404, {"error": "Unknown endpoint"})


if __name__ == "__main__":
    if HOSTED and (not ADMIN_PASSWORD_FROM_ENV or ADMIN_PASSWORD == DEFAULT_ADMIN_PASSWORD):
        raise RuntimeError("Set ROJAK_ADMIN_PASSWORD to a unique password before hosting publicly")
    host = "0.0.0.0" if HOSTED else "127.0.0.1"
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Rojak Wardrobe listening on {host}:{port}", flush=True)
    if ADMIN_PASSWORD_FROM_ENV:
        print("Admin password: configured through ROJAK_ADMIN_PASSWORD", flush=True)
    else:
        print(f"Admin password: {DEFAULT_ADMIN_PASSWORD} (set ROJAK_ADMIN_PASSWORD to use a different one)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
