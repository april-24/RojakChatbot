"""Customer emotion detection for English, Malay and Rojak chat messages.

Hybrid of three signals:
1. A TF-IDF + Logistic Regression sentiment classifier trained on the review
   corpus (star ratings as proxy labels: 1-2 negative, 3 neutral, 4-5 positive).
2. A bilingual cue lexicon (frustration, anger, disappointment, happiness) that
   respects negation from the normaliser ("tak puas hati" is negative,
   "tak lambat" is not a delay complaint).
3. Intensity signals: repeated "!" / "?!", words in CAPITALS, stretched letters
   ("lamaaaa", "sooo"), angry emojis.

The result is a label (negative / neutral / positive), an emotion
(frustrated / angry / disappointed / happy / neutral), an intensity between 0
and 1, and the cues that triggered it, so every decision can be explained.
"""
from __future__ import annotations

import re
import threading

import normaliser

_LOCK = threading.Lock()
_MODEL = {}

CUES = {
    "frustrated": [
        r"so long", r"too long", r"long time", r"still (not|haven'?t|no|waiting)", r"haven'?t (receive|arrive|deliver|got|get)\w*",
        r"havent", r"not (yet )?(arrive|receive|deliver)\w*", r"waited", r"waiting", r"\bwait\w*", r"\blate\b", r"\bdelay\w*",
        r"lama (sangat|gila|dah)", r"lambat", r"lewat", r"belum (sampai|terima|dapat)", r"tak sampai", r"tunggu", r"dah (seminggu|sebulan|lama)",
        r"where is my", r"mana barang", r"bila nak sampai", r"why (haven'?t|havent|not|so|is it)", r"kenapa (belum|tak|lambat|lama)",
        r"fed up", r"\bpenat\b", r"sabar", r"no (reply|response|update)", r"takde (update|reply|respon)",
    ],
    "angry": [
        r"\bangry\b", r"\bmarah\b", r"geram", r"bengang", r"\bworst\b", r"\bterrible\b", r"\bhorrible\b", r"\buseless\b", r"\bscam\w*",
        r"\btipu\b", r"\bpenipu\b", r"\bridiculous\b", r"\bunacceptable\b", r"\bnonsense\b", r"\bhampeh\b", r"\bbodoh\b", r"\bsial\b",
        r"menyampah", r"sakit hati", r"\bwtf\b", r"\bdamn\b", r"report (you|kat)", r"never (buy|order) again", r"tak nak beli lagi",
        r"refund (my|me|now)", r"nak refund", r"\bcomplain\w*",
    ],
    "disappointed": [
        r"disappoint\w*", r"kecewa", r"tak puas hati", r"not (happy|satisfied|good)", r"unhappy", r"\bsad\b", r"\bsedih\b",
        r"not as (described|expected|pictured)", r"tak sama (macam|dengan) gambar", r"different from (the )?picture", r"\bteruk\b",
        r"\bbad\b", r"\bpoor\b", r"\bcheap quality\b", r"\brosak\b", r"\bkoyak\b", r"\bdamaged\b", r"\bwrong\b", r"\bsalah\b", r"\bmissing\b", r"\bhilang\b",
    ],
    "happy": [
        r"\bthank\w*", r"\btq\b", r"terima kasih", r"\blove\b", r"\bsuka\b", r"\bbest\b", r"\bcantik\b", r"\blawa\b", r"puas hati",
        r"\bhappy\b", r"\bgreat\b", r"\bawesome\b", r"\bterbaik\b", r"\bmantap\b", r"\bperfect\b", r"\bamazing\b", r"\bsyok\b", r"\bnice\b",
    ],
}
NEGATED_FLIPS = {"happy", "satisfied", "good", "puas", "suka", "best", "cantik", "lawa", "nice", "great", "perfect"}
ANGRY_EMOJI = "😡😠🤬😤💢👿"
SAD_EMOJI = "😞😢😭☹🙁😔😩😫🥲"
HAPPY_EMOJI = "😊😍🥰😁😄😀👍❤💕🙏✨"


def _classifier():
    """Sentiment classifier trained on all rating-labelled reviews (lazy, trained once)."""
    if "model" in _MODEL:
        return _MODEL["model"]
    with _LOCK:
        if "model" not in _MODEL:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import FeatureUnion, Pipeline
            import nlp_engine
            from pathlib import Path
            reviews = nlp_engine.load_reviews(Path(__file__).resolve().parent / "data" / "dataset.csv")
            data = reviews[reviews.sentiment.isin(["positive", "neutral", "negative"])]
            model = Pipeline([
                ("features", FeatureUnion([
                    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=25000)),
                ])),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ])
            model.fit(data.review.astype(str).map(nlp_engine.clean_text), data.sentiment)
            _MODEL["model"] = model
            _MODEL["training_examples"] = int(len(data))
    return _MODEL["model"]


def intensity_signals(text):
    """Punctuation, capitals, stretched letters and emojis that show how strongly something is felt."""
    exclaims = text.count("!")
    caps = [w for w in re.findall(r"\b[A-Z]{3,}\b", text) if w not in {"COD", "FPX", "RM", "XL", "XS", "BM", "MYX"} and not w.startswith("RJ")]
    stretched = re.findall(r"\b\w*([a-z])\1{2,}\w*\b", text.lower())
    angry = sum(text.count(e) for e in ANGRY_EMOJI)
    sad = sum(text.count(e) for e in SAD_EMOJI)
    score = min(1.0, 0.12 * min(exclaims, 6) + 0.15 * min(len(caps), 3) + 0.1 * min(len(stretched), 2) + 0.2 * min(angry, 2) + 0.1 * min(sad, 2)
                + (0.1 if "?!" in text or "!?" in text else 0.0))
    signals = []
    if exclaims >= 2:
        signals.append(f"{exclaims} exclamation marks")
    if caps:
        signals.append("capitals: " + ", ".join(caps[:3]))
    if stretched:
        signals.append("stretched words")
    if angry:
        signals.append("angry emoji")
    if sad:
        signals.append("sad emoji")
    return score, signals, {"angry_emoji": angry, "sad_emoji": sad, "happy_emoji": sum(text.count(e) for e in HAPPY_EMOJI)}


def analyse(text, norm=None, use_classifier=True, use_cues=True):
    """Hybrid emotion analysis. The two switches exist so the evaluation can compare each part on its own."""
    text = str(text or "")
    norm = norm or normaliser.normalise(text)
    lower = re.sub(r"([a-z])\1{2,}", r"\1", norm["normalised"].lower())  # "lamaaaa" → "lama" for cue matching
    negated = set(norm.get("negated", []))
    hits = {}
    for emotion, patterns in CUES.items():
        found = [m.group(0) for p in patterns for m in [re.search(p, lower)] if m]
        if emotion == "happy":
            kept = []
            for cue in found:
                if any(word in negated for word in re.findall(r"\w+", cue)):
                    hits.setdefault("disappointed", []).append("not " + cue)  # "not happy", "tak puas hati"
                else:
                    kept.append(cue)
            found = kept
        if emotion == "frustrated":
            found = [cue for cue in found if not any(word in negated for word in re.findall(r"\w+", cue) if word in ("lambat", "lama", "late"))]
        if found:
            hits.setdefault(emotion, []).extend(found)
    intensity, signals, emoji = intensity_signals(text)
    probs = {}
    if use_classifier:
        try:
            model = _classifier()
            probs = dict(zip(model.classes_, model.predict_proba([lower])[0]))
        except Exception:
            probs = {}
    if not use_cues:
        label = max(probs, key=probs.get) if probs else "neutral"
        emotion = {"negative": "disappointed", "positive": "happy"}.get(label, "neutral")
        return {"label": label, "emotion": emotion, "intensity": 0.0, "cues": [], "classifier": {k: round(float(v), 2) for k, v in probs.items()}}
    negative_cues = sum(len(hits.get(k, [])) for k in ("frustrated", "angry", "disappointed")) + emoji["angry_emoji"] + emoji["sad_emoji"]
    positive_cues = len(hits.get("happy", [])) + emoji["happy_emoji"]
    score = (negative_cues - positive_cues) + 1.2 * (probs.get("negative", 0) - probs.get("positive", 0))
    if negative_cues:
        score += 1.5 * intensity  # shouting makes a complaint stronger, not a neutral question
    if score >= 0.9 or (negative_cues and intensity >= 0.3):
        label = "negative"
    elif score <= -0.9 and positive_cues:
        label = "positive"
    else:
        label = "neutral"
    if label == "negative":
        if hits.get("angry") or emoji["angry_emoji"] or intensity >= 0.7:
            emotion = "angry"
        elif hits.get("frustrated"):
            emotion = "frustrated"
        else:
            emotion = "disappointed"
        level = min(1.0, 0.35 + 0.15 * negative_cues + 0.6 * intensity)
    elif label == "positive":
        emotion, level = "happy", min(1.0, 0.4 + 0.15 * positive_cues + 0.3 * intensity)
    else:
        emotion, level = "neutral", 0.0
    cues = list(dict.fromkeys(cue for k in ("angry", "frustrated", "disappointed", "happy") for cue in hits.get(k, [])))[:6] + signals
    return {"label": label, "emotion": emotion, "intensity": round(level, 2), "cues": cues,
            "classifier": {k: round(float(v), 2) for k, v in probs.items()}}


OPENINGS = {
    "frustrated": ("I'm really sorry for the wait. I understand how frustrating it is to keep waiting. ",
                   "Maaf sangat atas kelewatan ini. Saya faham memang mengecewakan bila perlu menunggu lama. ",
                   "Sorry sangat sebab lambat. I faham memang frust kena tunggu lama. "),
    "angry": ("I'm very sorry, and I understand you're upset. Let me help sort this out right away. ",
              "Saya mohon maaf, dan saya faham anda sedang marah. Biar saya bantu selesaikan segera. ",
              "Sorry sangat, I faham you tengah geram. Jom I tolong settle cepat. "),
    "disappointed": ("I'm sorry this didn't meet your expectations. ", "Maaf kerana ini tidak seperti yang anda harapkan. ",
                     "Sorry sebab tak macam yang you expect. "),
    "happy": ("Glad to hear that! ", "Gembira mendengarnya! ", "Happy dengar macam tu! "),
}


def opening(result, lang):
    lines = OPENINGS.get(result["emotion"])
    if not lines:
        return ""
    return lines[{"en": 0, "ms": 1, "rojak": 2}.get(lang, 0)]
