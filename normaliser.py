"""Rojak short-form, slang and typo normalisation.

Stage 1 of the chatbot pipeline. The customer's original message is never
changed; a normalised copy is produced for intent detection and retrieval.

1. Protected tokens (order IDs, parcel codes, product IDs, sizes, catalogue
   colours, capitalised names) are never rewritten.
2. Approved dictionary entries (data/normalisation_dictionary.csv plus
   admin-approved slang from the learning loop) are applied silently.
3. Negation words are normalised and their scope is recorded, so "tak panas"
   is not read as "panas".
4. Unknown words are compared with the shop vocabulary using Damerau-Levenshtein
   distance and the surrounding words. Corrections that are not approved are
   returned as suggestions for the customer to confirm, never applied silently.
"""
from __future__ import annotations

import csv
from difflib import SequenceMatcher
from pathlib import Path
import re

import learning
import shop

ROOT = Path(__file__).resolve().parent
DICTIONARY_PATH = ROOT / "data" / "normalisation_dictionary.csv"
REVIEWS_PATH = ROOT / "data" / "dataset.csv"

NEGATORS = {"tak", "not", "no", "bukan", "jangan", "never", "tiada", "don't", "dont", "isn't", "doesn't", "won't"}
# Words skipped when finding the word a negator applies to.
NEGATION_SKIP = {"berapa", "sangat", "terlalu", "too", "very", "so", "la", "lah", "ni", "tu", "dia", "nya",
                 "ada", "a", "the", "be", "is", "really", "berapa", "begitu", "brapa", "pun", "je", "nak", "mau"}

ORDER_ID_RE = re.compile(r"\bRJ-\d{6}-\d{4}\b", re.IGNORECASE)
PROTECTED_PATTERNS = [
    ORDER_ID_RE,
    re.compile(r"\bMYX\d{6,}\b", re.IGNORECASE),
    re.compile(r"\bBM-\d{3}\b", re.IGNORECASE),
    re.compile(r"\b(?:XXS|XXL|XS|XL|S|M|L)\b"),
]

# Correction targets, grouped by topic so surrounding words can decide.
DOMAIN_GROUPS = {
    "order": ["order", "orders", "status", "parcel", "tracking", "cancel", "payment", "pay", "cart", "total",
              "checkout", "delivery", "shipping", "refund", "return", "exchange", "pesanan", "bayar", "bayaran",
              "batal", "pulang", "penghantaran", "harga", "price", "sampai", "courier", "receipt", "missing"],
    "product": ["size", "saiz", "colour", "color", "warna", "fabric", "material", "kain", "stitching", "jahitan",
                "quality", "kualiti", "cotton", "comfortable", "selesa", "breathable", "measurement", "ukuran",
                "chart", "kurung", "kurta", "baju", "classic", "modern", "essential", "panas", "sejuk", "lembut",
                "longgar", "ketat", "labuh", "linen", "crepe", "satin", "wash", "basuh", "iron", "gosok"],
    "style": ["recommend", "cadang", "cadangan", "raya", "wedding", "kenduri", "office", "casual", "budget",
              "occasion", "majlis", "formal", "dinner"],
}
DOMAIN_WORD_GROUP = {word: group for group, words in DOMAIN_GROUPS.items() for word in words}

_CACHE = {}


def damerau_levenshtein(a, b):
    """Optimal string alignment distance (insert, delete, substitute, swap)."""
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def seed_dictionary():
    """Read the editable CSV dictionary: term -> (normalised, category)."""
    stamp = DICTIONARY_PATH.stat().st_mtime
    if _CACHE.get("seed_stamp") != stamp:
        entries = {}
        with DICTIONARY_PATH.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                term = (row.get("term") or "").strip().lower()
                target = (row.get("normalised") or "").strip().lower()
                if term and target:
                    entries[term] = {"normalised": target, "category": (row.get("category") or "").strip(),
                                     "source": "seed dictionary"}
        _CACHE.update(seed_stamp=stamp, seed=entries)
    return dict(_CACHE["seed"])


def dictionary():
    """Seed dictionary plus admin-approved slang (approved entries win)."""
    entries = seed_dictionary()
    for row in learning.approved_slang():
        entries[row["term"]] = {"normalised": row["normalised"], "category": "approved slang",
                                "source": f"feedback #{row['source_feedback_id']}" if row.get("source_feedback_id") else "admin"}
    for typo, correct in learning.TYPO_CORRECTIONS.items():
        entries.setdefault(typo, {"normalised": correct, "category": "typo", "source": "known typo list"})
    return entries


def catalogue_words():
    words = set()
    for item in shop.PRODUCTS:
        words.update(re.findall(r"[a-z]+", item["name"].lower()))
        for colour in item["colours"]:
            words.update(re.findall(r"[a-z]+", colour["name"].lower()))
            words.update(colour["base"])
    return words


def known_words():
    """Words that are never treated as typos: review corpus, dictionary, catalogue and common English."""
    if "known" not in _CACHE:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        words = set(ENGLISH_STOP_WORDS) | set(DOMAIN_WORD_GROUP) | catalogue_words()
        words |= set(learning.DEFAULT_VOCAB) | set(learning.LEXICAL_NORMALIZATION) | set(learning.LEXICAL_NORMALIZATION.values())
        words |= {w for phrase, _ in learning.SEED_EXAMPLES for w in re.findall(r"[a-z]+", phrase)}
        try:
            with REVIEWS_PATH.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    words.update(re.findall(r"[a-z]+", str(row.get("Review", "")).lower()))
        except OSError:
            pass
        common = ROOT / "data" / "common_words.txt"
        if common.exists():
            for line in common.read_text(encoding="utf-8").splitlines():
                if not line.lstrip().startswith("#"):
                    words.update(line.lower().split())
        words |= {
            "hi", "hello", "hai", "thanks", "bye", "yes", "ya", "yup", "okay", "please", "want", "need", "add",
            "remove", "change", "show", "view", "check", "where", "when", "what", "which", "how", "much", "many",
            "tukar", "buang", "tambah", "masuk", "tengok", "semak", "mana", "bila", "berapa", "jumlah", "boleh",
            "later", "kemudian", "nanti", "staff", "help", "tolong", "suggest", "recommend", "blue", "green", "red",
            "black", "pink", "beige", "white", "maroon", "purple", "item", "items", "one", "this", "that", "it",
            "biru", "hijau", "merah", "hitam", "putih", "krim", "emas", "ungu", "wear", "pakai", "buy", "beli",
            "ewallet", "fpx", "cod", "online", "banking", "bank", "cash", "lepas", "dah", "belum", "lagi",
        }
        _CACHE["known"] = words
    return _CACHE["known"]


MALAY_PREFIXES = ("memper", "meng", "meny", "mem", "men", "me", "peng", "pem", "pen", "pe", "ber", "ter", "di", "se", "ke")
MALAY_SUFFIXES = ("kannya", "kanlah", "nya", "kan", "lah", "kah", "pun", "an", "i")


def is_affixed_known(word):
    """Light Malay affix stripping: cadangkan → cadang, pemakaian → pakai, dibasuh → basuh."""
    known = known_words()
    candidates = {word}
    for suffix in MALAY_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            candidates.add(word[:-len(suffix)])
    for stem in list(candidates):
        for prefix in MALAY_PREFIXES:
            if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
                candidates.add(stem[len(prefix):])
    return any(c in known or c in DOMAIN_WORD_GROUP for c in candidates if c != word)


def _protected_spans(text):
    spans = []
    for pattern in PROTECTED_PATTERNS:
        spans.extend(match.span() for match in pattern.finditer(text))
    lowered = text.lower()
    for item in shop.PRODUCTS:
        for colour in item["colours"]:
            for match in re.finditer(re.escape(colour["name"].lower()), lowered):
                spans.append(match.span())
    return spans


def _inside(span, spans):
    return any(start <= span[0] and span[1] <= end for start, end in spans)


def _group_of_context(tokens, index):
    groups = []
    for neighbour in tokens[max(0, index - 3):index] + tokens[index + 1:index + 4]:
        group = DOMAIN_WORD_GROUP.get(neighbour)
        if group:
            groups.append(group)
    return max(set(groups), key=groups.count) if groups else None


def suggest_corrections(word, context_group=None):
    """Rank plausible corrections for an unknown word using spelling and context."""
    candidates = []
    limit = 1 if len(word) <= 6 else 2
    for target, group in DOMAIN_WORD_GROUP.items():
        if abs(len(target) - len(word)) > limit or target == word:
            continue
        distance = damerau_levenshtein(word, target)
        if distance > limit:
            continue
        similarity = SequenceMatcher(None, word, target).ratio()
        if similarity < 0.72:
            continue
        score = similarity + (0.15 if context_group and group == context_group else 0.0) - 0.05 * distance
        candidates.append({"word": target, "score": round(score, 3), "distance": distance, "group": group})
    candidates.sort(key=lambda c: (-c["score"], c["word"]))
    if not candidates:
        return []
    best = candidates[0]["score"]
    plausible = []
    for candidate in candidates:
        if candidate["score"] < best - 0.08:
            break
        # order / orders or bayar / bayaran are one choice, not two.
        if any(candidate["word"].startswith(kept["word"]) or kept["word"].startswith(candidate["word"]) for kept in plausible):
            continue
        plausible.append(candidate)
    return plausible[:2]


def normalise(text, confirmed=None):
    """Return the original text, a normalised copy, the substitutions and the negation scope."""
    original = " ".join(str(text or "").split())
    entries = dictionary()
    confirmed = {str(k).lower(): str(v).lower() for k, v in (confirmed or {}).items()}
    protected = _protected_spans(original)
    token_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9']*")
    matches = list(token_re.finditer(original))
    lowered = [m.group().lower() for m in matches]
    pieces, applied, protected_tokens, typos = [], [], [], []
    position = 0
    out_tokens = []
    for index, match in enumerate(matches):
        token, low = match.group(), lowered[index]
        pieces.append(original[position:match.start()])
        position = match.end()
        replacement = low
        if _inside(match.span(), protected):
            protected_tokens.append(token)
            replacement = token
        elif low == "x":
            previous = lowered[index - 1] if index else ""
            following = lowered[index + 1] if index + 1 < len(lowered) else ""
            if previous.isdigit() or following.isdigit() or previous in ("size", "saiz"):
                replacement = low
            else:
                replacement = "tak"
                applied.append({"from": token, "to": "tak", "source": "seed dictionary", "category": "negation"})
        elif token[:1].isupper() and index > 0 and not token.isupper() and low not in entries and low not in known_words():
            # A capitalised unknown word mid-sentence is treated as a name.
            protected_tokens.append(token)
            replacement = token
        elif low in confirmed:
            replacement = confirmed[low]
            applied.append({"from": token, "to": replacement, "source": "confirmed in chat", "category": "typo"})
        elif low in entries:
            replacement = entries[low]["normalised"]
            if replacement != low:
                applied.append({"from": token, "to": replacement, "source": entries[low]["source"],
                                "category": entries[low]["category"]})
        elif (low.isalpha() and len(low) >= 4 and low not in known_words() and not is_affixed_known(low)):
            suggestions = suggest_corrections(low, _group_of_context(lowered, index))
            squeezed = re.sub(r"(.)\1+", r"\1", low)
            if len(suggestions) == 1 and re.sub(r"(.)\1+", r"\1", suggestions[0]["word"]) == squeezed:
                # A doubled letter ("orderr") has one obvious fix: apply it without asking.
                replacement = suggestions[0]["word"]
                applied.append({"from": token, "to": replacement, "source": "repeated letter", "category": "typo"})
            elif suggestions:
                typos.append({"token": token, "start": match.start(), "end": match.end(),
                              "candidates": [s["word"] for s in suggestions]})
        pieces.append(replacement)
        out_tokens.append(replacement.lower())
    pieces.append(original[position:])
    normalised = "".join(pieces)

    words = re.findall(r"[a-z0-9']+", normalised.lower())
    negated = []
    for index, word in enumerate(words):
        if word in NEGATORS:
            for following in words[index + 1:index + 4]:
                if following in NEGATORS or following in NEGATION_SKIP:
                    continue
                negated.append(following)
                break
    features = " ".join(f"NOT_{word}" for word in negated)
    return {"original": original, "normalised": normalised, "applied": applied, "negated": negated,
            "negation_features": features, "protected": protected_tokens, "typos": typos}


def has_term(result, term):
    """True when a term is present and not negated ("tak panas" does not contain panas)."""
    words = re.findall(r"[a-z0-9']+", result["normalised"].lower())
    return term in words and term not in result["negated"]


def apply_correction(text, token, replacement):
    """Replace one exact token in the original text (used after customer confirmation)."""
    return re.sub(r"(?<![\w-])" + re.escape(token) + r"(?![\w-])", replacement, text, count=1)


def dictionary_rows():
    """Rows for the admin dashboard: every mapping and where it came from."""
    rows = [{"term": term, **entry} for term, entry in dictionary().items() if entry["normalised"] != term]
    return sorted(rows, key=lambda r: (r["source"] == "seed dictionary", r["source"] == "known typo list", r["term"]))
