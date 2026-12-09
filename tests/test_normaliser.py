"""Short forms, negation, protected tokens, typo detection and the slang learning loop."""
import learning
import normaliser


def test_short_forms_are_expanded_but_the_original_is_kept():
    result = normaliser.normalise("Sy nk tgk bju ni, brp harga?")
    assert result["original"] == "Sy nk tgk bju ni, brp harga?"
    assert result["normalised"] == "saya nak tengok baju ni, berapa harga?"
    assert {item["from"].lower() for item in result["applied"]} >= {"sy", "nk", "tgk", "bju", "brp"}


def test_size_and_status_typos_from_the_dictionary_are_silent():
    result = normaliser.normalise("sze chart and order statu")
    assert "size chart" in result["normalised"] and "status" in result["normalised"]
    assert result["typos"] == []


def test_negation_is_preserved_and_scoped():
    result = normaliser.normalise("kain ni tak panas")
    assert "tak panas" in result["normalised"]
    assert result["negated"] == ["panas"] and "NOT_panas" in result["negation_features"]
    assert not normaliser.has_term(result, "panas")
    assert normaliser.has_term(normaliser.normalise("kain ni panas"), "panas")


def test_x_is_negation_only_in_context():
    assert normaliser.normalise("x panas")["normalised"] == "tak panas"
    assert normaliser.normalise("tk sampai lagi")["negated"] == ["sampai"]
    assert normaliser.normalise("2 x 3")["normalised"] == "2 x 3"
    assert "XL" in normaliser.normalise("ada size XL?")["normalised"]


def test_protected_tokens_are_never_changed():
    text = "Order RJ-261120-1042 parcel MYX782641905 for BM-101 size XS in Royal Blue & Gold for Aisyah"
    result = normaliser.normalise(text)
    for token in ("RJ-261120-1042", "MYX782641905", "BM-101", "XS", "Royal Blue & Gold", "Aisyah"):
        assert token in result["normalised"]
    assert result["typos"] == []


def test_unknown_word_with_two_plausible_corrections_asks_for_both():
    typos = normaliser.normalise("carcel my order")["typos"]
    assert typos and set(typos[0]["candidates"]) == {"cancel", "parcel"}


def test_unknown_word_with_one_correction_is_suggested_not_applied():
    result = normaliser.normalise("is the kian soft")
    assert result["typos"][0]["candidates"] == ["kain"]
    assert "kian" in result["normalised"]


def test_valid_rojak_words_are_not_flagged():
    for text in ("kain ni kurang selesa", "wanna check this", "jahitan dia kemas gila", "gempak"):
        assert normaliser.normalise(text)["typos"] == [], text


def test_confirmed_correction_is_reused_without_asking_again():
    result = normaliser.normalise("is the kian soft", confirmed={"kian": "kain"})
    assert result["typos"] == [] and "kain" in result["normalised"]


def test_slang_suggestion_needs_admin_approval_before_use():
    assert normaliser.normalise("baju ni ganu")["normalised"] == "baju ni ganu"
    feedback_id = learning.submit_feedback("baju ni ganu", "", kind="slang", slang_term="ganu", slang_meaning="cantik")
    assert normaliser.normalise("baju ni ganu")["normalised"] == "baju ni ganu"  # still pending
    learning.review_feedback(feedback_id, "approved")
    assert normaliser.normalise("baju ni ganu")["normalised"] == "baju ni cantik"
    row = next(r for r in normaliser.dictionary_rows() if r["term"] == "ganu")
    assert row["source"] == f"feedback #{feedback_id}" and row["category"] == "approved slang"


def test_rejected_slang_is_never_used():
    feedback_id = learning.submit_feedback("best gila", "", kind="slang", slang_term="gila", slang_meaning="sangat")
    learning.review_feedback(feedback_id, "rejected")
    assert "gila" in normaliser.normalise("best gila")["normalised"]
    assert learning.approved_slang() == []
