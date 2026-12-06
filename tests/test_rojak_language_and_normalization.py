import pandas as pd

import learning
from nlp_engine import ReviewAssistant, classify_language


def make_reviews():
    return pd.DataFrame([
        {"review": "Kain ni sangat selesa and soft", "review_id": "1", "rating": 5, "author": "x", "sentiment": "positive"},
        {"review": "The fabric feels soft and comfortable", "review_id": "2", "rating": 5, "author": "x", "sentiment": "positive"},
        {"review": "Saiz M ngam dengan badan", "review_id": "3", "rating": 4, "author": "x", "sentiment": "positive"},
        {"review": "Jahitan kemas, but delivery lambat", "review_id": "4", "rating": 3, "author": "x", "sentiment": "neutral"},
    ])


def test_language_classifier_distinguishes_english_malay_and_rojak():
    assert classify_language("Kain ni sangat selesa dan cantik") == "ms"
    assert classify_language("The fabric feels soft and comfortable") == "en"
    assert classify_language("Kain ni soft and comfortable") == "rojak"
    assert classify_language("123 !!!") == "uncertain"


def test_language_profile_counts_all_reviews():
    profile = ReviewAssistant(make_reviews()).language_profile()
    assert profile["total_reviews"] == 4
    assert sum(profile["counts"].values()) == 4
    assert set(profile["percentages"]) == set(profile["counts"])


def test_normalizer_handles_size_jahitan_and_common_typos():
    normalized = learning._normalize_with_vocab(
        "Is the szie chart accurate? Jahitn kemas ke? Is this matarial breathable?",
        learning.DEFAULT_VOCAB
    )
    assert "aspect_fit" in normalized
    assert "aspect_quality" in normalized
    assert "aspect_fabric" in normalized


def test_common_typos_are_corrected_conservatively():
    assert learning._correct_known_typos("matarial jahitn delivry") == "material jahitan delivery"
    # Unrelated terms are not force-corrected to a domain word.
    assert learning._correct_known_typos("xylophone") == "xylophone"



def test_language_classifier_recognises_common_rojak_adjectives():
    assert classify_language("Kain ni comfy and soft") == "rojak"
    assert classify_language("Jahitan neat tak?") == "rojak"
