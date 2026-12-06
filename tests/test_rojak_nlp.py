"""Regression tests for Rojak normalisation and domain NER.

Run with: python -m pytest -q
"""
import learning
import rojak_ner


def test_size_and_saiz_share_fit_normalisation():
    assert learning.normalize_rojak("size chart") == learning.normalize_rojak("saiz chart")


def test_jahitan_and_typo_variants_map_to_quality():
    assert learning.normalize_rojak("jahitan kemas").startswith("stitching neat")
    assert learning.normalize_rojak("jahitn").startswith("stitching")
    assert learning.normalize_rojak("loose stitching").startswith("loose stitching")


def test_known_material_typos_map_to_fabric():
    assert learning.normalize_rojak("matarial").startswith("fabric")
    assert learning.normalize_rojak("comftable").startswith("comfortable")


def test_repeated_letter_typo_is_corrected_conservatively():
    assert learning.normalize_rojak("ketattt").startswith("tight")


def test_unknown_rojak_word_is_preserved():
    assert "gempak" in learning.normalize_rojak("gempak")


def test_language_classifier_handles_clear_examples():
    from nlp_engine import classify_language
    assert classify_language("Saya suka kain ini dan baju cantik") == "ms"
    assert classify_language("The fabric is soft and comfortable") == "en"
    assert classify_language("Kain ni soft and comfortable") == "rojak"


def test_entity_ruler_extracts_size_colour_material_and_platform():
    entities = rojak_ner.extract_entities(
        "Saiz M Baju Kurung warna Royal Blue, material cotton, beli dekat Shopee."
    )
    labels = {item["label"] for item in entities}
    assert {"SIZE", "PRODUCT", "COLOUR", "MATERIAL", "PLATFORM"} <= labels



def test_rojak_normalization_preserves_negation_and_context_words():
    value = learning.normalize_rojak("Kain ni tak panas, jahitan tak kemas.")
    assert "fabric" in value
    assert "not" not in value
    assert "tak" in value
    assert "hot" in value
    assert "stitching" in value
    assert "neat" in value


def test_classifier_adds_aspect_features_without_erasing_question():
    value = learning._normalize_with_vocab("Saiz M ngam tak?", learning.DEFAULT_VOCAB)
    assert "size" in value
    assert "fit" in value
    assert "aspect_fit" in value
