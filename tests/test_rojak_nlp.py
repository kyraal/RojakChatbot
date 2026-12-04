"""Regression tests for Rojak normalisation and domain NER.

Run with: python -m pytest -q
"""
import learning
import rojak_ner


def test_size_and_saiz_share_fit_normalisation():
    assert learning.normalize_rojak("size chart") == learning.normalize_rojak("saiz chart")


def test_jahitan_and_typo_variants_map_to_quality():
    assert learning.normalize_rojak("jahitan kemas") == "quality quality"
    assert learning.normalize_rojak("jahitn") == "quality"
    assert learning.normalize_rojak("loose stitching") == "quality quality"


def test_known_material_typos_map_to_fabric():
    assert learning.normalize_rojak("matarial") == "fabric"
    assert learning.normalize_rojak("comftable") == "fabric"


def test_repeated_letter_typo_is_corrected_conservatively():
    assert learning.normalize_rojak("ketattt") == "fit"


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
