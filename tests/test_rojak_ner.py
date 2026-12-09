import rojak_ner


def test_spacy_entity_ruler_extracts_bilingual_domain_entities():
    rojak_ner._NLP = None
    rojak_ner._MODE = "not_loaded"
    entities = rojak_ner.extract_entities("Saiz M Baju Kurung warna Royal Blue, material cotton, beli dekat Shopee.")
    pairs = {(item["text"].lower(), item["label"]) for item in entities}
    assert ("saiz m", "SIZE") in pairs
    assert ("baju kurung", "PRODUCT") in pairs
    assert ("royal blue", "COLOUR") in pairs
    assert ("cotton", "MATERIAL") in pairs
    assert ("shopee", "PLATFORM") in pairs


def test_ner_does_not_label_are_as_a_colour():
    rojak_ner._NLP = None
    rojak_ner._MODE = "not_loaded"
    assert rojak_ner.extract_entities("Who are you?") == []


def test_ner_returns_empty_for_blank_input():
    assert rojak_ner.extract_entities("   ") == []
