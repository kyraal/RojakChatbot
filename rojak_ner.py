"""spaCy-based NER for English, Bahasa Melayu and Malaysian Rojak enquiries.

The runtime combines a trainable spaCy NER model (when trained locally) with
an EntityRuler for high-precision domain vocabulary. The rule component is a
fallback/augmentation, not a substitute for evaluating the statistical model.
"""
from __future__ import annotations

from pathlib import Path
import threading

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "rojak_ner"
_LABELS = ("PRODUCT", "COLOUR", "SIZE", "MATERIAL", "PLATFORM")
# A small post-processing guard for obvious statistical NER false positives.
_NON_ENTITY_WORDS = {
    "a", "an", "the", "i", "you", "your", "we", "they", "he", "she", "it",
    "who", "what", "where", "when", "why", "how", "is", "am", "are", "was",
    "were", "be", "been", "being", "do", "does", "did", "can", "could",
    "would", "should", "and", "or", "but", "to", "of", "for", "with", "from",
    "in", "on", "at", "by", "about"
}
_LOCK = threading.Lock()
_NLP = None
_MODE = "not_loaded"

PATTERNS = {
    "PRODUCT": [
        "baju melayu", "baju kurung", "kurta", "baju", "seluar",
        "traditional outfit", "traditional wear", "baju melayu", "baju kurung moden"
    ],
    "COLOUR": [
        "royal blue", "royal blue & gold", "deep burgundy", "crimson red",
        "emerald green", "emerald green & gold", "pearl beige", "pearl beige & gold",
        "forest green", "dusty rose", "midnight black", "sapphire blue", "dusty green",
        "nude cream", "dark blue", "light blue", "navy blue",
        "blue", "biru", "merah", "hitam", "black", "white", "putih",
        "hijau", "green", "pink", "merah jambu", "maroon", "burgundy",
        "grey", "gray", "kelabu", "gold", "emas", "cream", "purple",
        "ungu", "brown", "coklat"
    ],
    "SIZE": [
        "size xs", "size s", "size m", "size l", "size xl", "size xxl",
        "saiz xs", "saiz s", "saiz m", "saiz l", "saiz xl", "saiz xxl",
        "ukuran xs", "ukuran s", "ukuran m", "ukuran l", "ukuran xl",
        "size 1", "size 2", "size 3", "size 4", "size 5", "size 6", "size 7", "size 8",
        "saiz 1", "saiz 2", "saiz 3", "saiz 4", "saiz 5", "saiz 6", "saiz 7", "saiz 8"
    ],
    "MATERIAL": [
        "cotton", "kapas", "satin", "silk", "sutera", "crepe", "chiffon",
        "polyester", "linen", "jersey", "viscose", "rayon", "denim",
        "kain cotton", "cotton fabric", "cotton blend", "kain kapas", "cotton satin"
    ],
    "PLATFORM": ["shopee", "tiktok shop", "lazada"]
}


def _build_patterns():
    return [
        {"label": label, "pattern": phrase}
        for label, phrases in PATTERNS.items()
        for phrase in phrases
    ]


def get_nlp():
    """Load the trained model if present; otherwise use spaCy EntityRuler."""
    global _NLP, _MODE
    if _NLP is not None:
        return _NLP
    with _LOCK:
        if _NLP is not None:
            return _NLP
        try:
            import spacy
        except Exception as exc:
            # Preserve the underlying import failure (e.g. NumPy/binary mismatch)
            # instead of misreporting every spaCy startup error as "not installed".
            raise RuntimeError(
                f"spaCy could not be imported ({type(exc).__name__}: {exc}). "
                "Activate the project virtual environment, then run: "
                "python -m pip install --upgrade -r requirements.txt"
            ) from exc
        if MODEL_PATH.exists():
            nlp = spacy.load(MODEL_PATH)
            _MODE = "trained_spacy_ner_plus_entity_ruler"
        else:
            nlp = spacy.blank("xx")
            _MODE = "entity_ruler_fallback_training_required"
        ruler = nlp.add_pipe("entity_ruler", last=True, config={"overwrite_ents": False, "phrase_matcher_attr": "LOWER"})
        ruler.add_patterns(_build_patterns())
        _NLP = nlp
        return _NLP


def extract_entities(text):
    """Return unique entity spans with offsets for downstream query enrichment."""
    value = str(text or "").strip()
    if not value:
        return []
    doc = get_nlp()(value)
    found = []
    seen = set()
    for ent in doc.ents:
        if ent.text.strip().casefold() in _NON_ENTITY_WORDS:
            continue
        item = (ent.start_char, ent.end_char, ent.label_)
        if item in seen:
            continue
        seen.add(item)
        found.append({
            "text": ent.text,
            "label": ent.label_,
            "start_char": ent.start_char,
            "end_char": ent.end_char
        })
    return sorted(found, key=lambda item: (item["start_char"], item["end_char"]))


def model_status():
    get_nlp()
    return {
        "mode": _MODE,
        "trained_model_loaded": _MODE == "trained_spacy_ner_plus_entity_ruler",
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "labels": list(_LABELS),
        "note": (
            "A trained spaCy NER model is loaded and augmented with domain EntityRuler patterns."
            if _MODE == "trained_spacy_ner_plus_entity_ruler"
            else "Only EntityRuler patterns are active until the statistical model is trained. Run python train_ner.py; then restart the app to load the saved spaCy model."
        )
    }
