"""Local HTML shop and review-grounded customer support API.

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


ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "web"
DATA = ROOT / "data" / "dataset.csv"
ADMIN_PASSWORD_FROM_ENV = bool(os.environ.get("ROJAK_ADMIN_PASSWORD"))
ADMIN_PASSWORD = os.environ.get("ROJAK_ADMIN_PASSWORD") or secrets.token_urlsafe(12)
ADMIN_TOKEN = secrets.token_urlsafe(32)

PRODUCTS = [
    {"id": "BM-101", "name": "Baju Kurung Classic", "colour": "Royal Blue & Gold", "colours": [
        {"name": "Royal Blue & Gold", "hex": "#244c98"}, {"name": "Emerald Green & Gold", "hex": "#245f48"},
        {"name": "Pearl Beige & Gold", "hex": "#d8c4a3"}], "price": 89, "tag": "BESTSELLER", "style": "navy"},
    {"id": "BM-102", "name": "Baju Kurung Modern", "colour": "Deep Burgundy", "colours": [
        {"name": "Deep Burgundy", "hex": "#791e3b"}, {"name": "Forest Green", "hex": "#24523e"},
        {"name": "Dusty Rose", "hex": "#be8291"}], "price": 99, "tag": "NEW ARRIVAL", "style": "sage"},
    {"id": "BM-103", "name": "Women's Kurta Essential", "colour": "Crimson Red", "colours": [
        {"name": "Crimson Red", "hex": "#a32135"}, {"name": "Midnight Black", "hex": "#26252a"},
        {"name": "Sapphire Blue", "hex": "#214a8f"}], "price": 79, "tag": "EVERYDAY", "style": "sand"},
]
ORDERS = [
    {"id": "RJ-261120-1042", "tracking": "MYX782641905", "product": "Baju Kurung Classic", "variant": "Royal Blue & Gold / M", "date": "07 Dec 2026", "status": "In transit", "eta": "12 Dec 2026", "total": 89, "steps": ["Order confirmed", "Packed", "With courier", "In transit"]},
    {"id": "RJ-241102-2078", "tracking": "MYX913578204", "product": "Women's Kurta Essential", "variant": "Crimson Red / L", "date": "02 Nov 2026", "status": "Delivered", "eta": "06 Nov 2026", "total": 79, "steps": ["Order confirmed", "Packed", "With courier", "Delivered"]},
]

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
    # The source corpus is for W Baju Melayu, not the displayed women's collection.
    # Still surface relevant size evidence, but clearly qualify that it is not a
    # product-specific fit guarantee.
    fit_caveat = (
        "Note: the available sizing reviews are for the W Baju Melayu collection, "
        "not this selected item, so treat them as general customer experiences rather than a size guarantee. "
        if product_context and aspect_key == "fit" else ""
    )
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
    quote = " ".join(relevant[0]["review"].split())[:170]
    reply = f"{fit_caveat}About {aspect['label']}: {detail} {overview} For example, one customer wrote: “{quote}”. You can open the original reviews below."
    return {"reply": reply, "evidence": [{"review": h["review"], "rating": h["rating"]} for h in relevant[:3]], "type": "reviews"}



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
    evidence = []
    seen_reviews = set()
    for aspect, clause in detected[:3]:
        result = _product_answer_single(clause, product_context)
        if result.get("type") == "reviews":
            parts.append(result["reply"])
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
        "reply": "I’ll answer each part separately based on the available reviews. " + " ".join(parts),
        "evidence": evidence[:6],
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
        if language == "ms":
            reply = ("Ketersediaan Bayar Semasa Terima (COD) tidak dikonfigurasikan atau "
                     "disahkan dalam demo ini. Sila semak kaedah pembayaran semasa checkout.")
        elif language == "rojak":
            reply = ("COD availability tak dikonfigurasikan atau verified dalam demo ni. "
                     "Please check payment methods kat checkout sebelum place order.")
        else:
            reply = ("Cash on Delivery (COD) availability is not configured or verified in this demo. "
                     "Please check the payment methods shown at checkout.")
        return {"reply": reply, "evidence": [], "type": "payment_policy"}
    if re.search(r"\b(bye|goodbye|see you|jumpa lagi|dah dulu)\b", lower):
        if language == "ms":
            reply = "Jumpa lagi! Terima kasih kerana menghubungi kami."
        elif language == "rojak":
            reply = "Bye! Thanks for chatting dengan kami. Jumpa lagi!"
        else:
            reply = "Goodbye! Thanks for chatting with us. Have a great day!"
        return {"reply": reply, "evidence": [], "type": "social"}
    if re.search(r"\b(refund|return|cancel|pulangan|pulang|batalkan|bayaran balik)\b", lower):
        return {"reply": "I do not have a verified store return policy in the review dataset, so I cannot confirm the return window or conditions. Please check the seller official policy or contact the store directly.", "evidence": [], "type": "insufficient"}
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


def customer_tone(text):
    """Conservative complaint/praise cue detection; no claim of emotion diagnosis."""
    value = str(text).lower()
    negative = (
        "i am angry", "i'm angry", "i am upset", "i'm upset", "frustrated",
        "disappointed", "not happy", "very unhappy", "kecewa", "saya marah",
        "saya tak puas", "tak puas hati", "my order is late", "order saya lambat",
        "barang saya rosak", "my item is damaged",
    )
    positive = ("i love it", "i'm happy", "i am happy", "saya suka", "saya puas hati", "really happy")
    if any(cue in value for cue in negative):
        return "negative"
    if any(cue in value for cue in positive):
        return "positive"
    return "neutral"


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


def respond(text, context=None):
    question = " ".join(str(text).strip().split())[:1000]
    language = detect_language(question)
    spelling = learning.suggest_typo(question)
    if spelling:
        if language == "ms":
            prompt = f"Adakah maksud anda “{spelling['corrected']}” dan bukannya “{spelling['original']}”?"
        elif language == "rojak":
            prompt = f"You maksud “{spelling['corrected']}” instead of “{spelling['original']}” ke?"
        else:
            prompt = f"Did you mean “{spelling['corrected']}” instead of “{spelling['original']}”?"
        return {"reply": prompt, "evidence": [], "type": "spellcheck",
                "language": language, "spelling": spelling, "suggestions": []}
    sentiment_question = bool(re.search(
        r"\b(sentiment|satisfied|satisfaction|positive reviews|negative reviews|overall feedback|customer feedback)\b",
        question.lower()
    ))
    if sentiment_question:
        result = sentiment_answer(language)
    else:
        result = _respond_base(question, context)
        result["reply"] = localize_reply(result.get("reply", ""), language)
    tone = customer_tone(question)
    if tone == "negative" and result.get("type") not in ("greeting", "social"):
        opening = {
            "ms": "Maaf, saya faham perkara ini mengecewakan. ",
            "rojak": "Sorry, I faham this is frustrating. ",
            "en": "I'm sorry this has been frustrating. ",
        }
        result["reply"] = opening.get(language, opening["en"]) + result["reply"]
    result["customer_sentiment"] = tone
    result["language"] = language
    try:
        result["entities"] = rojak_ner.extract_entities(question)
    except Exception:
        result["entities"] = []
    # Offer topic choices only when clarification is needed, before an answer.
    if result.get("type") == "clarify":
        labels = {
            "en": [("fabric", "Fabric"), ("fit", "Size & fit"), ("quality", "Stitching"), ("colour", "Colour")],
            "ms": [("fabric", "Kain"), ("fit", "Saiz"), ("quality", "Jahitan"), ("colour", "Warna")],
            "rojak": [("fabric", "Kain / fabric"), ("fit", "Saiz / fit"), ("quality", "Jahitan"), ("colour", "Warna / colour")],
        }
        result["suggestions"] = [{"aspect": key, "label": label} for key, label in labels.get(language, labels["en"])]
    else:
        result["suggestions"] = []
    return result


class Handler(BaseHTTPRequestHandler):
    def _json(self, status, payload, headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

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
        if path in ("/admin", "/admin.html") and not self._admin_authorized():
            return self._redirect("/?admin=1")
        if path.startswith("/api/admin/") and not self._admin_authorized():
            return self._json(401, {"error": "Admin sign-in required"})
        if path == "/api/catalog":
            return self._json(200, {"products": PRODUCTS, "orders": ORDERS, "review_count": len(BOT.df)})
        if path == "/api/health":
            return self._json(200, {"ok": True, "reviews": len(BOT.df)})
        if path == "/api/admin/summary":
            return self._json(200, learning.summary())
        if path == "/api/admin/feedback":
            return self._json(200, {"feedback": learning.feedback_rows()})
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
        mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}.get(target.suffix, "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        limit = 20 * 1024 * 1024 if self.path == "/api/transcribe" else 100_000
        if size > limit:
            return self._json(413, {"error": "Request too large"})
        try:
            payload = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeDecodeError):
            return self._json(400, {"error": "Invalid JSON"})
        if self.path == "/api/admin/login":
            password = str(payload.get("password", ""))
            if not hmac.compare_digest(password, ADMIN_PASSWORD):
                return self._json(401, {"error": "Incorrect admin password"})
            return self._json(200, {"ok": True}, {
                "Set-Cookie": f"rojak_admin={ADMIN_TOKEN}; HttpOnly; SameSite=Strict; Path=/"
            })
        if self.path == "/api/admin/logout":
            return self._json(200, {"ok": True}, {
                "Set-Cookie": "rojak_admin=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
            })
        if self.path.startswith("/api/admin/") and not self._admin_authorized():
            return self._json(401, {"error": "Admin sign-in required"})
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
            result = respond(payload.get("message", ""), payload.get("context"))
            result["response_time_ms"] = round((time.perf_counter() - started) * 1000, 1)
            return self._json(200, result)
        if self.path == "/api/feedback":
            question = str(payload.get("question", "")).strip()[:1000]
            correction = str(payload.get("correction", "")).strip()[:2000]
            if not question or not correction:
                return self._json(400, {"error": "Question and correction are required"})
            feedback_id = learning.submit_feedback(question, correction, detects_aspect(question))
            return self._json(200, {"saved": True, "id": feedback_id, "status": "pending", "note": "Saved for human review; not used for learning until approved"})
        if self.path == "/api/admin/review":
            try:
                learning.review_feedback(payload.get("id"), payload.get("decision"), payload.get("corrected_aspect"), payload.get("vocab_term"), payload.get("vocab_aspect"))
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
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("Rojak Wardrobe running at http://127.0.0.1:8765", flush=True)
    if ADMIN_PASSWORD_FROM_ENV:
        print("Admin password: configured through ROJAK_ADMIN_PASSWORD", flush=True)
    else:
        print("Admin password for this run:", ADMIN_PASSWORD, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
